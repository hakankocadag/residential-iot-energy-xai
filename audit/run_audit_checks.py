#!/usr/bin/env python3
"""Audit Check 1 (execution & hygiene) for residential-iot-energy-xai.

Read-only with respect to the repository: every pipeline run happens in a
throw-away copy, and every result is written under ``audit/results/``.

Modes
-----
static : no model training. Checks requirements vs. imports, hardcoded paths,
         broken local links/images, unreferenced files, README/report figure
         drift, and numbers in the docs that appear in no output file.
kfold  : static + re-runs ONLY ``run_kfold_cv`` from src/05 (11 pipelines x 5
         folds) and diffs it against the committed kfold_cv_results.csv.
         The cheapest way to answer "does src/05 reproduce the CSV?".
full   : static + runs src/01..06 (or the ones given with --only) in a copy of
         the repo and diffs every regenerated table/summary/figure/HTML against
         the committed versions.

Examples
--------
    python audit/run_audit_checks.py --mode static
    python audit/run_audit_checks.py --mode kfold --threads 2
    python audit/run_audit_checks.py --mode full --check-urls
    python audit/run_audit_checks.py --mode full --only 05 06
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
AUDIT_DIR = Path(__file__).resolve().parent

SCRIPTS = {
    "01": "src/01_data_audit.py",
    "02": "src/02_eda_visuals.py",
    "03": "src/03_outliers_and_vif.py",
    "04": "src/04_autonomous_literature_experiments.py",
    "05": "src/05_modular_pipeline_tournament.py",
    "06": "src/06_spatial_house_and_3d_twin.py",
}
DOCS = {
    "README.md": REPO / "README.md",
    "REPORT": REPO / "reports" / "FINAL_ACADEMIC_RESEARCH_REPORT.md",
    "HTML": REPO / "presentation" / "interactive_3d_house_digital_twin.html",
}
COMPARED_DIRS = ["outputs/tables", "outputs/summaries", "outputs/figures", "presentation"]

# Columns / JSON keys whose values legitimately change between runs.
VOLATILE = re.compile(r"(time|sec\b|_sec|runtime|elapsed|duration|timestamp|generated|date_run)", re.I)
# Import name -> pip distribution name.
DIST_NAME = {"sklearn": "scikit-learn", "PIL": "pillow", "yaml": "pyyaml", "cv2": "opencv-python"}
HARDCODED_PATH = re.compile(r"""["'](/home/|/Users/|/content/|/kaggle/|/mnt/|/tmp/|[A-Za-z]:\\\\|~/)""")


# --------------------------------------------------------------------------- utils
def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_thread_limit(n: int | None) -> dict[str, str]:
    """Limit BLAS/OpenMP/joblib threads for this process and its children."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONHASHSEED"] = "0"
    if n:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
            env[var] = str(n)
            os.environ[var] = str(n)
        if hasattr(os, "sched_setaffinity"):  # Linux: n_jobs=-1 then sees only n cores
            cpus = sorted(os.sched_getaffinity(0))[:n]
            os.sched_setaffinity(0, cpus)  # inherited by subprocesses
    os.environ["MPLBACKEND"] = "Agg"
    return env


def environment_info() -> dict[str, Any]:
    from importlib import metadata as md

    reqs = parse_requirements()
    versions = {}
    for dist in reqs:
        try:
            versions[dist] = md.version(dist)
        except md.PackageNotFoundError:
            versions[dist] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "usable_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "package_versions": versions,
        "pinned_requirements_suggestion": [f"{d}=={v}" for d, v in versions.items() if v],
    }


def parse_requirements() -> dict[str, str]:
    out = {}
    path = REPO / "requirements.txt"
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            name = re.split(r"[<>=!~\[ ;]", line, maxsplit=1)[0].strip().lower()
            out[name] = line
    return out


# --------------------------------------------------------------------- static checks
def check_requirements() -> dict[str, Any]:
    reqs = parse_requirements()
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
    used: dict[str, list[str]] = {}
    for py in [REPO / "run_all.py", *sorted((REPO / "src").glob("*.py"))]:
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                if top not in stdlib:
                    used.setdefault(top, []).append(f"{rel(py)}:{node.lineno}")
    missing = {}
    for mod, locs in sorted(used.items()):
        dist = DIST_NAME.get(mod, mod).lower()
        if dist not in reqs:
            missing[dist] = locs[:3]
    unpinned = [spec for spec in reqs.values() if "==" not in spec]
    unused = sorted(d for d in reqs if d not in {DIST_NAME.get(m, m).lower() for m in used})
    return {
        "third_party_imports": sorted(used),
        "missing_from_requirements": missing,
        "listed_but_never_imported": unused,
        "not_pinned": unpinned,
    }


def check_hardcoded_paths() -> list[str]:
    hits = []
    for py in [REPO / "run_all.py", *sorted((REPO / "src").glob("*.py"))]:
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if HARDCODED_PATH.search(line):
                hits.append(f"{rel(py)}:{i}: {line.strip()[:140]}")
    return hits


MD_LINK = re.compile(r"(!?)\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_LINK = re.compile(r"""\b(src|href)\s*=\s*["']([^"']+)["']""", re.I)


def extract_links(path: Path) -> list[tuple[int, str, str]]:
    """Return (line, kind, target) for every link/image in a markdown or HTML file."""
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        for m in MD_LINK.finditer(line):
            out.append((i, "image" if m.group(1) else "link", m.group(2)))
        for m in HTML_LINK.finditer(line):
            out.append((i, "image" if m.group(1).lower() == "src" else "link", m.group(2)))
    return out


def check_url(url: str, timeout: float = 15.0) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (link-checker)"}
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return str(r.status)
        except urllib.error.HTTPError as e:
            if method == "HEAD" and e.code in (403, 405, 429, 501):
                continue
            return str(e.code)
        except Exception as e:  # noqa: BLE001
            if method == "GET":
                return f"ERROR {type(e).__name__}: {e}"[:160]
    return "unknown"


def check_links(check_urls: bool) -> dict[str, Any]:
    broken_local, external = [], {}
    for label, path in DOCS.items():
        if not path.exists():
            broken_local.append(f"{label}: file itself is missing ({rel(path)})")
            continue
        for line, kind, target in extract_links(path):
            t = target.strip()
            if not t or t.startswith(("#", "mailto:", "javascript:", "data:", "tel:")) or "${" in t or "{{" in t:
                continue
            if re.match(r"^[a-z][a-z0-9+.-]*://", t, re.I) or t.startswith("//"):
                external.setdefault(t if not t.startswith("//") else "https:" + t, []).append(f"{rel(path)}:{line}")
                continue
            local = (path.parent / urllib.request.url2pathname(t.split("#")[0].split("?")[0])).resolve()
            if not local.exists():
                broken_local.append(f"{rel(path)}:{line} [{kind}] {t}")
    url_status = {}
    if check_urls:
        for url, locs in sorted(external.items()):
            status = check_url(url)
            url_status[url] = {"status": status, "used_at": locs[:3]}
    return {
        "broken_local_links": broken_local,
        "external_urls_found": len(external),
        "external_url_status": url_status if check_urls else "skipped (use --check-urls)",
        "external_urls_not_ok": [
            f"{u} -> {v['status']} (at {v['used_at'][0]})"
            for u, v in url_status.items() if not v["status"].startswith(("2", "3"))
        ],
    }


def tracked_files() -> list[str]:
    try:
        res = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
        return res.stdout.splitlines()
    except Exception:  # noqa: BLE001
        return [rel(p) for p in REPO.rglob("*") if p.is_file() and ".git" not in p.parts]


def check_unreferenced_files() -> list[str]:
    corpus = ""
    for p in [*DOCS.values(), REPO / "run_all.py", *(REPO / "src").glob("*.py")]:
        if p.exists():
            corpus += p.read_text(encoding="utf-8", errors="replace")
    out = []
    for f in tracked_files():
        if f.startswith(("outputs/", "data/", "presentation/", "reports/")) and Path(f).name not in corpus:
            out.append(f)
    return out


def check_doc_drift() -> dict[str, Any]:
    """Figures embedded vs linked vs absent in README and the report."""
    figs = sorted(p.name for p in (REPO / "outputs" / "figures").glob("*.png"))
    table = {}
    for label in ("README.md", "REPORT"):
        path = DOCS[label]
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        links = extract_links(path) if path.exists() else []
        for fig in figs:
            kinds = {k for _, k, t in links if t.endswith(fig)}
            table.setdefault(fig, {})[label] = (
                "embedded" if "image" in kinds else "linked" if "link" in kinds
                else "mentioned" if fig in text else "ABSENT"
            )
    drift = {f: v for f, v in table.items() if v["README.md"] != v["REPORT"]}
    return {"figure_usage": table, "figures_differing_between_README_and_report": drift}


# ------------------------------------------------------------- number provenance
NUM_RE = re.compile(r"(?<![\w.#-])-?\d{1,6}\.\d{2,6}(?![\w.%])")


def output_number_index() -> dict[int, set[float]]:
    """All numbers in outputs/tables & summaries, rounded at 2..6 decimals (and x100 for %)."""
    import pandas as pd

    values: list[float] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            values.append(float(o))
        elif isinstance(o, str):
            values.extend(float(x) for x in NUM_RE.findall(o))

    for p in (REPO / "outputs" / "summaries").glob("*.json"):
        walk(json.loads(p.read_text(encoding="utf-8")))
    for p in (REPO / "outputs" / "tables").glob("*.csv"):
        df = pd.read_csv(p)
        for col in df.columns:
            num = pd.to_numeric(df[col], errors="coerce").dropna()
            values.extend(num.astype(float).tolist())
    idx: dict[int, set[float]] = {k: set() for k in range(2, 7)}
    for v in values:
        if not math.isfinite(v):
            continue
        for k in idx:
            for x in (v, v * 100, -v):
                idx[k].add(round(x, k))
    return idx


def check_unsourced_numbers(max_per_file: int = 400) -> dict[str, list[str]]:
    """Numbers (>=3 decimals in HTML, >=2 in markdown) that match no output value.

    These are CANDIDATES: literature values quoted from papers will legitimately
    show up here. Anything that looks like one of *our* results is a mismatch.
    """
    idx = output_number_index()
    report: dict[str, list[str]] = {}
    for label, path in DOCS.items():
        if not path.exists():
            continue
        is_html = path.suffix == ".html"
        text = path.read_text(encoding="utf-8", errors="replace")
        if is_html:  # drop CSS so 0.35 opacity etc. are not flagged
            text = re.sub(r"<style.*?</style>", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
        hits = []
        for i, line in enumerate(text.splitlines(), 1):
            for tok in NUM_RE.findall(line):
                k = len(tok.split(".")[1])
                if is_html and k < 3:
                    continue
                if round(float(tok), k) not in idx[min(k, 6)]:
                    hits.append(f"{rel(path)}:{i}: {tok}   | {line.strip()[:110]}")
        report[label] = hits[:max_per_file]
    return report


# ---------------------------------------------------------------------- diffing
def _close(a: float, b: float, atol: float, rtol: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(a, b, abs_tol=atol, rel_tol=rtol)


def diff_csv(base: Path, new: Path, atol: float, rtol: float) -> dict[str, Any]:
    import pandas as pd

    a, b = pd.read_csv(base), pd.read_csv(new)
    res: dict[str, Any] = {"shape_committed": list(a.shape), "shape_regenerated": list(b.shape)}
    res["columns_only_in_committed"] = [c for c in a.columns if c not in b.columns]
    res["columns_only_in_regenerated"] = [c for c in b.columns if c not in a.columns]
    key = next((c for c in ("Pipeline_Code", "Experiment", "Feature", "feature") if c in a.columns and c in b.columns), None)
    if key and a[key].is_unique and b[key].is_unique:
        res["rows_only_in_committed"] = sorted(map(str, set(a[key]) - set(b[key])))
        res["rows_only_in_regenerated"] = sorted(map(str, set(b[key]) - set(a[key])))
        common = [k for k in a[key] if k in set(b[key])]
        a, b = a.set_index(key).loc[common], b.set_index(key).loc[common]
    else:
        n = min(len(a), len(b))
        a, b = a.iloc[:n].reset_index(drop=True), b.iloc[:n].reset_index(drop=True)
        key = "row"
    mismatches, volatile = [], []
    for col in [c for c in a.columns if c in b.columns]:
        na, nb = pd.to_numeric(a[col], errors="coerce"), pd.to_numeric(b[col], errors="coerce")
        numeric = na.notna().sum() == a[col].notna().sum() and nb.notna().sum() == b[col].notna().sum()
        for rk, va, vb, xa, xb in zip(a.index, a[col], b[col], na, nb):
            same = _close(float(xa), float(xb), atol, rtol) if numeric else (str(va) == str(vb) or (pd.isna(va) and pd.isna(vb)))
            if not same:
                entry = {key: str(rk), "column": col, "committed": str(va), "regenerated": str(vb)}
                if numeric:
                    entry["abs_diff"] = abs(float(xa) - float(xb))
                (volatile if VOLATILE.search(col) else mismatches).append(entry)
    res["value_mismatches"] = mismatches
    res["volatile_column_diffs_ignored"] = len(volatile)
    res["verdict"] = "IDENTICAL" if not (mismatches or res["columns_only_in_committed"] or res["columns_only_in_regenerated"]
                                         or res.get("rows_only_in_committed") or res.get("rows_only_in_regenerated")
                                         or res["shape_committed"] != res["shape_regenerated"]) else "DIFFERS"
    return res


def _flatten(o: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(o, list):
        out = {}
        for i, v in enumerate(o):
            out.update(_flatten(v, f"{prefix}[{i}]"))
        return out
    return {prefix: o}


def diff_json(base: Path, new: Path, atol: float, rtol: float) -> dict[str, Any]:
    fa = _flatten(json.loads(base.read_text(encoding="utf-8")))
    fb = _flatten(json.loads(new.read_text(encoding="utf-8")))
    mism, volatile = [], 0
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k, "<missing>"), fb.get(k, "<missing>")
        num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (va, vb))
        same = _close(float(va), float(vb), atol, rtol) if num else va == vb
        if not same:
            if VOLATILE.search(k):
                volatile += 1
            else:
                mism.append({"key": k, "committed": va, "regenerated": vb})
    return {"value_mismatches": mism, "volatile_key_diffs_ignored": volatile,
            "verdict": "IDENTICAL" if not mism else "DIFFERS"}


def diff_text(base: Path, new: Path, out_dir: Path) -> dict[str, Any]:
    la = base.read_text(encoding="utf-8", errors="replace").splitlines()
    lb = new.read_text(encoding="utf-8", errors="replace").splitlines()
    diff = list(difflib.unified_diff(la, lb, "committed/" + base.name, "regenerated/" + new.name, lineterm="", n=1))
    patch = out_dir / f"{base.name}.diff"
    if diff:
        patch.write_text("\n".join(diff), encoding="utf-8")
    changed = sum(1 for d in diff if d[:1] in "+-" and not d.startswith(("+++", "---")))
    return {"changed_lines": changed, "diff_file": str(patch) if diff else None,
            "verdict": "IDENTICAL" if not diff else "DIFFERS"}


def compare_trees(base_root: Path, new_root: Path, out_dir: Path, atol: float, rtol: float) -> dict[str, Any]:
    results = {}
    diffs_dir = out_dir / "diffs"
    diffs_dir.mkdir(parents=True, exist_ok=True)
    for d in COMPARED_DIRS:
        bdir, ndir = base_root / d, new_root / d
        names = sorted({p.name for p in bdir.glob("*") if p.is_file()} | {p.name for p in ndir.glob("*") if p.is_file()})
        for name in names:
            b, n = bdir / name, ndir / name
            key = f"{d}/{name}"
            if not b.exists():
                results[key] = {"verdict": "NEW (not committed)"}
                continue
            if not n.exists():
                results[key] = {"verdict": "NOT REGENERATED"}
                continue
            if sha256(b) == sha256(n):
                results[key] = {"verdict": "IDENTICAL"}
            elif name.endswith(".csv"):
                results[key] = diff_csv(b, n, atol, rtol)
            elif name.endswith(".json"):
                results[key] = diff_json(b, n, atol, rtol)
            elif name.endswith((".html", ".md", ".txt")):
                results[key] = diff_text(b, n, diffs_dir)
            else:
                results[key] = {"verdict": "DIFFERS (binary; compare visually)"}
    return results


# ------------------------------------------------------------------- runners
def run_scripts(work: Path, which: list[str], env: dict[str, str], logs: Path, timeout: int | None) -> list[dict[str, Any]]:
    out = []
    for code in which:
        script = work / SCRIPTS[code]
        log = logs / f"{code}_{script.stem}.log"
        print(f"[RUN] {SCRIPTS[code]} -> log: {log}", flush=True)
        t0 = time.perf_counter()
        with log.open("w", encoding="utf-8") as fh:
            try:
                rc = subprocess.run([sys.executable, "-u", str(script)], cwd=work, env=env,
                                    stdout=fh, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "TIMEOUT"
        elapsed = round(time.perf_counter() - t0, 1)
        text = log.read_text(encoding="utf-8", errors="replace")
        tb = text[text.rfind("Traceback"):][-2500:] if "Traceback" in text else None
        warns = sorted(set(re.findall(r"^.*(?:Warning|WARNING).*$", text, flags=re.M)))[:30]
        out.append({"script": SCRIPTS[code], "returncode": rc, "seconds": elapsed,
                    "traceback": tb, "warnings_sample": warns, "log": str(log)})
        print(f"      returncode={rc}  {elapsed}s", flush=True)
    return out


def mode_full(args: argparse.Namespace, env: dict[str, str], out_dir: Path) -> dict[str, Any]:
    work = Path(args.workdir).resolve() if args.workdir else AUDIT_DIR / "work" / "repo_copy"
    if work.exists():
        shutil.rmtree(work)
    print(f"[INFO] Copying repository to {work} (the original repo is never written to) ...")
    shutil.copytree(REPO, work, ignore=shutil.ignore_patterns(".git", "audit", "__pycache__", ".venv", "venv", "*.pyc"))
    which = args.only or list(SCRIPTS)
    runs = run_scripts(work, which, env, out_dir / "logs", args.timeout)
    comparison = compare_trees(REPO, work, out_dir, args.atol, args.rtol)
    return {"scripts_run": which, "runs": runs, "output_comparison": comparison}


def mode_kfold(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    import importlib.util

    import pandas as pd

    path = REPO / SCRIPTS["05"]
    spec = importlib.util.spec_from_file_location("tournament05", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)  # main() is guarded by __name__ == "__main__"
    df = pd.read_csv(mod.DATA_PATH, parse_dates=["date"])
    t0 = time.perf_counter()
    new = mod.run_kfold_cv(df)
    elapsed = round(time.perf_counter() - t0, 1)
    new_csv = out_dir / "kfold_cv_results.regenerated.csv"
    new.to_csv(new_csv, index=False)
    res = diff_csv(REPO / "outputs/tables/kfold_cv_results.csv", new_csv, args.atol, args.rtol)
    res["seconds"] = elapsed
    res["regenerated_csv"] = str(new_csv)
    return res


# --------------------------------------------------------------------- report
def write_markdown(summary: dict[str, Any], path: Path) -> None:
    L = [f"# Audit Check 1 results ({summary['mode']} mode)", "",
         f"- Generated: {summary['generated']}",
         f"- Git commit: `{summary['git_commit']}`; outputs/ or presentation/ locally modified: {summary['baseline_dirty']}",
         f"- Python {summary['environment']['python']} on {summary['environment']['platform']}, "
         f"{summary['environment']['usable_cpus']} usable CPUs", ""]
    L += ["## Package versions", "", *[f"- {k}: {v}" for k, v in summary["environment"]["package_versions"].items()], ""]

    if "kfold" in summary:
        k = summary["kfold"]
        L += ["## src/05 k-fold reproduction", "", f"**Verdict: {k['verdict']}** ({k['seconds']} s)", ""]
        if k["value_mismatches"]:
            L += ["| Pipeline | Column | Committed | Regenerated | abs diff |", "|---|---|---|---|---|"]
            L += [f"| {m.get('Pipeline_Code', m.get('row'))} | {m['column']} | {m['committed']} | {m['regenerated']} | {m.get('abs_diff', '')} |"
                  for m in k["value_mismatches"]]
            L.append("")

    if "full" in summary:
        f = summary["full"]
        L += ["## Script execution", "", "| Script | Return code | Seconds |", "|---|---|---|"]
        L += [f"| {r['script']} | {r['returncode']} | {r['seconds']} |" for r in f["runs"]]
        for r in f["runs"]:
            if r["traceback"]:
                L += ["", f"### Traceback in {r['script']}", "```", r["traceback"], "```"]
        L += ["", "## Regenerated outputs vs committed", "", "| File | Verdict | Details |", "|---|---|---|"]
        for name, c in f["output_comparison"].items():
            det = ""
            if c.get("value_mismatches"):
                det = f"{len(c['value_mismatches'])} value mismatches"
            if c.get("changed_lines"):
                det = f"{c['changed_lines']} changed lines, see {Path(c['diff_file']).name}"
            ign = c.get("volatile_column_diffs_ignored") or c.get("volatile_key_diffs_ignored")
            if ign:
                det += f" ({ign} timing-only diffs ignored)"
            L.append(f"| {name} | {c['verdict']} | {det} |")
        for name, c in f["output_comparison"].items():
            mm = c.get("value_mismatches") or []
            if mm:
                L += ["", f"### {name}: first {min(len(mm), 40)} of {len(mm)} mismatches", "",
                      "| Row/key | Column | Committed | Regenerated |", "|---|---|---|---|"]
                for m in mm[:40]:
                    rk = m.get("key") or next((m[x] for x in m if x not in ("column", "committed", "regenerated", "abs_diff")), "")
                    L.append(f"| {rk} | {m.get('column', '')} | {m['committed']} | {m['regenerated']} |")

    s = summary["static"]
    L += ["", "## Requirements", "",
          f"- Missing from requirements.txt: {s['requirements']['missing_from_requirements'] or 'none'}",
          f"- Listed but never imported: {s['requirements']['listed_but_never_imported'] or 'none'}",
          f"- Not pinned: {', '.join(s['requirements']['not_pinned']) or 'none'}",
          f"- Suggested pins (this environment): `{' '.join(summary['environment']['pinned_requirements_suggestion'])}`",
          "", "## Hardcoded paths", "", *([f"- `{h}`" for h in s["hardcoded_paths"]] or ["- none"]),
          "", "## Links", "", *([f"- BROKEN `{b}`" for b in s["links"]["broken_local_links"]] or ["- no broken local links/images"]),
          f"- External URLs found: {s['links']['external_urls_found']}",
          *[f"- URL NOT OK: {u}" for u in s["links"]["external_urls_not_ok"]],
          "", "## Committed files not referenced by any doc or script", "",
          *([f"- {u}" for u in s["unreferenced_files"]] or ["- none"]),
          "", "## Figure usage drift (README vs report)", "", "| Figure | README | Report |", "|---|---|---|",
          *[f"| {fig} | {v['README.md']} | {v['REPORT']} |" for fig, v in s["doc_drift"]["figure_usage"].items()],
          "", "## Numbers in docs that match no output value (candidates; literature values expected here)", ""]
    for label, hits in s["unsourced_numbers"].items():
        L += [f"### {label} ({len(hits)})", "", "```", *hits, "```", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["static", "kfold", "full"], default="static")
    ap.add_argument("--only", nargs="+", choices=list(SCRIPTS), help="full mode: scripts to run (others keep committed outputs)")
    ap.add_argument("--threads", type=int, default=None, help="limit CPU cores used (e.g. 2 on a laptop)")
    ap.add_argument("--atol", type=float, default=0.0, help="absolute tolerance for numeric diffs (default exact)")
    ap.add_argument("--rtol", type=float, default=0.0, help="relative tolerance for numeric diffs (default exact)")
    ap.add_argument("--check-urls", action="store_true", help="also HTTP-check external links (needs internet)")
    ap.add_argument("--timeout", type=int, default=None, help="per-script timeout in seconds (full mode)")
    ap.add_argument("--workdir", default=None, help="where to put the repo copy (full mode)")
    ap.add_argument("--out", default=None, help="results folder (default audit/results/<mode>_<timestamp>)")
    args = ap.parse_args()

    env = apply_thread_limit(args.threads)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out).resolve() if args.out else AUDIT_DIR / "results" / f"{args.mode}_{stamp}"
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    summary: dict[str, Any] = {
        "mode": args.mode,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git("rev-parse", "HEAD") or "unknown",
        "baseline_dirty": bool(git("status", "--porcelain", "--", "outputs", "presentation")),
        "environment": environment_info(),
        "args": vars(args),
    }
    print("[INFO] Static checks ...", flush=True)
    summary["static"] = {
        "requirements": check_requirements(),
        "hardcoded_paths": check_hardcoded_paths(),
        "links": check_links(args.check_urls),
        "unreferenced_files": check_unreferenced_files(),
        "doc_drift": check_doc_drift(),
        "unsourced_numbers": check_unsourced_numbers(),
    }
    if args.mode == "kfold":
        print("[INFO] Re-running src/05 run_kfold_cv (11 pipelines x 5 folds) ...", flush=True)
        summary["kfold"] = mode_kfold(args, out_dir)
        print(f"[RESULT] kfold_cv_results.csv reproduction: {summary['kfold']['verdict']}")
    elif args.mode == "full":
        summary["full"] = mode_full(args, env, out_dir)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_markdown(summary, out_dir / "SUMMARY.md")
    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in out_dir.rglob("*"):
            z.write(p, p.relative_to(out_dir.parent))
    print(f"[DONE] Results: {out_dir / 'SUMMARY.md'}\n[DONE] Zip to bring back: {zip_path}")


if __name__ == "__main__":
    main()
