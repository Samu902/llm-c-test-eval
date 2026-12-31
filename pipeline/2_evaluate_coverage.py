import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm


def sanitize_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s.split("/")[-1])


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def infer_criterion(row: dict, pred_path: Path) -> str:
    raw = row.get("criterion")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    m = re.match(r"^(line|branch|path)_coverage_generated_tests$", pred_path.stem)
    if m:
        return m.group(1)
    return "line"


def parse_gcov_text(gcov_path: Path) -> dict[int, int]:
    """Legge {linea: hit_count} da un file .gcov testuale."""
    counts: dict[int, int] = {}
    if not gcov_path.is_file():
        return counts
    for line in gcov_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        raw_cnt = parts[0].strip()
        try:
            lineno = int(parts[1].strip())
        except ValueError:
            continue
        if raw_cnt in ("-", "===="):
            continue
        if raw_cnt == "#####":
            counts.setdefault(lineno, 0)
            continue
        cleaned = raw_cnt.rstrip("*#")
        try:
            counts[lineno] = max(counts.get(lineno, 0), int(cleaned))
        except ValueError:
            continue
    return counts


def collect_counts(
    work_dir: Path, src_file: Path, exe_stem: str = "prog"
) -> tuple[dict[int, int], str | None]:
    """Estrae conteggi {linea: hit_count} gestendo il prefisso prog-<stem> di gcc."""
    for old in list(work_dir.glob("*.gcov.json")) + list(work_dir.glob("*.gcov")):
        old.unlink(missing_ok=True)

    obj_prefixes = [f"{exe_stem}-{src_file.stem}", str(work_dir)]
    counts: dict[int, int] = {}
    last_err = "gcov_no_counts"

    # 1) Tentativo JSON (GCC recenti)
    for prefix in obj_prefixes:
        proc = subprocess.run(
            ["gcov", "-i", "--json-format", "-o", prefix, str(src_file)],
            cwd=work_dir,
            capture_output=True,
            text=True,
        )
        json_files = sorted(work_dir.glob("*.gcov.json"))
        if proc.returncode == 0 and json_files:
            for jf in json_files:
                try:
                    data = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                for fentry in data.get("files", []):
                    if Path(fentry.get("file", "")).name != src_file.name:
                        continue
                    for lentry in fentry.get("lines", []):
                        ln = lentry.get("line_number")
                        cnt = lentry.get("count")
                        if isinstance(ln, int) and isinstance(cnt, int) and cnt >= 0:
                            counts[ln] = max(counts.get(ln, 0), cnt)
            if counts:
                return counts, None
        err = (proc.stderr or proc.stdout).strip()
        if err:
            last_err = err.splitlines()[-1]

    # 2) Fallback testuale .gcov
    for prefix in obj_prefixes:
        fb = subprocess.run(
            ["gcov", "-o", prefix, str(src_file)],
            cwd=work_dir,
            capture_output=True,
            text=True,
        )
        for gf in sorted(work_dir.glob("*.gcov")):
            if not gf.name.startswith(src_file.name):
                continue
            for ln, cnt in parse_gcov_text(gf).items():
                counts[ln] = max(counts.get(ln, 0), cnt)
        if counts:
            return counts, None
        err = (fb.stderr or fb.stdout).strip()
        if err:
            last_err = err.splitlines()[-1]

    return counts, last_err


def evaluate_row(
    row: dict, criterion: str, timeout: float, gcc_flags: list[str]
) -> dict:
    model = row.get("model", "unknown")
    src_raw = row.get("source_file")
    target_lines = sorted({int(x) for x in row.get("target_lines", [])})
    tests = row.get("tests") or []
    pred_error = row.get("error")

    out = {
        "model": model,
        "backend": row.get("backend"),
        "criterion": criterion,
        "task_id": row.get("task_id"),
        "original_id": row.get("original_id"),
        "task_title": row.get("task_title"),
        "num_tests": len(tests),
        "tests_executed": 0,
        "tests_non_zero": 0,
        "tests_crashed": 0,
        "tests_timed_out": 0,
        "compile_ok": False,
        "gcda_files": 0,
        "target_total": len(target_lines),
        "target_covered": 0,
        "target_coverage": 0.0,
        "file_total_exec": 0,
        "file_covered_exec": 0,
        "file_coverage": 0.0,
        "covered_lines": [],
        "missed_lines": target_lines,
        "error": None,
    }

    if not src_raw or not Path(src_raw).is_file():
        out["error"] = "source_not_found"
        return out

    src_resolved = Path(src_raw).resolve()
    tmp_dir = Path(tempfile.mkdtemp(prefix="c_cov_"))

    try:
        local_src = tmp_dir / src_resolved.name
        shutil.copy2(src_resolved, local_src)
        exe_file = tmp_dir / "prog"

        comp = subprocess.run(
            ["gcc", *gcc_flags, "--coverage", "-O0", "-g", str(local_src), "-lm", "-o", str(exe_file)],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        if comp.returncode != 0:
            out["error"] = "compile_error"
            return out

        out["compile_ok"] = True

        for case in tests:
            args = [str(x) for x in case] if isinstance(case, list) else [str(case)]
            out["tests_executed"] += 1
            try:
                run = subprocess.run(
                    [str(exe_file), *args],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if run.returncode != 0:
                    out["tests_non_zero"] += 1
                if run.returncode < 0:
                    out["tests_crashed"] += 1
            except subprocess.TimeoutExpired:
                out["tests_timed_out"] += 1
            except OSError:
                out["tests_crashed"] += 1

        out["gcda_files"] = len(list(tmp_dir.glob("*.gcda")))

        counts, gcov_err = collect_counts(tmp_dir, local_src, exe_stem=exe_file.stem)
        exec_lines = [ln for ln, cnt in counts.items() if cnt >= 0]
        cov_lines = [ln for ln, cnt in counts.items() if cnt > 0]

        out["file_total_exec"] = len(exec_lines)
        out["file_covered_exec"] = len(cov_lines)
        out["file_coverage"] = round(len(cov_lines) / len(exec_lines), 6) if exec_lines else 0.0

        covered = [ln for ln in target_lines if counts.get(ln, 0) > 0]
        missed = [ln for ln in target_lines if counts.get(ln, 0) == 0]
        out["target_covered"] = len(covered)
        out["target_coverage"] = round(len(covered) / len(target_lines), 6) if target_lines else 0.0
        out["covered_lines"] = covered
        out["missed_lines"] = missed

        if pred_error:
            out["error"] = f"pred_error: {pred_error}"
        elif out["tests_executed"] == 0:
            out["error"] = "no_tests"
        elif out["gcda_files"] == 0:
            out["error"] = "gcda_missing"
        elif gcov_err and out["file_total_exec"] == 0:
            out["error"] = f"gcov_error: {gcov_err}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out


def summarize(task_rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in task_rows:
        grouped[(r["model"], r.get("criterion", "line"))].append(r)

    summary = []
    for (model, criterion), rows in sorted(grouped.items()):
        n = len(rows)
        t_cov = sum(r["target_covered"] for r in rows)
        t_tot = sum(r["target_total"] for r in rows)
        f_cov = sum(r["file_covered_exec"] for r in rows)
        f_tot = sum(r["file_total_exec"] for r in rows)

        summary.append({
            "model": model,
            "criterion": criterion,
            "num_tasks": n,
            "compile_ok_rate": round(sum(1 for r in rows if r["compile_ok"]) / n, 6) if n else 0.0,
            "valid_eval_rate": round(sum(1 for r in rows if r["error"] is None) / n, 6) if n else 0.0,
            "micro_target_coverage": round(t_cov / t_tot, 6) if t_tot else 0.0,
            "macro_target_coverage": round(sum(r["target_coverage"] for r in rows) / n, 6) if n else 0.0,
            "micro_file_coverage": round(f_cov / f_tot, 6) if f_tot else 0.0,
            "macro_file_coverage": round(sum(r["file_coverage"] for r in rows) / n, 6) if n else 0.0,
            "total_tests": sum(r["num_tests"] for r in rows),
            "total_crashes": sum(r["tests_crashed"] for r in rows),
        })
    return summary


def discover_prediction_files(predictions_dir: Path) -> list[Path]:
    files = sorted(predictions_dir.rglob("*_coverage_generated_tests.jsonl"))
    if files:
        return files
    return sorted(predictions_dir.rglob("argv_tests_*.jsonl"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Valuta coverage con gcc/gcov sui test argv generati.")
    ap.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("outputs/1_generation"),
        help="Cartella Stage 1 con sottocartelle <model_tag>/<criterion>_coverage_generated_tests.jsonl",
    )
    ap.add_argument("--predictions", type=Path, nargs="+", default=None)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/2_evaluation"),
        help="Cartella Stage 2 per tasks.jsonl, summary.jsonl e summary.csv",
    )
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--gcc-flag", action="append", default=[])
    args = ap.parse_args()

    files = args.predictions or discover_prediction_files(args.predictions_dir)
    if not files:
        raise FileNotFoundError(f"Nessun file JSONL di predizioni trovato in {args.predictions_dir}.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = args.out_dir / "tasks.jsonl"
    summary_jsonl = args.out_dir / "summary.jsonl"
    summary_csv = args.out_dir / "summary.csv"

    all_rows: list[dict] = []
    with tasks_path.open("w", encoding="utf-8") as tf:
        for pf in files:
            rows = load_jsonl(pf)
            desc = f"{sanitize_name(pf.parent.name)}/{sanitize_name(pf.stem)}"
            for row in tqdm(rows, desc=desc):
                criterion = infer_criterion(row, pf)
                res = evaluate_row(row, criterion=criterion, timeout=args.timeout, gcc_flags=args.gcc_flag)
                all_rows.append(res)
                tf.write(json.dumps(res, ensure_ascii=False) + "\n")
                tf.flush()

    summary_rows = summarize(all_rows)
    with summary_jsonl.open("w", encoding="utf-8") as sf:
        for s in summary_rows:
            sf.write(json.dumps(s, ensure_ascii=False) + "\n")

    if summary_rows:
        with summary_csv.open("w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    err_counts = Counter((r["error"] or "ok").split(":", 1)[0].strip() for r in all_rows)
    print("Conteggio esiti:", dict(sorted(err_counts.items())))
    print(f"Salvati: {tasks_path}, {summary_jsonl}, {summary_csv}")


if __name__ == "__main__":
    main()