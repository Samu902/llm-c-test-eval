import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm


def sanitize_model_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.split("/")[-1])


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_gcov_text_counts(gcov_path: Path) -> dict[int, int]:
    """Fallback per leggere i conteggi di esecuzione per riga da un file .gcov."""
    counts: dict[int, int] = {}
    if not gcov_path.is_file():
        return counts
    for line in gcov_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        raw_count = parts[0].strip()
        try:
            lineno = int(parts[1].strip())
        except ValueError:
            continue
        if raw_count in ("-", "#####", "===="):
            if raw_count == "#####":
                counts.setdefault(lineno, 0)
            continue
        cleaned = raw_count.rstrip("*#")
        try:
            counts[lineno] = max(counts.get(lineno, 0), int(cleaned))
        except ValueError:
            continue
    return counts


def collect_line_counts(work_dir: Path, src_path: Path, exe_path: Path) -> dict[int, int]:
    """Estrae conteggi {linea: hit_count} usando gcov --json-format con fallback testuale."""
    src_resolved = src_path.resolve()
    cmd = ["gcov", "-i", "--json-format", "-o", str(work_dir), str(src_resolved)]
    proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)

    counts: dict[int, int] = {}
    json_files = list(work_dir.glob("*.gcov.json"))
    if proc.returncode == 0 and json_files:
        for jf in json_files:
            payload = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
            for file_entry in payload.get("files", []):
                entry_file = Path(file_entry.get("file", "")).resolve()
                if entry_file != src_resolved and file_entry.get("file") != src_path.name:
                    continue
                for line_entry in file_entry.get("lines", []):
                    ln = line_entry.get("line_number")
                    cnt = line_entry.get("count")
                    if isinstance(ln, int) and isinstance(cnt, int):
                        counts[ln] = max(counts.get(ln, 0), cnt)
        if counts:
            return counts

    # Fallback testuale
    fallback_cmd = ["gcov", "-o", str(work_dir), str(src_resolved)]
    subprocess.run(fallback_cmd, cwd=work_dir, capture_output=True, text=True)
    for gcov_file in work_dir.glob("*.gcov"):
        counts.update(parse_gcov_text_counts(gcov_file))

    # Evita warning inutili su exe_path se non usata direttamente
    _ = exe_path
    return counts


def evaluate_task(
    row: dict,
    gcc_flags: list[str],
    test_timeout: float,
    compile_timeout: float,
    keep_exec_errors: bool,
) -> dict:
    t0 = time.perf_counter()
    model = row.get("model", "unknown")
    task_id = row.get("task_id")
    src_raw = row.get("source_file")
    target_lines = [int(x) for x in row.get("target_lines", [])]
    tests = row.get("tests") or []
    pred_error = row.get("error")

    base_result = {
        "model": model,
        "backend": row.get("backend"),
        "task_id": task_id,
        "original_id": row.get("original_id"),
        "task_title": row.get("task_title"),
        "coverage_type": "line",
        "num_tests": len(tests),
        "compile_ok": False,
        "tests_executed": 0,
        "tests_timed_out": 0,
        "error": None,
        "target_total": len(set(target_lines)),
        "target_covered": 0,
        "target_line_coverage": 0.0,
        "file_total_exec": 0,
        "file_covered_exec": 0,
        "file_line_coverage": 0.0,
        "covered_lines": [],
        "missed_lines": sorted(set(target_lines)),
        "duration_ms": 0.0,
    }

    if not src_raw:
        base_result["error"] = "missing_source_file"
        base_result["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return base_result

    src_path = Path(src_raw)
    if not src_path.is_file():
        base_result["error"] = f"source_not_found: {src_path}"
        base_result["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return base_result

    tmp_dir = Path(tempfile.mkdtemp(prefix="cov_eval_"))
    try:
        exe_path = tmp_dir / "prog"
        compile_cmd = [
            "gcc",
            *gcc_flags,
            "--coverage",
            "-O0",
            "-g",
            str(src_path.resolve()),
            "-lm",
            "-o",
            str(exe_path),
        ]
        comp = subprocess.run(
            compile_cmd,
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=compile_timeout,
        )
        if comp.returncode != 0:
            msg = comp.stderr.strip().splitlines()[-1] if comp.stderr.strip() else "compile_error"
            base_result["error"] = f"compile_failed: {msg}"
            if keep_exec_errors:
                base_result["compile_stderr"] = comp.stderr[-2000:]
            base_result["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return base_result

        base_result["compile_ok"] = True

        executed = 0
        timed_out = 0
        for case in tests:
            args = [str(a) for a in case] if isinstance(case, list) else [str(case)]
            executed += 1
            try:
                subprocess.run(
                    [str(exe_path), *args],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=test_timeout,
                )
            except subprocess.TimeoutExpired:
                timed_out += 1
            except OSError:
                pass

        base_result["tests_executed"] = executed
        base_result["tests_timed_out"] = timed_out

        line_counts = collect_line_counts(tmp_dir, src_path, exe_path)

        file_exec_lines = [ln for ln, cnt in line_counts.items() if cnt >= 0]
        file_cov_lines = sorted(ln for ln, cnt in line_counts.items() if cnt > 0)
        file_total = len(file_exec_lines)
        file_covered = len(file_cov_lines)

        target_set = sorted(set(target_lines))
        target_cov = sorted(ln for ln in target_set if line_counts.get(ln, 0) > 0)
        target_missed = sorted(ln for ln in target_set if line_counts.get(ln, 0) == 0)

        base_result["file_total_exec"] = file_total
        base_result["file_covered_exec"] = file_covered
        base_result["file_line_coverage"] = round(file_covered / file_total, 6) if file_total else 0.0

        base_result["target_total"] = len(target_set)
        base_result["target_covered"] = len(target_cov)
        base_result["target_line_coverage"] = round(len(target_cov) / len(target_set), 6) if target_set else 0.0
        base_result["covered_lines"] = target_cov
        base_result["missed_lines"] = target_missed

        if pred_error:
            base_result["error"] = f"pred_error: {pred_error}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    base_result["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return base_result


def build_summaries(task_rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in task_rows:
        grouped[r["model"]].append(r)

    summaries: list[dict] = []
    for model, rows in sorted(grouped.items()):
        n = len(rows)
        compile_ok = sum(1 for r in rows if r.get("compile_ok"))
        errors = sum(1 for r in rows if r.get("error"))
        total_tests = sum(r.get("num_tests", 0) for r in rows)

        target_cov_sum = sum(r.get("target_covered", 0) for r in rows)
        target_tot_sum = sum(r.get("target_total", 0) for r in rows)

        file_cov_sum = sum(r.get("file_covered_exec", 0) for r in rows)
        file_tot_sum = sum(r.get("file_total_exec", 0) for r in rows)

        macro_target = sum(r.get("target_line_coverage", 0.0) for r in rows) / n if n else 0.0
        macro_file = sum(r.get("file_line_coverage", 0.0) for r in rows) / n if n else 0.0

        backends = {r.get("backend") for r in rows if r.get("backend")}
        backend = next(iter(backends)) if len(backends) == 1 else "mixed"

        summaries.append({
            "model": model,
            "backend": backend,
            "coverage_type": "line",
            "num_tasks": n,
            "compile_ok_rate": round(compile_ok / n, 6) if n else 0.0,
            "error_rate": round(errors / n, 6) if n else 0.0,
            "micro_target_coverage": round(target_cov_sum / target_tot_sum, 6) if target_tot_sum else 0.0,
            "macro_target_coverage": round(macro_target, 6),
            "micro_file_coverage": round(file_cov_sum / file_tot_sum, 6) if file_tot_sum else 0.0,
            "macro_file_coverage": round(macro_file, 6),
            "target_covered_total": target_cov_sum,
            "target_total": target_tot_sum,
            "total_tests": total_tests,
        })
    return summaries


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Valuta line coverage con gcc/gcov sui test argv generati.")
    ap.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        default=None,
        help="Uno o più file predictions/argv_tests_*.jsonl (default: tutti in --predictions-dir)",
    )
    ap.add_argument("--predictions-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval"))
    ap.add_argument("--tasks-file", default="line_coverage_tasks.jsonl")
    ap.add_argument("--summary-file", default="line_coverage_summary.jsonl")
    ap.add_argument("--test-timeout", type=float, default=2.0)
    ap.add_argument("--compile-timeout", type=float, default=15.0)
    ap.add_argument("--gcc-flag", action="append", default=[], help="Flag extra per gcc (ripetibile)")
    ap.add_argument("--keep-compile-stderr", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.predictions:
        pred_files = args.predictions
    else:
        pred_files = sorted(args.predictions_dir.glob("argv_tests_*.jsonl"))

    if not pred_files:
        raise FileNotFoundError("Nessun file argv_tests_*.jsonl trovato.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = args.out_dir / args.tasks_file
    summary_path = args.out_dir / args.summary_file

    all_task_rows: list[dict] = []

    with tasks_path.open("w", encoding="utf-8") as tf:
        for pf in pred_files:
            rows = load_jsonl(pf)
            desc = sanitize_model_name(pf.stem.removeprefix("argv_tests_"))
            for row in tqdm(rows, desc=desc):
                res = evaluate_task(
                    row=row,
                    gcc_flags=args.gcc_flag,
                    test_timeout=args.test_timeout,
                    compile_timeout=args.compile_timeout,
                    keep_exec_errors=args.keep_compile_stderr,
                )
                all_task_rows.append(res)
                tf.write(json.dumps(res, ensure_ascii=False) + "\n")
                tf.flush()

    summaries = build_summaries(all_task_rows)
    with summary_path.open("w", encoding="utf-8") as sf:
        for s in summaries:
            sf.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"Task salvati in {tasks_path}")
    print(f"Riepilogo salvato in {summary_path}")


if __name__ == "__main__":
    main()