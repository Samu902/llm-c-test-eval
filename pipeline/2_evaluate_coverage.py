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

FALLBACK_SRC_DIR = Path("outputs/0_preprocessing/leetcode_src")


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
    if isinstance(raw, str) and raw.strip() in {"line", "branch", "path"}:
        return raw.strip()
    m = re.match(r"^(line|branch|path)_coverage_generated_tests$", pred_path.stem)
    return m.group(1) if m else "line"


def resolve_source_file(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p.resolve()
    fallback = FALLBACK_SRC_DIR / p.name
    if fallback.is_file():
        return fallback.resolve()
    return None


def parse_gcov_text_and_branches(gcov_path: Path) -> tuple[dict[int, int], int, int]:
    counts: dict[int, int] = {}
    br_total = 0
    br_taken = 0
    if not gcov_path.is_file():
        return counts, 0, 0

    for line in gcov_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("branch "):
            br_total += 1
            m = re.search(r"taken\s+(\d+)", line)
            if m and int(m.group(1)) > 0:
                br_taken += 1
            continue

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

    return counts, br_taken, br_total


def collect_gcov_metrics(
    work_dir: Path, src_file: Path, exe_stem: str = "prog"
) -> tuple[dict[int, int], int, int, str | None]:
    for old in list(work_dir.glob("*.gcov.json")) + list(work_dir.glob("*.gcov")):
        old.unlink(missing_ok=True)

    obj_prefixes = [f"{exe_stem}-{src_file.stem}", str(work_dir)]
    counts: dict[int, int] = {}
    br_total = 0
    br_taken = 0
    last_err = "gcov_no_counts"

    for prefix in obj_prefixes:
        proc = subprocess.run(
            ["gcov", "-i", "-b", "--json-format", "-o", prefix, str(src_file)],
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
                        for bentry in lentry.get("branches", []):
                            br_total += 1
                            if int(bentry.get("count", 0)) > 0:
                                br_taken += 1
            if counts or br_total:
                return counts, br_taken, br_total, None
        err = (proc.stderr or proc.stdout).strip()
        if err:
            last_err = err.splitlines()[-1]

    for prefix in obj_prefixes:
        fb = subprocess.run(
            ["gcov", "-b", "-o", prefix, str(src_file)],
            cwd=work_dir,
            capture_output=True,
            text=True,
        )
        for gf in sorted(work_dir.glob("*.gcov")):
            if not gf.name.startswith(src_file.name):
                continue
            c, bt, btot = parse_gcov_text_and_branches(gf)
            for ln, cnt in c.items():
                counts[ln] = max(counts.get(ln, 0), cnt)
            br_taken += bt
            br_total += btot
        if counts or br_total:
            return counts, br_taken, br_total, None
        err = (fb.stderr or fb.stdout).strip()
        if err:
            last_err = err.splitlines()[-1]

    return counts, br_taken, br_total, last_err


def rle_compress(seq: list[int]) -> list[int]:
    out: list[int] = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def lcs_similarity(a: list[int], b: list[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b):
            if x == y:
                curr.append(prev[j] + 1)
            else:
                curr.append(max(curr[-1], prev[j + 1]))
        prev = curr
    return (2.0 * prev[-1]) / (len(a) + len(b))


def instrument_c_for_traces(src: str, target_lines: set[int]) -> str:
    hook = (
        '#include <stdio.h>\n'
        'static void __trace_ln(int ln) {\n'
        '  FILE *f = fopen("trace.log", "a");\n'
        '  if (f) { fprintf(f, "%d\\n", ln); fclose(f); }\n'
        '}\n'
    )
    lines = src.splitlines()
    out: list[str] = [hook]
    in_main = False
    brace_depth = 0

    for idx, line in enumerate(lines, start=1):
        if re.search(r"\bint\s+main\s*\(", line):
            in_main = True
        if (
            not in_main
            and idx in target_lines
            and "{" not in line
            and not line.strip().startswith("#")
        ):
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}__trace_ln({idx});")
        out.append(line)
        if in_main:
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0 and "}" in line:
                in_main = False
                brace_depth = 0

    return "\n".join(out) + "\n"


def evaluate_gcov_row(
    row: dict, criterion: str, timeout: float, gcc_flags: list[str]
) -> dict:
    target_lines = sorted({int(x) for x in row.get("target_lines", [])})
    tests = row.get("tests") or []
    pred_error = row.get("error")
    parse_mode = row.get("parse_mode") or ("failed" if pred_error else "strict")

    out = {
        "model": row.get("model", "unknown"),
        "backend": row.get("backend"),
        "criterion": criterion,
        "task_id": row.get("task_id"),
        "original_id": row.get("original_id"),
        "task_title": row.get("task_title"),
        "parse_mode": parse_mode,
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
        "branch_total": 0,
        "branch_covered": 0,
        "branch_coverage": 0.0,
        "covered_lines": [],
        "missed_lines": target_lines,
        "error": None,
    }

    src_resolved = resolve_source_file(row.get("source_file"))
    if src_resolved is None:
        out["error"] = "source_not_found"
        return out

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

        counts, br_taken, br_total, gcov_err = collect_gcov_metrics(
            tmp_dir, local_src, exe_stem=exe_file.stem
        )
        exec_lines = [ln for ln, cnt in counts.items() if cnt >= 0]
        cov_lines = [ln for ln, cnt in counts.items() if cnt > 0]

        out["file_total_exec"] = len(exec_lines)
        out["file_covered_exec"] = len(cov_lines)
        out["file_coverage"] = round(len(cov_lines) / len(exec_lines), 6) if exec_lines else 0.0

        out["branch_total"] = br_total
        out["branch_covered"] = br_taken
        out["branch_coverage"] = round(br_taken / br_total, 6) if br_total else 0.0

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
        elif gcov_err and out["file_total_exec"] == 0 and out["branch_total"] == 0:
            out["error"] = f"gcov_error: {gcov_err}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out


def evaluate_path_row(row: dict, timeout: float, gcc_flags: list[str]) -> dict:
    target_lines = {int(x) for x in row.get("target_lines", [])}
    tests = row.get("tests") or []
    pred_error = row.get("error")
    parse_mode = row.get("parse_mode") or ("failed" if pred_error else "strict")

    res = {
        "model": row.get("model", "unknown"),
        "backend": row.get("backend"),
        "criterion": "path",
        "task_id": row.get("task_id"),
        "original_id": row.get("original_id"),
        "task_title": row.get("task_title"),
        "parse_mode": parse_mode,
        "num_tests": len(tests),
        "tests_executed": 0,
        "tests_timed_out": 0,
        "compile_ok": False,
        "unique_paths": 0,
        "path_redundancy": 0.0,
        "target_hit_tests": 0,
        "mean_pairwise_lcs_sim": 0.0,
        "error": None,
    }

    src_resolved = resolve_source_file(row.get("source_file"))
    if src_resolved is None:
        res["error"] = "source_not_found"
        return res

    tmp_dir = Path(tempfile.mkdtemp(prefix="c_path_"))
    try:
        src_text = src_resolved.read_text(encoding="utf-8", errors="replace")
        inst_src = instrument_c_for_traces(src_text, target_lines)
        inst_file = tmp_dir / "inst.c"
        exe_file = tmp_dir / "prog_trace"
        inst_file.write_text(inst_src, encoding="utf-8")

        comp = subprocess.run(
            ["gcc", *gcc_flags, "-O0", "-w", str(inst_file), "-lm", "-o", str(exe_file)],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        if comp.returncode != 0:
            res["error"] = "compile_error"
            return res

        res["compile_ok"] = True
        traces: list[tuple[int, ...]] = []

        for case in tests:
            args = [str(x) for x in case] if isinstance(case, list) else [str(case)]
            trace_file = tmp_dir / "trace.log"
            trace_file.unlink(missing_ok=True)
            res["tests_executed"] += 1
            try:
                subprocess.run(
                    [str(exe_file), *args],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                res["tests_timed_out"] += 1
                continue
            except OSError:
                continue

            if trace_file.is_file():
                raw_ln = [
                    int(x)
                    for x in trace_file.read_text(encoding="utf-8", errors="replace").splitlines()
                    if x.strip().isdigit()
                ]
                compressed = tuple(rle_compress(raw_ln))
                traces.append(compressed)
                if any(ln in target_lines for ln in compressed):
                    res["target_hit_tests"] += 1

        if pred_error:
            res["error"] = f"pred_error: {pred_error}"
        elif not traces:
            res["error"] = "no_traces"
            return res

        unique_set = set(traces)
        res["unique_paths"] = len(unique_set)
        res["path_redundancy"] = round(1.0 - (len(unique_set) / len(traces)), 6)

        if len(traces) > 1:
            sims = [
                lcs_similarity(list(traces[i]), list(traces[j]))
                for i in range(len(traces))
                for j in range(i + 1, len(traces))
            ]
            res["mean_pairwise_lcs_sim"] = round(sum(sims) / len(sims), 6)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return res


def summarize_criterion(criterion: str, rows: list[dict]) -> list[dict]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    summary = []
    for model, rs in sorted(by_model.items()):
        n = len(rs)
        base = {
            "model": model,
            "criterion": criterion,
            "num_tasks": n,
            "strict_json_rate": round(sum(1 for r in rs if r.get("parse_mode") == "strict") / n, 6) if n else 0.0,
            "extracted_json_rate": round(sum(1 for r in rs if r.get("parse_mode") == "extracted") / n, 6) if n else 0.0,
            "compile_ok_rate": round(sum(1 for r in rs if r["compile_ok"]) / n, 6) if n else 0.0,
            "valid_eval_rate": round(sum(1 for r in rs if r["error"] is None) / n, 6) if n else 0.0,
            "total_tests": sum(r["num_tests"] for r in rs),
        }
        if criterion == "line":
            t_cov = sum(r["target_covered"] for r in rs)
            t_tot = sum(r["target_total"] for r in rs)
            f_cov = sum(r["file_covered_exec"] for r in rs)
            f_tot = sum(r["file_total_exec"] for r in rs)
            base.update({
                "micro_target_coverage": round(t_cov / t_tot, 6) if t_tot else 0.0,
                "macro_target_coverage": round(sum(r["target_coverage"] for r in rs) / n, 6) if n else 0.0,
                "micro_file_coverage": round(f_cov / f_tot, 6) if f_tot else 0.0,
                "macro_file_coverage": round(sum(r["file_coverage"] for r in rs) / n, 6) if n else 0.0,
                "total_crashes": sum(r["tests_crashed"] for r in rs),
            })
        elif criterion == "branch":
            b_cov = sum(r["branch_covered"] for r in rs)
            b_tot = sum(r["branch_total"] for r in rs)
            base.update({
                "micro_branch_coverage": round(b_cov / b_tot, 6) if b_tot else 0.0,
                "macro_branch_coverage": round(sum(r["branch_coverage"] for r in rs) / n, 6) if n else 0.0,
                "total_crashes": sum(r["tests_crashed"] for r in rs),
            })
        else:
            base.update({
                "avg_unique_paths": round(sum(r["unique_paths"] for r in rs) / n, 4) if n else 0.0,
                "avg_path_redundancy": round(sum(r["path_redundancy"] for r in rs) / n, 6) if n else 0.0,
                "avg_target_hit_tests": round(sum(r["target_hit_tests"] for r in rs) / n, 4) if n else 0.0,
                "avg_pairwise_lcs_sim": round(sum(r["mean_pairwise_lcs_sim"] for r in rs) / n, 6) if n else 0.0,
            })
        summary.append(base)
    return summary


def write_summary_files(out_dir: Path, summary_rows: list[dict]) -> None:
    summary_jsonl = out_dir / "summary.jsonl"
    summary_csv = out_dir / "summary.csv"

    with summary_jsonl.open("w", encoding="utf-8") as sf:
        for s in summary_rows:
            sf.write(json.dumps(s, ensure_ascii=False) + "\n")

    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with summary_csv.open("w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)


def discover_criterion_files(predictions_dir: Path, criterion: str) -> list[Path]:
    return sorted(predictions_dir.rglob(f"{criterion}_coverage_generated_tests.jsonl"))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 2 unico: valuta line, branch e path in sottocartelle dedicate."
    )
    ap.add_argument("--predictions-dir", type=Path, default=Path("outputs/1_generation"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/2_evaluation"))
    ap.add_argument(
        "--criteria",
        nargs="+",
        choices=["line", "branch", "path"],
        default=["line", "branch", "path"],
    )
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--gcc-flag", action="append", default=[])
    args = ap.parse_args()

    for criterion in args.criteria:
        files = discover_criterion_files(args.predictions_dir, criterion)
        crit_out_dir = args.out_dir / f"{criterion}_coverage"
        crit_out_dir.mkdir(parents=True, exist_ok=True)
        tasks_path = crit_out_dir / "tasks.jsonl"

        if not files:
            print(f"[{criterion}] Nessun file trovato in {args.predictions_dir}, salto.")
            continue

        rows_all: list[dict] = []
        with tasks_path.open("w", encoding="utf-8") as tf:
            for pf in files:
                rows = load_jsonl(pf)
                desc = f"{criterion}:{sanitize_name(pf.parent.name)}"
                for row in tqdm(rows, desc=desc):
                    crit = infer_criterion(row, pf)
                    if criterion in {"line", "branch"}:
                        res = evaluate_gcov_row(
                            row,
                            criterion=crit,
                            timeout=args.timeout,
                            gcc_flags=args.gcc_flag,
                        )
                    else:
                        res = evaluate_path_row(
                            row,
                            timeout=args.timeout,
                            gcc_flags=args.gcc_flag,
                        )
                    rows_all.append(res)
                    tf.write(json.dumps(res, ensure_ascii=False) + "\n")
                    tf.flush()

        summary_rows = summarize_criterion(criterion, rows_all)
        write_summary_files(crit_out_dir, summary_rows)

        err_counts = Counter(
            (r["error"] or "ok").split(":", 1)[0].strip() for r in rows_all
        )
        print(f"[{criterion}] Esiti: {dict(sorted(err_counts.items()))} -> {crit_out_dir}")


if __name__ == "__main__":
    main()