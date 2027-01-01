"""
Stage 2 — Valutazione dinamica dei test argv su programmi C.

Cosa fa questo script:
0. Legge e valida i parametri CLI.
1. Individua i file JSONL generati nello Stage 1 per i criteri richiesti.
2. Compila ed esegue i test su ogni sorgente C (gcov per line/branch, strumentazione per path).
3. Scrive i risultati per task in tasks.jsonl e le aggregazioni in summary.jsonl / summary.csv.
4. Stampa un riepilogo sintetico delle categorie di esito per criterio.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from utils.coverage_eval import (
    discover_criterion_files,
    evaluate_gcov_row,
    evaluate_path_row,
    infer_criterion,
    load_generation_rows,
    summarize_criterion,
    write_summary_files,
)
from utils.pipeline_io import sanitize_name


def main() -> None:
    # 0. Lettura argomenti CLI inline
    ap = argparse.ArgumentParser(description="Stage 2: valuta line, branch e path in sottocartelle dedicate.")
    ap.add_argument("--in-dir", type=Path, default=Path("outputs/1_generation"), help="Cartella radice contenente i JSONL generati nello Stage 1.")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/2_evaluation"), help="Cartella radice in cui salvare tasks.jsonl e summary.* per criterio.")
    ap.add_argument("--criteria", nargs="+", choices=["line", "branch", "path"], default=["line", "branch", "path"], help="Criteri di copertura da valutare.")
    ap.add_argument("--timeout", type=float, default=2.0, help="Timeout (secondi) per l'esecuzione di ogni singolo caso argv.")
    args = ap.parse_args()

    # 1. Ciclo sui criteri di copertura richiesti
    for criterion in args.criteria:
        files = discover_criterion_files(args.in_dir, criterion)
        crit_out_dir = args.out_dir / f"{criterion}_coverage"
        crit_out_dir.mkdir(parents=True, exist_ok=True)
        tasks_path = crit_out_dir / "tasks.jsonl"

        if not files:
            print(f"[{criterion}] Nessun file trovato in {args.in_dir}, salto.")
            continue

        # 2. Esecuzione e raccolta metriche per task
        rows_all: list[dict] = []
        with tasks_path.open("w", encoding="utf-8") as tf:
            for pred_file in files:
                rows = load_generation_rows(pred_file)
                pbar = tqdm(rows, desc=f"{criterion}:{sanitize_name(pred_file.parent.name)}")
                for row in pbar:
                    crit = infer_criterion(row, pred_file)
                    if criterion in {"line", "branch"}:
                        res = evaluate_gcov_row(row, criterion=crit, timeout=args.timeout)
                    else:
                        res = evaluate_path_row(row, timeout=args.timeout)
                    rows_all.append(res)
                    tf.write(json.dumps(res, ensure_ascii=False) + "\n")
                    tf.flush()

        # 3. Aggregazione e salvataggio summary
        summary_rows = summarize_criterion(criterion, rows_all)
        write_summary_files(crit_out_dir, summary_rows)

        # 4. Riepilogo esiti su stdout
        err_counts = Counter((r["error"] or "ok").split(":", 1)[0].strip() for r in rows_all)
        tqdm.write(f"[{criterion}] Esiti: {dict(sorted(err_counts.items()))} -> {crit_out_dir}")


if __name__ == "__main__":
    main()