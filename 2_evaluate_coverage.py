"""
Stage 2 — Valutazione dinamica dei test argv su programmi C.

Cosa fa questo script:
0. Legge e valida i parametri CLI.
1. Individua i file JSONL generati nello Stage 1 per i criteri richiesti.
2. Compila ed esegue i test su ogni sorgente C (gcov per line/branch, strumentazione per path),
   supportando il resume per modello e il completamento dei task parziali tramite tasks.jsonl esistente.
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
    load_existing_tasks_index,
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
    ap.add_argument("--resume", action="store_true", help="Precarica tasks.jsonl esistente, salta i modelli completi e completa quelli parziali.")
    args = ap.parse_args()

    # 1. Ciclo sui criteri di copertura richiesti
    for criterion in args.criteria:
        files = discover_criterion_files(args.in_dir, criterion)
        crit_out_dir = args.out_dir / f"{criterion}_coverage"
        crit_out_dir.mkdir(parents=True, exist_ok=True)
        tasks_path = crit_out_dir / "tasks.jsonl"

        existing_by_model, existing_by_pair = (
            load_existing_tasks_index(tasks_path) if args.resume else ({}, {})
        )

        if not files and not existing_by_model:
            print(f"[{criterion}] Nessun file trovato in {args.in_dir}, salto.")
            continue

        # Pre-scansiona i file dello Stage 1 per conoscere il numero atteso di task per modello
        gen_batches: list[tuple[Path, list[dict]]] = []
        expected_by_model: dict[str, int] = {}
        for pred_file in files:
            rows = load_generation_rows(pred_file)
            gen_batches.append((pred_file, rows))
            for row in rows:
                row_model = str(row.get("model") or "unknown").strip()
                expected_by_model[row_model] = expected_by_model.get(row_model, 0) + 1

        # 2. Esecuzione e raccolta metriche per task
        rows_all: list[dict] = []
        skipped_models: set[str] = set()
        partial_models: set[str] = set()
        seen_models: set[str] = set()
        used_pairs: set[tuple[str, str]] = set()

        for pred_file, rows in gen_batches:
            model_name = sanitize_name(pred_file.parent.name)
            pbar = tqdm(rows, desc=f"{criterion}:{model_name}")
            for row in pbar:
                row_model = str(row.get("model") or "unknown").strip()
                task_id = str(row.get("task_id") or "").strip()
                seen_models.add(row_model)

                existing_count = len(existing_by_model.get(row_model, []))
                expected_count = expected_by_model.get(row_model, 0)
                is_complete = args.resume and expected_count > 0 and existing_count >= expected_count

                if is_complete:
                    skipped_models.add(row_model)
                    pair_key = (row_model, task_id)
                    if task_id and pair_key in existing_by_pair and pair_key not in used_pairs:
                        rows_all.append(existing_by_pair[pair_key])
                        used_pairs.add(pair_key)
                    continue

                if args.resume and task_id and (row_model, task_id) in existing_by_pair:
                    partial_models.add(row_model)
                    pair_key = (row_model, task_id)
                    if pair_key not in used_pairs:
                        rows_all.append(existing_by_pair[pair_key])
                        used_pairs.add(pair_key)
                    continue

                if args.resume and existing_count > 0:
                    partial_models.add(row_model)

                crit = infer_criterion(row, pred_file)
                if criterion in {"line", "branch"}:
                    res = evaluate_gcov_row(row, criterion=crit, timeout=args.timeout)
                else:
                    res = evaluate_path_row(row, timeout=args.timeout)
                rows_all.append(res)
                if task_id:
                    used_pairs.add((row_model, task_id))

        # Preserva eventuali modelli completi assenti dai file correnti o righe non indicizzate
        if args.resume:
            for model_name, prev_rows in existing_by_model.items():
                if model_name not in seen_models:
                    rows_all.extend(prev_rows)
                    skipped_models.add(model_name)
                else:
                    for prev_row in prev_rows:
                        task_id = str(prev_row.get("task_id") or "").strip()
                        pair_key = (model_name, task_id)
                        if not task_id:
                            rows_all.append(prev_row)
                        elif pair_key not in used_pairs and model_name in skipped_models:
                            rows_all.append(prev_row)
                            used_pairs.add(pair_key)

        with tasks_path.open("w", encoding="utf-8") as tf:
            for res in rows_all:
                tf.write(json.dumps(res, ensure_ascii=False) + "\n")

        # 3. Aggregazione e salvataggio summary
        summary_rows = summarize_criterion(criterion, rows_all)
        write_summary_files(crit_out_dir, summary_rows)

        # 4. Riepilogo esiti su stdout
        if skipped_models or partial_models:
            tqdm.write(
                f"[{criterion}] Resume: {len(skipped_models)} modelli completi saltati, "
                f"{len(partial_models)} modelli completati parzialmente."
            )
        err_counts = Counter((r["error"] or "ok").split(":", 1)[0].strip() for r in rows_all)
        tqdm.write(f"[{criterion}] Esiti: {dict(sorted(err_counts.items()))} -> {crit_out_dir}")


if __name__ == "__main__":
    main()