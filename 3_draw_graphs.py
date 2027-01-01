"""
Stage 3 — Generazione dei grafici di valutazione per la pipeline C.

Cosa fa questo script:
0. Legge e valida i parametri CLI.
1. Carica summary.csv, tasks.jsonl e arricchisce il summary con i metadati dei modelli.
2. Genera i grafici per criterio delegando a utils.plotting.
3. Produce il confronto trasversale tra criteri se disponibili.
"""

import argparse
from pathlib import Path

import pandas as pd

from utils.plotting import (
    CRITERIA,
    enrich_summary_with_model_meta,
    load_tasks_df,
    plot_coverage_gcov,
    plot_criteria_comparison,
    plot_errors,
    plot_heatmap,
    plot_params_vs_coverage,
    plot_path_metrics,
    plot_release_year_scatter,
    plot_tests_vs_coverage,
)


def main() -> None:
    # 0. Lettura argomenti CLI inline
    ap = argparse.ArgumentParser(description="Stage 3: genera grafici da outputs/2_evaluation/{line,branch,path}_coverage/.")
    ap.add_argument("--in-dir", type=Path, default=Path("outputs/2_evaluation"), help="Cartella radice contenente le sottocartelle *_coverage dello Stage 2.")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/3_graphs"), help="Cartella in cui salvare i grafici generati.")
    ap.add_argument("--criteria", nargs="+", choices=list(CRITERIA), default=list(CRITERIA), help="Criteri di copertura da includere nei grafici.")
    ap.add_argument("--normalize-errors", action="store_true", help="Normalizza le barre degli esiti in percentuale per modello.")
    args = ap.parse_args()

    # 1. Preparazione cartelle di output e caricamento metriche per criterio
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, pd.DataFrame] = {}

    for criterion in args.criteria:
        crit_eval_dir = args.in_dir / f"{criterion}_coverage"
        summary_path = crit_eval_dir / "summary.csv"
        tasks_path = crit_eval_dir / "tasks.jsonl"

        if not summary_path.is_file() or not tasks_path.is_file():
            print(f"[{criterion}] File mancanti in {crit_eval_dir}, salto.")
            continue

        summary_df = pd.read_csv(summary_path)
        tasks_df = load_tasks_df(tasks_path)
        if summary_df.empty or tasks_df.empty:
            print(f"[{criterion}] Nessun dato in {crit_eval_dir}, salto.")
            continue

        enriched_summary = enrich_summary_with_model_meta(summary_df)
        summaries[criterion] = enriched_summary
        crit_out_dir = args.out_dir / criterion
        crit_out_dir.mkdir(parents=True, exist_ok=True)

        # 2. Produzione grafici specifici del criterio
        plot_errors(tasks_df, criterion, crit_out_dir / "error_breakdown.png", normalize=args.normalize_errors)
        plot_release_year_scatter(enriched_summary, criterion, crit_out_dir / "coverage_vs_year.png")
        plot_params_vs_coverage(enriched_summary, criterion, crit_out_dir / "coverage_vs_params.png")
        if criterion == "path":
            if "avg_unique_paths" in summary_df.columns:
                plot_path_metrics(summary_df, crit_out_dir / "path_metrics.png")
        else:
            plot_coverage_gcov(summary_df, criterion, crit_out_dir / "coverage_comparison.png")
            plot_heatmap(tasks_df, criterion, crit_out_dir / "heatmap_model_task.png")
            plot_tests_vs_coverage(tasks_df, criterion, crit_out_dir / "tests_vs_coverage.png")

    # 3. Confronto trasversale tra criteri
    if len(summaries) >= 2:
        plot_criteria_comparison(summaries, args.out_dir / "criteria_comparison.png")

    print(f"Grafici salvati in {args.out_dir}")


if __name__ == "__main__":
    main()