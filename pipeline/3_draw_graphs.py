import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CRITERIA = ("line", "branch", "path")


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "error" in df.columns:
        df["error_cat"] = (
            df["error"]
            .fillna("ok")
            .astype(str)
            .str.split(":", n=1)
            .str[0]
            .str.strip()
        )
    else:
        df["error_cat"] = "ok"

    if "parse_mode" in df.columns:
        pm = df["parse_mode"].fillna("strict").astype(str)
    else:
        pm = pd.Series("strict", index=df.index)

    df["outcome_cat"] = np.where(
        df["error_cat"] == "ok",
        np.where(pm == "extracted", "ok_extracted", "ok_strict"),
        df["error_cat"],
    )

    df["task_label"] = df.apply(
        lambda r: f"{r.get('task_id', '?')}: {r.get('task_title') or r.get('original_id') or 'task'}",
        axis=1,
    )
    return df


def short_model(name: str) -> str:
    return str(name).split("/")[-1]


def plot_coverage_gcov(summary_df: pd.DataFrame, criterion: str, out_path: Path) -> None:
    df = summary_df.copy()
    df["model_short"] = df["model"].map(short_model)

    if criterion == "branch":
        candidates = [
            ("micro_branch_coverage", "Micro Branch Cov."),
            ("macro_branch_coverage", "Macro Branch Cov."),
            ("valid_eval_rate", "Valid Eval Rate"),
        ]
        sort_col = "micro_branch_coverage" if "micro_branch_coverage" in df.columns else "valid_eval_rate"
    else:
        candidates = [
            ("micro_target_coverage", "Micro Target Cov."),
            ("macro_target_coverage", "Macro Target Cov."),
            ("valid_eval_rate", "Valid Eval Rate"),
        ]
        sort_col = "micro_target_coverage" if "micro_target_coverage" in df.columns else "valid_eval_rate"

    metrics = [(col, lbl) for col, lbl in candidates if col in df.columns]
    if not metrics:
        return

    df = df.sort_values(sort_col, ascending=True)
    y = np.arange(len(df))
    height = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.9 * len(df) + 1.5)))
    for i, (col, label) in enumerate(metrics):
        vals = df[col].astype(float).to_numpy()
        offset = (i - (len(metrics) - 1) / 2) * height
        bars = ax.barh(y + offset, vals * 100, height=height, label=label)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_width() + 1.0,
                bar.get_y() + bar.get_height() / 2,
                f"{v * 100:.1f}%",
                va="center",
                ha="left",
                fontsize=8.5,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(df["model_short"])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Percentuale (%)")
    ax.set_title(f"Confronto Coverage e Validità ({criterion})")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_errors(tasks_df: pd.DataFrame, criterion: str, out_path: Path, normalize: bool = False) -> None:
    df = tasks_df.copy()
    df["model_short"] = df["model"].map(short_model)
    cat_col = "outcome_cat" if "outcome_cat" in df.columns else "error_cat"

    ct = pd.crosstab(df["model_short"], df[cat_col])
    preferred_order = [
        "ok_strict",
        "ok_extracted",
        "ok",
        "no_tests",
        "no_traces",
        "pred_error",
        "gcda_missing",
        "gcov_error",
        "compile_error",
        "link_error",
        "source_not_found",
    ]
    cols = [c for c in preferred_order if c in ct.columns] + [
        c for c in ct.columns if c not in preferred_order
    ]
    ct = ct[cols]

    if normalize:
        plot_df = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100
        xlabel = "Quota task (%)"
        title = f"Distribuzione Esiti - {criterion} (Normalizzata)"
    else:
        plot_df = ct
        xlabel = "Numero di task"
        title = f"Distribuzione Esiti - {criterion}"

    fig, ax = plt.subplots(figsize=(10, max(4.2, 0.8 * len(plot_df) + 1.5)))
    left = np.zeros(len(plot_df))
    y = np.arange(len(plot_df))

    for col in plot_df.columns:
        vals = plot_df[col].fillna(0).to_numpy()
        ax.barh(y, vals, left=left, label=col)
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df.index)
    if normalize:
        ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Esito")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_heatmap(tasks_df: pd.DataFrame, criterion: str, out_path: Path) -> None:
    value_col = "branch_coverage" if criterion == "branch" else "target_coverage"
    if value_col not in tasks_df.columns:
        return

    df = tasks_df.copy()
    df["model_short"] = df["model"].map(short_model)

    task_order = (
        df[["task_id", "task_label"]]
        .drop_duplicates()
        .sort_values("task_id", key=lambda s: pd.to_numeric(s, errors="coerce"))["task_label"]
        .tolist()
    )
    model_order = sorted(df["model_short"].unique())

    pivot = df.pivot_table(
        index="model_short",
        columns="task_label",
        values=value_col,
        aggfunc="mean",
    ).reindex(index=model_order, columns=task_order)

    matrix = pivot.to_numpy(dtype=float) * 100

    fig, ax = plt.subplots(
        figsize=(max(9, 0.65 * len(task_order) + 3), max(4, 0.75 * len(model_order) + 2))
    )
    im = ax.imshow(matrix, aspect="auto", vmin=0, vmax=100, cmap="YlGnBu")

    ax.set_xticks(np.arange(len(task_order)))
    ax.set_xticklabels(task_order, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(model_order)))
    ax.set_yticklabels(model_order, fontsize=9)

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = matrix[r, c]
            if np.isnan(val):
                txt, color = "—", "#555555"
            else:
                txt = f"{val:.0f}"
                color = "white" if val >= 55 else "#111111"
            ax.text(c, r, txt, ha="center", va="center", color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label(f"{criterion.capitalize()} Coverage (%)")
    ax.set_title(f"Heatmap {criterion.capitalize()} Coverage: Modello × Task")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_tests_vs_coverage(tasks_df: pd.DataFrame, criterion: str, out_path: Path) -> None:
    value_col = "branch_coverage" if criterion == "branch" else "target_coverage"
    if "num_tests" not in tasks_df.columns or value_col not in tasks_df.columns:
        return

    df = tasks_df.copy()
    df["model_short"] = df["model"].map(short_model)
    crashed_col = df["tests_crashed"] if "tests_crashed" in df.columns else pd.Series(0, index=df.index)
    df["has_crash"] = pd.to_numeric(crashed_col, errors="coerce").fillna(0) > 0

    models = sorted(df["model_short"].unique())
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, model in enumerate(models):
        color = cmap(i % 10)
        sub = df[df["model_short"] == model]
        ok_sub = sub[~sub["has_crash"]]
        crash_sub = sub[sub["has_crash"]]

        if not ok_sub.empty:
            ax.scatter(
                ok_sub["num_tests"],
                ok_sub[value_col] * 100,
                color=color,
                alpha=0.75,
                s=45,
                edgecolors="none",
                label=model,
            )
        if not crash_sub.empty:
            ax.scatter(
                crash_sub["num_tests"],
                crash_sub[value_col] * 100,
                facecolors="none",
                edgecolors="#d62728",
                linewidths=1.8,
                marker="o",
                s=95,
                zorder=5,
                label="_nolegend_",
            )

    crash_count = int(df["has_crash"].sum())
    handles, labels = ax.get_legend_handles_labels()
    if crash_count > 0:
        handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label=f"Task con crash ({crash_count})",
                markerfacecolor="none",
                markeredgecolor="#d62728",
                markeredgewidth=1.8,
                markersize=8,
            )
        )
        labels.append(f"Task con crash ({crash_count})")

    ax.set_xlabel("Numero di test generati (num_tests)")
    ax.set_ylabel(f"{criterion.capitalize()} Coverage (%)")
    ax.set_ylim(-5, 105)
    ax.set_title(f"Numero di Test vs {criterion.capitalize()} Coverage")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc="upper left", title="Modello / Stato")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_path_metrics(summary_df: pd.DataFrame, out_path: Path) -> None:
    df = summary_df.copy()
    df["model_short"] = df["model"].map(short_model)
    df = df.sort_values("avg_unique_paths", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, max(4.2, 0.8 * len(df) + 1.5)))
    y = np.arange(len(df))

    axes[0].barh(y, df["avg_unique_paths"], color="#2b6cb0")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["model_short"])
    axes[0].set_xlabel("Media path unici / task")
    axes[0].set_title("Diversità dei Percorsi")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    red = df["avg_path_redundancy"].astype(float).to_numpy() * 100
    lcs = df["avg_pairwise_lcs_sim"].astype(float).to_numpy() * 100
    axes[1].barh(y - 0.18, red, height=0.36, label="Ridondanza (%)")
    axes[1].barh(y + 0.18, lcs, height=0.36, label="Similarità LCS (%)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(df))
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("Percentuale (%)")
    axes[1].set_title("Ridondanza e Similarità LCS")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_criteria_comparison(summaries: dict[str, pd.DataFrame], out_path: Path) -> None:
    rows = []
    for crit, df in summaries.items():
        if df.empty:
            continue
        col = (
            "micro_target_coverage"
            if crit == "line" and "micro_target_coverage" in df.columns
            else "micro_branch_coverage"
            if crit == "branch" and "micro_branch_coverage" in df.columns
            else "avg_pairwise_lcs_sim"
            if "avg_pairwise_lcs_sim" in df.columns
            else None
        )
        if col is None:
            continue
        for _, r in df.iterrows():
            rows.append({
                "model_short": short_model(r["model"]),
                "criterion": crit,
                "score": float(r[col]) * 100,
            })

    if len({r["criterion"] for r in rows}) < 2:
        return

    comp = pd.DataFrame(rows).pivot_table(
        index="model_short", columns="criterion", values="score", aggfunc="mean"
    )
    models = sorted(comp.index)
    crits = [c for c in CRITERIA if c in comp.columns]
    y = np.arange(len(models))
    width = 0.8 / len(crits)

    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.9 * len(models) + 1.5)))
    for i, c in enumerate(crits):
        vals = comp.reindex(models)[c].fillna(0).to_numpy()
        offset = (i - (len(crits) - 1) / 2) * width
        bars = ax.barh(y + offset, vals, height=width, label=c)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_width() + 1.0,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%",
                va="center",
                ha="left",
                fontsize=8.5,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Score principale (%)")
    ax.set_title("Confronto Trasversale tra Criteri (line / branch / path)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 3: genera grafici da outputs/2_evaluation/{line,branch,path}_coverage/."
    )
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/2_evaluation"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/3_graphs"))
    ap.add_argument("--criteria", nargs="+", choices=list(CRITERIA), default=list(CRITERIA))
    ap.add_argument("--normalize-errors", action="store_true", help="Barre errori in % anziché conteggi.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, pd.DataFrame] = {}

    for criterion in args.criteria:
        crit_eval_dir = args.eval_dir / f"{criterion}_coverage"
        summary_path = crit_eval_dir / "summary.csv"
        tasks_path = crit_eval_dir / "tasks.jsonl"

        if not summary_path.is_file() or not tasks_path.is_file():
            print(f"[{criterion}] File mancanti in {crit_eval_dir}, salto.")
            continue

        summary_df = pd.read_csv(summary_path)
        tasks_df = load_jsonl(tasks_path)
        if summary_df.empty or tasks_df.empty:
            print(f"[{criterion}] Nessun dato in {crit_eval_dir}, salto.")
            continue

        summaries[criterion] = summary_df
        crit_out_dir = args.out_dir / criterion
        crit_out_dir.mkdir(parents=True, exist_ok=True)

        plot_errors(tasks_df, criterion, crit_out_dir / "error_breakdown.png", normalize=args.normalize_errors)
        if criterion == "path":
            if "avg_unique_paths" in summary_df.columns:
                plot_path_metrics(summary_df, crit_out_dir / "path_metrics.png")
        else:
            plot_coverage_gcov(summary_df, criterion, crit_out_dir / "coverage_comparison.png")
            plot_heatmap(tasks_df, criterion, crit_out_dir / "heatmap_model_task.png")
            plot_tests_vs_coverage(tasks_df, criterion, crit_out_dir / "tests_vs_coverage.png")

    if len(summaries) >= 2:
        plot_criteria_comparison(summaries, args.out_dir / "criteria_comparison.png")

    print(f"Grafici salvati in {args.out_dir}")


if __name__ == "__main__":
    main()