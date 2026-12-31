import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_tasks(tasks_path: Path) -> pd.DataFrame:
    rows = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Nessun record trovato in {tasks_path}")
    df = pd.DataFrame(rows)
    if "criterion" not in df.columns:
        df["criterion"] = "line"
    df["error_cat"] = (
        df["error"]
        .fillna("ok")
        .astype(str)
        .str.split(":", n=1)
        .str[0]
        .str.strip()
    )
    df["task_label"] = df.apply(
        lambda r: f"{r.get('task_id', '?')}: {r.get('task_title') or r.get('original_id') or 'task'}",
        axis=1,
    )
    return df


def short_model(name: str) -> str:
    return str(name).split("/")[-1]


def model_series_label(df: pd.DataFrame) -> pd.Series:
    base = df["model"].map(short_model)
    if "criterion" in df.columns and df["criterion"].nunique(dropna=True) > 1:
        return base + " [" + df["criterion"].fillna("line").astype(str) + "]"
    return base


def plot_coverage(summary_df: pd.DataFrame, out_path: Path) -> None:
    df = summary_df.copy()
    df["model_label"] = model_series_label(df)
    df = df.sort_values("micro_target_coverage", ascending=True)

    metrics = [
        ("micro_target_coverage", "Micro Target Cov."),
        ("macro_target_coverage", "Macro Target Cov."),
        ("valid_eval_rate", "Valid Eval Rate"),
    ]
    available = [(col, label) for col, label in metrics if col in df.columns]
    if not available:
        return

    y = np.arange(len(df))
    height = 0.8 / len(available)

    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.9 * len(df) + 1.5)))
    for i, (col, label) in enumerate(available):
        vals = df[col].astype(float).to_numpy()
        offset = (i - (len(available) - 1) / 2) * height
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
    ax.set_yticklabels(df["model_label"])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Percentuale (%)")
    ax.set_title("Confronto Coverage e Validità per Modello")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_errors(tasks_df: pd.DataFrame, out_path: Path, normalize: bool = False) -> None:
    df = tasks_df.copy()
    df["model_label"] = model_series_label(df)

    ct = pd.crosstab(df["model_label"], df["error_cat"])
    preferred_order = [
        "ok",
        "no_tests",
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
        title = "Distribuzione Esiti per Modello (Normalizzata)"
    else:
        plot_df = ct
        xlabel = "Numero di task"
        title = "Distribuzione Esiti per Modello"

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


def plot_heatmap(tasks_df: pd.DataFrame, out_path: Path) -> None:
    df = tasks_df.copy()
    df["model_label"] = model_series_label(df)

    task_order = (
        df[["task_id", "task_label"]]
        .drop_duplicates()
        .sort_values("task_id", key=lambda s: pd.to_numeric(s, errors="coerce"))["task_label"]
        .tolist()
    )
    model_order = sorted(df["model_label"].unique())

    pivot = df.pivot_table(
        index="model_label",
        columns="task_label",
        values="target_coverage",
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
    cbar.set_label("Target Line Coverage (%)")
    ax.set_title("Heatmap Target Coverage: Modello × Task")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_tests_vs_coverage(tasks_df: pd.DataFrame, out_path: Path) -> None:
    df = tasks_df.copy()
    if "num_tests" not in df.columns or "target_coverage" not in df.columns:
        return

    df["model_label"] = model_series_label(df)
    crashed_col = df["tests_crashed"] if "tests_crashed" in df.columns else pd.Series(0, index=df.index)
    df["has_crash"] = pd.to_numeric(crashed_col, errors="coerce").fillna(0) > 0

    models = sorted(df["model_label"].unique())
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, model in enumerate(models):
        color = cmap(i % 10)
        sub = df[df["model_label"] == model]
        ok_sub = sub[~sub["has_crash"]]
        crash_sub = sub[sub["has_crash"]]

        if not ok_sub.empty:
            ax.scatter(
                ok_sub["num_tests"],
                ok_sub["target_coverage"] * 100,
                color=color,
                alpha=0.75,
                s=45,
                edgecolors="none",
                label=model,
            )
        if not crash_sub.empty:
            ax.scatter(
                crash_sub["num_tests"],
                crash_sub["target_coverage"] * 100,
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
        crash_handle = plt.Line2D(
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
        handles.append(crash_handle)
        labels.append(f"Task con crash ({crash_count})")

    ax.set_xlabel("Numero di test generati (num_tests)")
    ax.set_ylabel("Target Line Coverage (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Numero di Test vs Target Coverage (Crash evidenziati)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc="upper left", title="Modello / Stato")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Genera grafici da summary.csv e tasks.jsonl.")
    ap.add_argument(
        "--summary",
        type=Path,
        default=Path("outputs/2_evaluation/summary.csv"),
    )
    ap.add_argument(
        "--tasks",
        type=Path,
        default=Path("outputs/2_evaluation/tasks.jsonl"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/3_graphs"),
    )
    ap.add_argument("--normalize-errors", action="store_true", help="Barre errori in % anziché conteggi.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.read_csv(args.summary)
    tasks_df = load_tasks(args.tasks)

    plot_coverage(summary_df, args.out_dir / "coverage_comparison.png")
    plot_errors(tasks_df, args.out_dir / "error_breakdown.png", normalize=args.normalize_errors)
    plot_heatmap(tasks_df, args.out_dir / "heatmap_model_task.png")
    plot_tests_vs_coverage(tasks_df, args.out_dir / "tests_vs_coverage.png")

    print(f"Grafici salvati in {args.out_dir}")


if __name__ == "__main__":
    main()