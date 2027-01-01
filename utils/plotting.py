"""Utility condivise per la generazione dei grafici di valutazione dello Stage 3."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.llm_clients import MODELS

CRITERIA = ("line", "branch", "path")

METRIC_BY_CRITERION: dict[str, str] = {
    "line": "micro_target_coverage",
    "branch": "micro_branch_coverage",
    "path": "avg_unique_paths",
}


def load_tasks_df(path: Path) -> pd.DataFrame:
    """Carica tasks.jsonl e aggiunge categorie di errore ed esito (ok_strict / ok_extracted)."""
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

    # Retrocompatibilità: se parse_mode non è presente nei vecchi JSONL, assume strict
    parse_mode = (
        df["parse_mode"].fillna("strict").astype(str)
        if "parse_mode" in df.columns
        else pd.Series("strict", index=df.index)
    )
    df["outcome_cat"] = np.where(
        df["error_cat"] == "ok",
        np.where(parse_mode == "extracted", "ok_extracted", "ok_strict"),
        df["error_cat"],
    )
    df["task_label"] = df.apply(
        lambda r: f"{r.get('task_id', '?')}: {r.get('task_title') or r.get('original_id') or 'task'}",
        axis=1,
    )
    return df


def short_model(name: str) -> str:
    """Riduce un model_id al solo nome finale per etichette più leggibili."""
    return str(name).split("/")[-1]


def enrich_summary_with_model_meta(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge release_year, params_b, active_params_b e backend dal dizionario MODELS."""
    df = summary_df.copy()
    df["release_year"] = df["model"].map(lambda m: MODELS[m].release_year if m in MODELS else pd.NA)
    df["params_b"] = df["model"].map(lambda m: MODELS[m].params_b if m in MODELS else pd.NA)
    df["active_params_b"] = df["model"].map(lambda m: MODELS[m].active_params_b if m in MODELS else pd.NA)
    df["backend"] = df["model"].map(lambda m: MODELS[m].backend if m in MODELS else "unknown")
    return df


def plot_coverage_gcov(summary_df: pd.DataFrame, criterion: str, out_path: Path) -> None:
    """Genera il grafico a barre orizzontali di coverage (micro/macro) e validità."""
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
    """Genera le barre impilate degli esiti, separando ok_strict e ok_extracted."""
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
        xlabel, title = "Quota task (%)", f"Distribuzione Esiti - {criterion} (Normalizzata)"
    else:
        plot_df = ct
        xlabel, title = "Numero di task", f"Distribuzione Esiti - {criterion}"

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
    """Genera la heatmap modello x task per la copertura target o branch."""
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
        index="model_short", columns="task_label", values=value_col, aggfunc="mean"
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
    """Genera lo scatter numero di test vs coverage, evidenziando i task con crash."""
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
                ok_sub["num_tests"], ok_sub[value_col] * 100,
                color=color, alpha=0.75, s=45, edgecolors="none", label=model,
            )
        if not crash_sub.empty:
            ax.scatter(
                crash_sub["num_tests"], crash_sub[value_col] * 100,
                facecolors="none", edgecolors="#d62728", linewidths=1.8,
                marker="o", s=95, zorder=5, label="_nolegend_",
            )

    crash_count = int(df["has_crash"].sum())
    handles, labels = ax.get_legend_handles_labels()
    if crash_count > 0:
        handles.append(
            plt.Line2D(
                [0], [0], marker="o", color="w", label=f"Task con crash ({crash_count})",
                markerfacecolor="none", markeredgecolor="#d62728", markeredgewidth=1.8, markersize=8,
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
    """Genera il doppio pannello per diversità, ridondanza e similarità LCS dei path."""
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


def plot_release_year_scatter(summary_df: pd.DataFrame, criterion: str, out_path: Path) -> None:
    """Scatter metrica principale vs anno di uscita, con marker scalati su params_b."""
    metric_col = METRIC_BY_CRITERION.get(criterion)
    if not metric_col or metric_col not in summary_df.columns:
        return

    df = enrich_summary_with_model_meta(summary_df) if "release_year" not in summary_df.columns else summary_df.copy()
    local_df = df[df["backend"] != "api"].copy()
    local_df["release_year"] = pd.to_numeric(local_df["release_year"], errors="coerce")
    local_df["params_b"] = pd.to_numeric(local_df["params_b"], errors="coerce")
    local_df[metric_col] = pd.to_numeric(local_df[metric_col], errors="coerce")
    local_df = local_df.dropna(subset=["release_year", metric_col])
    if local_df.empty:
        return

    scale = 1.0 if criterion == "path" else 100.0
    y_vals = local_df[metric_col] * scale
    sizes = (local_df["params_b"].fillna(7.0).clip(lower=1.0) * 35.0).tolist()

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.scatter(
        local_df["release_year"],
        y_vals,
        s=sizes,
        alpha=0.8,
        edgecolors="black",
        linewidths=0.8,
    )

    for (_, row), y_val in zip(local_df.iterrows(), y_vals):
        label = short_model(row["model"])
        if pd.notna(row["params_b"]) and row["params_b"] > 0:
            label = f"{label} ({row['params_b']:.1f}B)"
        ax.annotate(label, (row["release_year"], y_val), textcoords="offset points", xytext=(6, 4), fontsize=8)

    api_df = df[df["backend"] == "api"].copy()
    api_df[metric_col] = pd.to_numeric(api_df[metric_col], errors="coerce")
    api_df = api_df.dropna(subset=[metric_col])
    for _, row in api_df.iterrows():
        val = float(row[metric_col]) * scale
        fmt = f"{val:.2f}" if criterion == "path" else f"{val:.1f}%"
        ax.axhline(val, linestyle="--", linewidth=1.2, label=f"API ref: {short_model(row['model'])} ({fmt})")

    y_label = "Media path unici / task" if criterion == "path" else f"{metric_col} (%)"
    ax.set_title(f"{criterion.capitalize()}: {metric_col} vs anno di uscita")
    ax.set_xlabel("Anno di uscita")
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle=":", alpha=0.5)
    if not api_df.empty:
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_params_vs_coverage(summary_df: pd.DataFrame, criterion: str, out_path: Path) -> None:
    """Scatter parametri (params_b) vs metrica principale, colorato per anno di uscita."""
    metric_col = METRIC_BY_CRITERION.get(criterion)
    if not metric_col or metric_col not in summary_df.columns:
        return

    df = enrich_summary_with_model_meta(summary_df) if "params_b" not in summary_df.columns else summary_df.copy()
    local_df = df[df["backend"] != "api"].copy()
    local_df["params_b"] = pd.to_numeric(local_df["params_b"], errors="coerce")
    local_df["release_year"] = pd.to_numeric(local_df["release_year"], errors="coerce")
    local_df[metric_col] = pd.to_numeric(local_df[metric_col], errors="coerce")
    local_df = local_df.dropna(subset=["params_b", metric_col])
    local_df = local_df[local_df["params_b"] > 0]
    if local_df.empty:
        return

    scale = 1.0 if criterion == "path" else 100.0
    y_vals = local_df[metric_col] * scale

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sc = ax.scatter(
        local_df["params_b"],
        y_vals,
        c=local_df["release_year"],
        s=110,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.8,
    )

    for (_, row), y_val in zip(local_df.iterrows(), y_vals):
        ax.annotate(short_model(row["model"]), (row["params_b"], y_val), textcoords="offset points", xytext=(6, 4), fontsize=8)

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Anno di uscita")
    y_label = "Media path unici / task" if criterion == "path" else f"{metric_col} (%)"
    ax.set_title(f"{criterion.capitalize()}: {metric_col} vs parametri (B)")
    ax.set_xlabel("Parametri (B)")
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_criteria_comparison(summaries: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Confronta i modelli sullo score principale di ciascun criterio disponibile."""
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
            rows.append({"model_short": short_model(r["model"]), "criterion": crit, "score": float(r[col]) * 100})

    if len({r["criterion"] for r in rows}) < 2:
        return

    comp = pd.DataFrame(rows).pivot_table(index="model_short", columns="criterion", values="score", aggfunc="mean")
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
            ax.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.5)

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