"""Génère les 4 graphiques haute résolution du rapport à partir des CSV de `results/`.

Usage :
    python scripts/generate_plots.py

Figures produites dans `results/figures/` :
1. `scalability_benchmarks.png` : Temps (préparation & itérations) + Speedup réel vs linéaire (2, 4, 6 workers).
2. `top20_pr_and_ratio.png`     : Top 15 PageRank classique (2018) vs Top 15 Ratio PPR/PR (Nantes 2018).
3. `ppr_threshold_selection.png`: Compromis couverture de masse PPR vs % du graphe retenu (justification 10/N).
4. `evolution_2008_vs_2018.png` : Évolution structurelle et disparition des pages d'années entre 2008 et 2018.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

# Style global propre, lisible sur GitHub (fond blanc, police sans-serif, grille discrète)
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#e2e2e2",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
    }
)


def plot_scalability() -> Path:
    """Figure 1 : Temps par itération + Speedup 2 / 4 / 6 workers (100 % Wikipedia 2018)."""
    df = pd.read_csv(RESULTS_DIR / "benchmarks.csv")
    df_2018 = df[df["dataset_label"] == "full_2018"].sort_values("cluster_nodes").reset_index(drop=True)

    nodes = df_2018["cluster_nodes"].to_numpy()
    pr_iter = df_2018["pr_avg_iter_s"].to_numpy()
    ppr_iter = df_2018["ppr_avg_iter_s"].to_numpy()
    prep_s = df_2018["prep_graph_s"].to_numpy()

    pr_speedup = pr_iter[0] / pr_iter
    ppr_speedup = ppr_iter[0] / ppr_iter
    ideal_speedup = nodes / nodes[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.suptitle(
        "Scalabilité sur Google Cloud Dataproc — Wikipedia 2018 (13,68M pages · 163,36M liens · n2-highmem-2)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # --- Panneau gauche : Temps moyen par itération & préparation ---
    x = np.arange(len(nodes))
    width = 0.26

    b1 = ax1.bar(x - width, pr_iter, width, label="PR — moy. / itération (s)", color="#2563eb", zorder=3)
    b2 = ax1.bar(x, ppr_iter, width, label="PPR Nantes — moy. / itération (s)", color="#0ea5e9", zorder=3)
    b3 = ax1.bar(x + width, prep_s / 3.0, width, label="Préparation graphe / 3 (échelle)", color="#f59e0b", alpha=0.85, zorder=3)

    for bar, val in zip(b1, pr_iter):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{val:.1f}s", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1e40af")
    for bar, val in zip(b2, ppr_iter):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{val:.1f}s", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0369a1")
    for bar, val in zip(b3, prep_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{val:.0f}s", ha="center", va="bottom", fontsize=8.5, color="#b45309")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{n} workers\n({n*2} vCPU)" for n in nodes])
    ax1.set_ylabel("Temps (secondes)")
    ax1.set_title("Temps par itération (PR & PPR) et préparation graphe")
    ax1.set_ylim(0, max(max(pr_iter), max(prep_s / 3.0)) * 1.22)
    ax1.legend(frameon=True, facecolor="white", loc="upper right", fontsize=9)

    # --- Panneau droit : Speedup réel vs linéaire idéal ---
    ax2.plot(nodes, ideal_speedup, "--", color="#64748b", linewidth=1.8, label="Speedup linéaire idéal (1×, 2×, 3×)", zorder=2)
    ax2.plot(nodes, pr_speedup, "-o", color="#2563eb", linewidth=2.4, markersize=8, label="PR classique (speedup réel)", zorder=4)
    ax2.plot(nodes, ppr_speedup, "-s", color="#10b981", linewidth=2.4, markersize=8, label="PPR Nantes (speedup réel)", zorder=4)

    for n, sp_pr, sp_ppr in zip(nodes, pr_speedup, ppr_speedup):
        if n == 4:
            ax2.annotate(f"{sp_pr:.2f}×", (n, sp_pr), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9.5, fontweight="bold", color="#1d4ed8")
            ax2.annotate(f"{sp_ppr:.2f}×", (n, sp_ppr), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5, fontweight="bold", color="#047857")
        elif n == 6:
            ax2.annotate(f"{sp_pr:.2f}×", (n, sp_pr), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9.5, fontweight="bold", color="#1d4ed8")
            ax2.annotate(f"{sp_ppr:.2f}×", (n, sp_ppr), textcoords="offset points", xytext=(-4, -17), ha="center", fontsize=9.5, fontweight="bold", color="#047857")

    ax2.set_xticks(nodes)
    ax2.set_xticklabels([f"{n} workers" for n in nodes])
    ax2.set_ylabel("Speedup (référence = 2 workers)")
    ax2.set_title("Accélération (Speedup) — 1 seul Exchange / itération")
    ax2.set_ylim(0.8, 3.35)
    ax2.legend(frameon=True, facecolor="white", loc="upper left", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "scalability_benchmarks.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_top_pr_and_ratio() -> Path:
    """Figure 2 : Top 15 PR classique (2018) vs Top 15 Ratio PPR/PR Nantes (2018)."""
    pr_df = pd.read_csv(RESULTS_DIR / "top20_pr.csv").head(15).iloc[::-1]
    ratio_df = pd.read_csv(RESULTS_DIR / "top20_ratio_ppr_pr.csv").head(15).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.5), dpi=180)
    fig.suptitle(
        "Wikipedia 2018 : Centre global (PageRank) vs Spécificité nantaise (Ratio PPR / PR)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # --- Gauche : Top 15 PR ---
    colors_pr = ["#1d4ed8" if t == "United States" else "#60a5fa" for t in pr_df["page_title"]]
    bars1 = ax1.barh(pr_df["page_title"], pr_df["pr"] * 1000.0, color=colors_pr, zorder=3)
    ax1.set_xlabel("Score PageRank (× 10⁻³)")
    ax1.set_title("Top 15 PageRank classique (PR)")
    ax1.set_xlim(0, pr_df["pr"].max() * 1000.0 * 1.22)
    for bar, val in zip(bars1, pr_df["pr"] * 1000.0):
        ax1.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5, color="#1e293b")

    # --- Droite : Top 15 Ratio PPR/PR ---
    colors_ratio = ["#059669" if t == "Nantes" else "#34d399" for t in ratio_df["page_title"]]
    bars2 = ax2.barh(ratio_df["page_title"], ratio_df["ratio_ppr_pr"], color=colors_ratio, zorder=3)
    ax2.set_xlabel("Ratio PPR(p) / PR(p)  (seuil PPR ≥ 10/N)")
    ax2.set_title("Top 15 Ratio PPR / PR depuis Nantes (67453)")
    ax2.set_xlim(0, ratio_df["ratio_ppr_pr"].max() * 1.24)
    ax2.set_xticks([0, 4000, 8000, 12000, 16000])
    ax2.set_xticklabels(["0", "4 000", "8 000", "12 000", "16 000"])
    for bar, val in zip(bars2, ratio_df["ratio_ppr_pr"]):
        ax2.text(val + 180, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}×", va="center", fontsize=8.5, color="#064e3b")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "top20_pr_and_ratio.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_ppr_threshold() -> Path:
    """Figure 3 : Justification visuelle du seuil minimal PPR (10/N)."""
    df = pd.read_csv(RESULTS_DIR / "ppr_threshold_diagnostics.csv")
    labels = df["threshold_label"].tolist()
    mass_pct = df["ppr_mass_covered"].to_numpy() * 100.0
    graph_pct = df["pct_of_graph"].to_numpy()
    pages_kept = df["pages_kept"].to_numpy()

    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(9.5, 5.0), dpi=180)

    # Zone mise en évidence autour de 10/N (index 2)
    chosen_idx = 2
    ax1.axvspan(chosen_idx - 0.35, chosen_idx + 0.35, color="#dcfce7", alpha=0.75, zorder=1, label="Seuil retenu : 10/N (7.31e-7)")

    l1 = ax1.plot(x, mass_pct, "-o", color="#2563eb", linewidth=2.5, markersize=8, label="Masse PPR couverte (%)", zorder=4)
    ax1.set_ylabel("Masse PPR cumulée couverte (%)", color="#1d4ed8", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")
    ax1.set_ylim(0, 108)

    for i, (m, p) in enumerate(zip(mass_pct, pages_kept)):
        ax1.annotate(f"{m:.1f}%\n({p:,} p.)", (i, m), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5, fontweight="bold" if i == chosen_idx else "normal", color="#1e3a8a")

    ax2 = ax1.twinx()
    ax2.grid(False)
    l2 = ax2.plot(x, graph_pct, "--s", color="#ea580c", linewidth=2.2, markersize=7, label="% du graphe retenu (échelle log)", zorder=4)
    ax2.set_yscale("log")
    ax2.set_ylabel("Part du graphe retenue (% — échelle log)", color="#c2410c", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#c2410c")
    ax2.set_ylim(0.002, 20)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title("Justification du seuil PPR minimal : couverture de masse vs filtrage du bruit")

    # Légende combinée
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="lower left", frameon=True, facecolor="white", fontsize=9)

    fig.tight_layout()
    out = FIGURES_DIR / "ppr_threshold_selection.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_evolution_2008_vs_2018() -> Path:
    """Figure 4 : Bonus 2008 vs 2018 — croissance du graphe et disparition des années dans le Top 10 PR."""
    pr_2008 = pd.read_csv(RESULTS_DIR / "top20_pr_2008.csv").head(10).iloc[::-1]
    pr_2018 = pd.read_csv(RESULTS_DIR / "top20_pr.csv").head(10).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.4), dpi=180)
    fig.suptitle(
        "Bonus : Évolution du centre de Wikipedia en 10 ans (2008 vs 2018)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # --- Gauche : Top 10 PR 2008 (les années en rouge/orange) ---
    c2008 = ["#ef4444" if str(t).isdigit() else "#3b82f6" for t in pr_2008["page_title"]]
    b1 = ax1.barh(pr_2008["page_title"], pr_2008["pr"] * 1000.0, color=c2008, zorder=3)
    ax1.set_title("Top 10 PR — 2008\n(3,68M pages · 50,2M liens)")
    ax1.set_xlabel("Score PageRank (× 10⁻³)")
    ax1.set_xlim(0, pr_2008["pr"].max() * 1000.0 * 1.25)
    for bar, val in zip(b1, pr_2008["pr"] * 1000.0):
        ax1.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor="#ef4444", label="Pages d'années (date-linking 2008)"),
            Patch(facecolor="#3b82f6", label="Entités géopolitiques / historiques"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        frameon=True,
        facecolor="white",
        fontsize=9,
    )

    # --- Droite : Top 10 PR 2018 ---
    c2018 = ["#10b981" if t in {"The New York Times", "Association football", "List of sovereign states", "India"} else "#2563eb" for t in pr_2018["page_title"]]
    b2 = ax2.barh(pr_2018["page_title"], pr_2018["pr"] * 1000.0, color=c2018, zorder=3)
    ax2.set_title("Top 10 PR — 2018\n(13,68M pages · 163,4M liens)")
    ax2.set_xlabel("Score PageRank (× 10⁻³)")
    ax2.set_xlim(0, pr_2018["pr"].max() * 1000.0 * 1.25)
    for bar, val in zip(b2, pr_2018["pr"] * 1000.0):
        ax2.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax2.legend(
        handles=[
            Patch(facecolor="#10b981", label="Nouveaux entrants Top 10 en 2018"),
            Patch(facecolor="#2563eb", label="Déjà présents dans le Top 10 en 2008"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        frameon=True,
        facecolor="white",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    out = FIGURES_DIR / "evolution_2008_vs_2018.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        plot_scalability(),
        plot_top_pr_and_ratio(),
        plot_ppr_threshold(),
        plot_evolution_2008_vs_2018(),
    ]
    for path in generated:
        print(f"[OK] Figure générée : {path}")


if __name__ == "__main__":
    main()
