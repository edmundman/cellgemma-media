"""Generate Dark-Lab Visuals & Interactive Dashboard for CellGemma-Media Week 1 Screen."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

RESULTS_DIR = Path("/mnt/samsung/cellgemma-media/results")
LEADERBOARD_CSV = RESULTS_DIR / "week1_media_leaderboard.csv"


def make_media_figure(df: pd.DataFrame, out_path: Path):
    plt.rcParams.update({
        "figure.facecolor": "#070B11",
        "axes.facecolor": "#0E141F",
        "axes.edgecolor": "#233042",
        "axes.labelcolor": "#D8E2EE",
        "text.color": "#EAF1F8",
        "xtick.color": "#9FB0C4",
        "ytick.color": "#DCE6F2",
        "grid.color": "#1A2433",
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(16.5, 9.2), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], wspace=0.22, hspace=0.30)

    # Panel 1 (Top-Left): Bulk Food-Grade Cost vs. Composite Media Score Pareto Frontier
    ax1 = fig.add_subplot(gs[0, 0])
    singles = df[df["group"].isin(["commodity_food_grade", "food_grade_scalable", "scalable_small_molecule", "off_patent_commodity"])].copy()
    combos = df[df["group"] == "pairwise_combo"].copy()

    g_colors = {
        "commodity_food_grade": "#00E5A0",
        "food_grade_scalable": "#4CC9F0",
        "off_patent_commodity": "#B583FF",
        "scalable_small_molecule": "#F7B801",
    }
    for grp, col in g_colors.items():
        sub = singles[singles["group"] == grp]
        if not sub.empty:
            ax1.scatter(sub["bulk_usd_g"], sub["media_score"], s=95, color=col, edgecolors="#FFFFFF", linewidths=0.7, label=grp.replace("_", " ").title(), zorder=4)
    if not combos.empty:
        ax1.scatter(combos["bulk_usd_g"], combos["media_score"], s=75, color="#FF9F1C", marker="D", edgecolors="#FFFFFF", linewidths=0.6, label="Pairwise Combo", zorder=4)

    # Annotate top hits & cheapest hits
    to_label = pd.concat([singles.nlargest(6, "media_score"), combos.nlargest(3, "media_score")]).drop_duplicates("run_id")
    for _, r in to_label.iterrows():
        ax1.annotate(r["run_id"], (r["bulk_usd_g"], r["media_score"]), xytext=(5, 4), textcoords="offset points", fontsize=7.6, color="#EAF1F8", fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlabel("Estimated Bulk Food-Grade Scale Cost ($/g, log scale)  [← Cheaper]", fontsize=9.2)
    ax1.set_ylabel("Composite Media Score (Mimicry + AutoGF - Stress)", fontsize=9.2)
    ax1.set_title("Cost-vs-Performance Pareto Frontier (Human MuSC Myoblasts)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax1.grid(True, alpha=0.4, linestyle=":")
    ax1.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.5, loc="lower right")

    # Panel 2 (Top-Right): Top 14 Perturbations Ranked by Autocrine/Paracrine GF + Media Score
    ax2 = fig.add_subplot(gs[0, 1])
    top14 = df[~df["group"].str.startswith("ln_dose_ladder_")].head(14).copy()
    y_pos = np.arange(len(top14))
    bar_cols = [
        "#FF5C77" if g == "damp_stress_control" else ("#FFFFFF" if g == "gold_growth_factor" else ("#F7B801" if g == "pairwise_combo" else "#00E5A0"))
        for g in top14["group"]
    ]
    ax2.barh(y_pos, top14["media_score"], height=0.62, color=bar_cols, alpha=0.78)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top14["run_id"], fontsize=8.3, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Composite Media Score", fontsize=9.2)
    ax2.set_title("Top Ranked Media Candidates, Combos & Gold-Standard Refs", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax2.grid(True, axis="x", alpha=0.4, linestyle=":")

    # Panel 3 (Bottom-Left): Natural-Log Dose-Response Ladders (Top 3 Candidates)
    ax3 = fig.add_subplot(gs[1, 0])
    ladder_groups = sorted([g for g in df["group"].unique() if g.startswith("ln_dose_ladder_")])
    l_cols = ["#00E5A0", "#4CC9F0", "#B583FF"]
    for grp, col in zip(ladder_groups, l_cols):
        drug = grp.replace("ln_dose_ladder_", "")
        sub = df[df["run_id"].str.startswith(f"{drug}@")].sort_values("conc_uM").drop_duplicates("conc_uM")
        if len(sub) >= 2:
            ax3.plot(sub["conc_uM"], sub["media_score"], marker="o", linewidth=2.2, markersize=6, color=col, label=drug)
    ax3.set_xscale("log")
    ax3.set_xlabel("Concentration (μM, natural-log ladder: 0.1 → 30 μM)", fontsize=9.2)
    ax3.set_ylabel("Composite Media Score", fontsize=9.2)
    ax3.set_title("Natural-Log Concentration-Response Curves (Top 3 Candidates)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax3.grid(True, alpha=0.4, linestyle=":")
    ax3.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=8.5)

    # Panel 4 (Bottom-Right): Signature Heatmap (AutoGF, Prolif, Myogenesis, Fibrosis, DAMP, Apoptosis)
    ax4 = fig.add_subplot(gs[1, 1])
    sig_cols = ["autocrine_paracrine_gf", "proliferation_mapk", "myogenesis_hypertrophy", "fibrosis_ecm", "damp_inflammation", "apoptosis_er_stress"]
    sig_labels = ["Auto/Para GF", "Prolif/MAPK", "Myogenesis", "Fibrosis", "DAMP Stress", "Apop/ER"]
    heat_df = pd.concat([
        df[df["group"] == "gold_growth_factor"].head(3),
        df[df["group"] == "damp_stress_control"].head(2),
        df[df["group"].isin(["commodity_food_grade", "food_grade_scalable", "scalable_small_molecule", "off_patent_commodity", "pairwise_combo"])].head(7),
    ]).drop_duplicates("run_id")
    mat = heat_df[sig_cols].to_numpy(dtype=np.float64)
    vmax = max(0.05, float(np.abs(mat).max()))
    im = ax4.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax4.set_xticks(np.arange(len(sig_labels)))
    ax4.set_xticklabels(sig_labels, fontsize=8.4, fontweight="bold", rotation=22, ha="right")
    ax4.set_yticks(np.arange(len(heat_df)))
    ax4.set_yticklabels(heat_df["run_id"], fontsize=8.0, fontweight="bold")
    ax4.set_title("Pathway & Autocrine/Paracrine Secretome Heatmap", fontsize=11, fontweight="bold", loc="left", pad=8)
    cbar = fig.colorbar(im, ax=ax4, fraction=0.04, pad=0.03)
    cbar.ax.tick_params(labelsize=7.8, colors="#9FB0C4")

    fig.suptitle(
        "PROJECT CELLGEMMA-MEDIA  |  WEEK 1 LOW-COST CULTURE MEDIA & AUTOCRINE SECRETOME SCREEN (HUMAN MuSC MYOBLASTS)",
        fontsize=12.6, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.91, bottom=0.08, left=0.06, right=0.97)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def make_dashboard(df: pd.DataFrame, out_html: Path):
    top = df[~df["group"].str.startswith("ln_dose_ladder_")].head(18)
    rows = []
    for _, r in top.iterrows():
        agf = r["autocrine_paracrine_gf"]
        damp = r["damp_inflammation"]
        rows.append(
            f"<tr>"
            f"<td><strong>{r['run_id']}</strong></td>"
            f"<td>{r['group'].replace('_', ' ')}</td>"
            f"<td>${r['bulk_usd_g']:g}/g</td>"
            f"<td>{r['sim_fgf2']:+.3f}</td>"
            f"<td>{r['sim_igf1']:+.3f}</td>"
            f"<td style='color:{'#00E5A0' if agf > 0 else '#FF5C77'};font-weight:700'>{agf:+.4f}</td>"
            f"<td style='color:{'#00E5A0' if damp <= 0 else '#FF5C77'}'>{damp:+.4f}</td>"
            f"<td style='font-weight:700'>{r['media_score']:+.3f}</td>"
            f"</tr>"
        )
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    body{{font-family:inherit;color:var(--foreground);margin:0;padding:0;}}
    .wrap{{border:1px solid var(--border);border-radius:10px;padding:12px 14px;background:var(--card);}}
    .t{{font-size:13.5px;font-weight:700;margin-bottom:8px;}}
    table{{width:100%;border-collapse:collapse;font-size:11.5px;}}
    th{{text-align:left;color:var(--muted-foreground);border-bottom:1px solid var(--border);padding:5px 6px;font-size:10.5px;}}
    td{{padding:5px 6px;border-bottom:1px solid color-mix(in srgb,var(--border) 45%,transparent);}}
    </style></head><body><div class="wrap">
    <div class="t">CellGemma-Media Week 1 Leaderboard (Human MuSC Myoblasts — Top 18)</div>
    <table><thead><tr><th>Condition</th><th>Tier</th><th>Bulk $/g</th><th>FGF2 Sim</th><th>IGF1 Sim</th><th>Auto/Para GF</th><th>DAMP</th><th>Score</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div></body></html>"""
    out_html.write_text(html, encoding="utf-8")
    print(f"Saved {out_html}")


def main():
    df = pd.read_csv(LEADERBOARD_CSV)
    make_media_figure(df, RESULTS_DIR / "fig1_media_pareto_frontier.png")
    make_dashboard(df, RESULTS_DIR / "week1_media_dashboard.html")


if __name__ == "__main__":
    main()
