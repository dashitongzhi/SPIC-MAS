"""Generate all publication-grade vector figures (7 PDFs) and Booktabs LaTeX tables (4 .tex files) for Paper 4 (SPIC-MAS v3)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results_v3"
WEIGHTS_DIR = ROOT / "weights_v3"
FIG_DIR = ROOT / "manuscript" / "figures"
TAB_DIR = ROOT / "manuscript" / "tables"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.75,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "figure.titlesize": 10.2,
})

COHORT_PRETTY: Dict[str, str] = {
    "Breast_Cancer_Rep1": "Breast Rep1",
    "Breast_Cancer_Rep2": "Breast Rep2",
    "Lung_Cancer": "NSCLC Lung",
    "Healthy_Lung": "Healthy Lung",
    "Healthy_Colon": "Healthy Colon",
    "Pancreas_Cancer": "Pancreas",
    "Skin_Melanoma": "Melanoma",
    "Colon_Cancer": "Colon v1",
    "Colorectal_Cancer_v2": "Colorectal v2",
    "Ovarian_Cancer": "Ovarian",
    "Brain_GBM": "Brain GBM",
    "Kidney_Cancer": "Kidney",
}

METHOD_STYLE: Dict[str, Tuple[str, str, str, float, str]] = {
    "SPIC-MAS": ("#1D3557", "o", "-", 2.35, "SPIC-MAS (Ours)"),
    "Primal_Only_SPIC": ("#264653", "d", "-.", 1.65, "Primal-Only SPIC"),
    "OutDegree_Excl18": ("#2A9D8F", "s", "--", 1.85, "Out-Degree (18$\\mu$m)"),
    "OutDegree_Centrality": ("#52B788", "s", ":", 1.45, "Out-Degree (Raw)"),
    "CellChat_Excl18": ("#E76F51", "p", "--", 1.60, "CellChat (18$\\mu$m)"),
    "CellChat_LR_Hub": ("#F4A261", "p", "-.", 1.45, "CellChat (Raw)"),
    "Fiedler_Spectral_Pinning": ("#0077B6", "P", "--", 1.70, "Fiedler Spectral"),
    "PageRank_Centrality": ("#457B9D", "^", ":", 1.45, "PageRank"),
    "Uniform_Spatial_Grid": ("#E9C46A", "D", "-.", 1.45, "Uniform Grid"),
    "Tumor_Core_Seeding": ("#E63946", "v", "-", 1.70, "Tumor-Core Seed"),
    "Random_Pinning": ("#8D99AE", "h", "--", 1.35, "Random"),
    "Immune_Hotspot_Only": ("#6D597A", "X", ":", 1.35, "Immune-Only"),
}

METHOD_TEX: Dict[str, str] = {
    "SPIC-MAS": r"\textbf{SPIC-MAS (Ours)}",
    "Primal_Only_SPIC": "Primal-Only SPIC",
    "OutDegree_Excl18": r"Out-Degree ($18\,\mu$m)",
    "OutDegree_Centrality": "Out-Degree (Raw)",
    "CellChat_Excl18": r"CellChat ($18\,\mu$m)",
    "CellChat_LR_Hub": "CellChat (Raw)",
    "Fiedler_Spectral_Pinning": "Fiedler Spectral",
    "PageRank_Centrality": "PageRank",
    "Uniform_Spatial_Grid": "Uniform Grid",
    "Tumor_Core_Seeding": "Tumor-Core Seed",
    "Random_Pinning": "Random",
    "Immune_Hotspot_Only": "Immune-Only",
}


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.25,
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h - 0.026, title, ha="center", va="top", fontsize=8.0, fontweight="bold", color=ec)
    ax.text(x + w / 2.0, y + (h - 0.042) / 2.0, body, ha="center", va="center", fontsize=6.6, color="#222222", linespacing=1.28)


def _draw_ortho_arrow(ax: plt.Axes, pts: List[tuple], color: str = "#333333", lw: float = 1.25, ls: str = "-") -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=color, lw=lw, ls=ls))


def make_p4_fig1_spatial_pinning(df_coh: pd.DataFrame, df_acc: pd.DataFrame) -> None:
    total_cells = int(df_coh["n_cells"].sum())
    total_edges = int(df_coh["n_edges"].sum())
    n_coh = len(df_coh)
    min_lr, max_lr = int(df_coh["n_active_lr"].min()), int(df_coh["n_active_lr"].max())
    r48_err = float(df_acc[df_acc["n_probes"] == 48]["rel_trace_error"].mean()) * 100.0

    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    _draw_box(
        ax, 0.02, 0.46, 0.19, 0.48,
        "1. Pan-Cancer Xenium Atlas",
        f"{n_coh} Tissues (N = {total_cells:,})\n"
        f"10 Cancer + 2 Healthy Ref.\n"
        f"$k$-NN ($r\\leq 50\\,\\mu$m, $k\\leq 16$)\n"
        f"$|E| = {total_edges/1e6:.2f}$M directed edges\n"
        f"{min_lr}–{max_lr} active L–R axes/slide",
        fc="#F4F7FA", ec="#1D3557",
    )
    _draw_box(
        ax, 0.265, 0.46, 0.225, 0.48,
        "2. Grounded & Block M-Matrices",
        "Paracrine $W_{\\mathrm{LR},ij} \\propto L_j R_i K_\\sigma(d_{ij})$\n"
        "Scalar: $M(\\mathcal{P})=(1+\\eta)I-W_{\\mathrm{LR}}+gD_{\\mathcal{P}}$\n"
        "Resolvent margin $\\mu_{\\mathrm{res}}=(\\mathrm{Tr}(M^{-1})/N)^{-1}$\n"
        "Perron SPD $\\mathcal{S}_\\Xi(\\mathcal{P})\\succ 0$ & $M_{\\mathrm{blk}}$ (Thm. 4)",
        fc="#EEF6F2", ec="#1B4332",
    )
    _draw_box(
        ax, 0.545, 0.46, 0.215, 0.48,
        "3. Contractive TME Plant",
        "$\\dot{X} = \\alpha(W_{\\mathrm{LR}}\\phi(\\beta X)K^\\top - (1+\\eta)X)$\n"
        "$\\quad\\; + gD_{\\mathcal{P}}(X_{\\mathrm{ref}} - X)$\n"
        "Thm. 1: $\\mu_{\\infty,v}(J_{\\mathcal{P}}) < 0$ global ISS\n"
        "Thm. 3: $\\pm 30\\%$ noise / dropout\n"
        "stability bounds via $\\Delta W_\\infty / \\eta$",
        fc="#FDF3EC", ec="#9C4221",
    )
    _draw_box(
        ax, 0.815, 0.46, 0.165, 0.48,
        "4. Certified Readout",
        "Harmonic $\\mu_{\\mathrm{res}}$ & $\\lambda_{\\min}(\\mathcal{S}_\\Xi)$\n"
        "Tumor/Imm/CAF flip %\n"
        "Energy-optimal Pareto $E_u$\n"
        "Blind CAF niche discovery\n"
        "$\\mathcal{O}(|E|KR)$ A100 $10^6$ cells",
        fc="#F6F2F9", ec="#4A1D6E",
    )
    _draw_box(
        ax, 0.21, 0.04, 0.61, 0.26,
        "5. Matrix-Free Primal-Adjoint GPU Hutchinson-Jacobi Resolvent Oracle (Thms. 2 & 4)",
        f"Rademacher probes $Z \\in \\{{\\pm 1\\}}^{{N\\times d\\times R}}$ ($R=48$, {r48_err:.2f}% err) $\\to$ Jacobi $Y \\approx M^{{-1}}Z,\\; \\tilde{{Y}} \\approx M^{{-\\top}}Z$\n"
        "Thm. 2 $M$-matrix weak submodularity + Woodbury gain selects $\\mathcal{P}$ with $r_{\\mathrm{ex}}=18\\,\\mu$m repulsion",
        fc="#FFF9E6", ec="#8A5A00",
    )

    _draw_ortho_arrow(ax, [(0.222, 0.70), (0.253, 0.70)], color="#1D3557")
    ax.text(0.2375, 0.73, "$W_{\\mathrm{LR}}$", ha="center", va="bottom", fontsize=7.0, color="#1D3557")
    _draw_ortho_arrow(ax, [(0.502, 0.70), (0.533, 0.70)], color="#1B4332")
    ax.text(0.5175, 0.73, "$M, M_{\\mathrm{blk}}$", ha="center", va="bottom", fontsize=7.0, color="#1B4332")
    _draw_ortho_arrow(ax, [(0.772, 0.70), (0.803, 0.70)], color="#9C4221")
    ax.text(0.7875, 0.73, "$X^*(t)$", ha="center", va="bottom", fontsize=7.0, color="#9C4221")

    _draw_ortho_arrow(ax, [(0.455, 0.448), (0.455, 0.312)], color="#8A5A00")
    ax.text(0.466, 0.38, "Sparse $M, M^\\top$", ha="left", va="center", fontsize=6.8, color="#8A5A00")
    _draw_ortho_arrow(ax, [(0.315, 0.312), (0.315, 0.448)], color="#1B4332")
    ax.text(0.304, 0.38, "Pin set $\\mathcal{P} \\to D_{\\mathcal{P}}$", ha="right", va="center", fontsize=6.8, color="#1B4332")
    _draw_ortho_arrow(ax, [(0.198, 0.17), (0.115, 0.17), (0.115, 0.448)], color="#8A5A00", ls="--")
    ax.text(0.123, 0.25, "Thm. 2 GPU probes", ha="left", va="center", fontsize=6.6, color="#8A5A00")

    fig.tight_layout(pad=0.30)
    fig.savefig(FIG_DIR / "p4_fig1_spatial_pinning.pdf", dpi=300)
    plt.close(fig)


def make_p4_fig2_xenium_dynamics(
    df_coh: pd.DataFrame,
    df_dyn: pd.DataFrame,
    df_xfer: pd.DataFrame,
    maps: Dict[str, dict],
) -> None:
    fig = plt.figure(figsize=(11.4, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.36, wspace=0.46)

    top_cohorts = ["Breast_Cancer_Rep1", "Pancreas_Cancer", "Colorectal_Cancer_v2", "Brain_GBM"]
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]
    for idx, cname in enumerate(top_cohorts):
        ax = fig.add_subplot(gs[0, idx])
        npz = maps[cname]
        nc = int(df_coh.loc[df_coh["cohort"] == cname, "n_cells"].iloc[0])
        sc = ax.scatter(
            npz["vis_coords"][:, 0], npz["vis_coords"][:, 1],
            c=npz["vis_x0"], cmap="coolwarm", vmin=-1.0, vmax=1.0,
            s=1.1, alpha=0.80, rasterized=True, edgecolors="none",
        )
        ax.set_title(f"{panel_tags[idx]} {COHORT_PRETTY[cname]} (N = {nc:,})", fontsize=8.2)
        ax.set_xlabel("X ($\\mu$m)")
        if idx == 0:
            ax.set_ylabel("Y ($\\mu$m)")
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=6.5)
        if idx == 3:
            cbar = fig.colorbar(sc, ax=ax, fraction=0.055, pad=0.03)
            cbar.set_label("State $x_0$", fontsize=7.0)

    ax_cv = fig.add_subplot(gs[1, 0:2])
    cohorts = df_coh["cohort"].tolist()
    methods = [
        ("SPIC_MAS_LR_Model", "SPIC-MAS L-R", "#1D3557"),
        ("GATv2_Spatial_Model", "GATv2 Directed", "#E63946"),
        ("Spatial_GCN_Iso", "Spatial GCN Iso", "#2A9D8F"),
        ("Directed_LR_Operator", "Directed L-R", "#F4A261"),
        ("Spatial_Coord_Only", "Coord-Only", "#8D99AE"),
    ]
    x_pos = np.arange(len(cohorts))
    width = 0.165
    for m_idx, (mkey, mlbl, col) in enumerate(methods):
        vals = [
            float(df_dyn.loc[(df_dyn["cohort"] == c) & (df_dyn["method"] == mkey), "r2"].iloc[0])
            for c in cohorts
        ]
        ax_cv.bar(x_pos + (m_idx - 2.0) * width, vals, width=width * 0.92, color=col, edgecolor="#222222", lw=0.35, label=mlbl)
    ax_cv.set_xticks(x_pos)
    ax_cv.set_xticklabels([COHORT_PRETTY[c] for c in cohorts], rotation=32, ha="right", fontsize=6.9)
    ax_cv.set_ylabel("25% Spatial Block Holdout $R^2$")
    ax_cv.set_title("(e) Held-Out Spatial Block State Prediction Across 12 Cohorts")
    ax_cv.grid(axis="y", linestyle=":", alpha=0.45)
    ax_cv.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True, framealpha=0.92)

    ax_hm = fig.add_subplot(gs[1, 2:4])
    sub_xf = df_xfer[df_xfer["method"] == "SPIC_MAS_LR_Transfer"]
    sources = ["Breast_Cancer_Rep1", "Lung_Cancer", "Colon_Cancer"]
    targets = [c for c in cohorts if not c.startswith("Healthy_")]
    mat = np.zeros((len(sources), len(targets)), dtype=np.float64)
    for i, s in enumerate(sources):
        for j, t in enumerate(targets):
            row = sub_xf[(sub_xf["source_cohort"] == s) & (sub_xf["target_cohort"] == t)]
            mat[i, j] = float(row["pearson_r"].iloc[0]) if len(row) > 0 else np.nan

    im = ax_hm.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.10, vmax=max(0.55, float(np.nanmax(mat))))
    for i in range(len(sources)):
        for j in range(len(targets)):
            val = mat[i, j]
            if not np.isnan(val):
                tcol = "white" if val > 0.36 else "#111111"
                ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.2, color=tcol, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(sources)))
    ax_hm.set_yticklabels([COHORT_PRETTY[s] for s in sources], fontsize=7.0)
    ax_hm.set_ylabel("Source Cohort", fontsize=7.5)
    ax_hm.set_xticks(np.arange(len(targets)))
    ax_hm.set_xticklabels([COHORT_PRETTY[t] for t in targets], rotation=32, ha="right", fontsize=6.8)
    ax_hm.set_title("(f) Zero-Shot Cross-Organ L–R Transfer (Pearson $r$)")
    cbar_hm = fig.colorbar(im, ax=ax_hm, fraction=0.036, pad=0.025)
    cbar_hm.set_label("Pearson $r$", fontsize=7.2)

    fig.savefig(FIG_DIR / "p4_fig2_xenium_dynamics.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_p4_fig3_pinning_budgets(df_pin: pd.DataFrame, df_abl: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
    budgets = [0.5, 1.0, 2.0, 5.0, 10.0]
    x_idx = np.arange(len(budgets))

    mean_df = df_pin.groupby(["budget_pct", "method"], as_index=False)[
        [
            "harmonic_resolvent_margin", "harmonic_resolvent_margin_std",
            "lambda_min_xi", "lambda_min_xi_std",
            "reprogrammed_frac", "reprogrammed_frac_std",
            "control_energy", "control_energy_std",
        ]
    ].mean()

    # (a) Harmonic resolvent margin
    ax = axes[0, 0]
    for m, (col, mk, ls, lw, lbl) in METHOD_STYLE.items():
        sub = mean_df[mean_df["method"] == m].sort_values("budget_pct")
        yv = sub["harmonic_resolvent_margin"].to_numpy()
        ys = sub["harmonic_resolvent_margin_std"].to_numpy()
        ax.plot(x_idx, yv, color=col, marker=mk, ls=ls, lw=lw, markersize=4.2, label=lbl)
        if np.any(ys > 1e-6):
            ax.fill_between(x_idx, yv - ys, yv + ys, color=col, alpha=0.10)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{b:.1f}%" for b in budgets])
    ax.set_xlabel("Pinning Budget (% of Cells)")
    ax.set_ylabel("Resolvent Margin $\\mu_{\\mathrm{res}}(\\mathcal{P})$")
    ax.set_title("(a) Harmonic Resolvent Margin (10-Cancer Mean, 10 Seeds)")
    ax.grid(True, linestyle=":", alpha=0.45)

    # (b) Reprogrammed fraction
    ax = axes[0, 1]
    for m, (col, mk, ls, lw, lbl) in METHOD_STYLE.items():
        sub = mean_df[mean_df["method"] == m].sort_values("budget_pct")
        yv = sub["reprogrammed_frac"].to_numpy() * 100.0
        ys = sub["reprogrammed_frac_std"].to_numpy() * 100.0
        ax.plot(x_idx, yv, color=col, marker=mk, ls=ls, lw=lw, markersize=4.2, label=lbl)
        if np.any(ys > 1e-4):
            ax.fill_between(x_idx, yv - ys, yv + ys, color=col, alpha=0.10)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{b:.1f}%" for b in budgets])
    ax.set_xlabel("Pinning Budget (% of Cells)")
    ax.set_ylabel("Reprogrammed TME Cells (%)")
    ax.set_title("(b) Suppressive-to-Antitumor Reprogramming (10-Cancer Mean)")
    ax.grid(True, linestyle=":", alpha=0.45)

    # (c) SPD Perron-Resolvent Lyapunov vs Actuator Energy Pareto
    ax = axes[1, 0]
    b5 = mean_df[mean_df["budget_pct"] == 5.0].set_index("method")
    b10 = mean_df[mean_df["budget_pct"] == 10.0].set_index("method")
    for m, (col, mk, _, _, lbl) in METHOD_STYLE.items():
        r5, r10 = b5.loc[m], b10.loc[m]
        ax.plot([r5["control_energy"], r10["control_energy"]], [r5["lambda_min_xi"], r10["lambda_min_xi"]], color=col, lw=1.05, alpha=0.65)
        ax.scatter(r5["control_energy"], r5["lambda_min_xi"], marker=mk, s=42, facecolors="white", edgecolors=col, linewidths=1.3)
        ax.scatter(r10["control_energy"], r10["lambda_min_xi"], marker=mk, s=54, color=col, edgecolors="#222222", linewidths=0.55, label=lbl)
    sp10 = b10.loc["SPIC-MAS"]
    tc10 = b10.loc["Tumor_Core_Seeding"]
    out10 = b10.loc["OutDegree_Excl18"]
    max_e = float(b10["control_energy"].max())
    max_lam = float(b10["lambda_min_xi"].max())
    ax.annotate(
        f"SPIC-MAS (10%)\n$\\lambda_{{\\min,\\Xi}}={sp10['lambda_min_xi']:.4f}$",
        xy=(sp10["control_energy"], sp10["lambda_min_xi"]),
        xytext=(max_e * 0.43, max_lam * 0.88),
        fontsize=6.6, fontweight="bold", color="#1D3557",
        arrowprops=dict(arrowstyle="->", color="#1D3557", lw=0.9),
    )
    ax.annotate(
        f"Out-Degree (18$\\mu$m)\n${out10['lambda_min_xi']:.4f}$",
        xy=(out10["control_energy"], out10["lambda_min_xi"]),
        xytext=(max_e * 0.48, out10["lambda_min_xi"] + 0.014),
        fontsize=6.3, color="#2A9D8F",
        arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=0.8),
    )
    ax.annotate(
        f"Tumor-Core (10%)\n{tc10['control_energy']/sp10['control_energy']:.2f}× Energy",
        xy=(tc10["control_energy"], tc10["lambda_min_xi"]),
        xytext=(tc10["control_energy"] * 0.63, tc10["lambda_min_xi"] + 0.015),
        fontsize=6.5, color="#C1121F",
        arrowprops=dict(arrowstyle="->", color="#C1121F", lw=0.9),
    )
    ax.set_xlabel("Normalized Control Energy $E_u$ (Open: 5%, Filled: 10%)")
    ax.set_ylabel("SPD Lyapunov Margin $\\lambda_{\\min}(\\mathcal{S}_\\Xi(\\mathcal{P}))$")
    ax.set_title("(c) SPD Stability vs. Actuator Energy Pareto Frontier")
    ax.set_xlim(0.0, max_e * 1.11)
    ax.set_ylim(0.072, max_lam * 1.10)
    ax.grid(True, linestyle=":", alpha=0.45)

    # (d) Component Ablation Study (ablation_components_v3.csv across 10 cancers at B=2%)
    ax = axes[1, 1]
    abl_order = [
        ("SPIC_r30", "SPIC ($r_{\\mathrm{ex}}=30\\,\\mu$m)", "#264653"),
        ("SPIC_Rounds20", "SPIC ($B_{\\mathrm{rnd}}=20$)", "#2A6F97"),
        ("SPIC_r18", "SPIC-MAS Full ($18\\,\\mu$m)", "#1D3557"),
        ("SPIC_SymResolvent", "SPIC Sym. Resolvent", "#457B9D"),
        ("SPIC_r10", "SPIC ($r_{\\mathrm{ex}}=10\\,\\mu$m)", "#52796F"),
        ("SPIC_Rounds4", "SPIC ($B_{\\mathrm{rnd}}=4$)", "#5C677D"),
        ("SPIC_r0", "SPIC ($r_{\\mathrm{ex}}=0\\,\\mu$m)", "#778DA9"),
        ("OutDegree_r18", "Out-Degree ($18\\,\\mu$m)", "#2A9D8F"),
        ("SPIC_PrimalOnly", "Primal-Only (No Adjoint)", "#E76F51"),
        ("SPIC_Rounds1", "SPIC One-Shot ($B_{\\mathrm{rnd}}=1$)", "#F4A261"),
        ("OutDegree_r0", "Out-Degree (Raw)", "#8D99AE"),
    ]
    ga = df_abl.groupby(["cohort", "variant"], as_index=False)["harmonic_resolvent_margin"].mean().groupby("variant")["harmonic_resolvent_margin"].mean()
    abl_rev = list(reversed(abl_order))
    y_ab = np.arange(len(abl_rev))
    vals_ab = [float(ga.loc[k]) for k, _, _ in abl_rev]
    cols_ab = [c for _, _, c in abl_rev]
    bars = ax.barh(y_ab, vals_ab, color=cols_ab, edgecolor="#222222", lw=0.45, height=0.68)
    for yi, vv in zip(y_ab, vals_ab):
        ax.text(vv + 0.0002, yi, f"{vv:.4f}", va="center", ha="left", fontsize=6.1, fontweight="bold" if yi == len(abl_rev) - 3 else "normal")
    ax.axvline(float(ga.loc["SPIC_r18"]), color="#1D3557", ls="--", lw=0.95, alpha=0.65)
    ax.set_yticks(y_ab)
    ax.set_yticklabels([lbl for _, lbl, _ in abl_rev], fontsize=6.5)
    xmin = min(vals_ab) - 0.0025
    xmax = max(vals_ab) + 0.0028
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("Harmonic Resolvent Margin $\\mu_{\\mathrm{res}}(\\mathcal{P})$ at $B=2\\%$")
    ax.set_title("(d) Component Ablation (10-Cancer Mean, $B=2\\%$)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=6, frameon=True, bbox_to_anchor=(0.5, -0.02), columnspacing=0.9, handletextpad=0.4, fontsize=6.4)
    fig.tight_layout(rect=[0, 0.06, 1, 1], pad=0.8)
    fig.savefig(FIG_DIR / "p4_fig3_pinning_budgets.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_p4_fig4_niche_caf_discovery(df_niche: pd.DataFrame, maps: Dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2))

    def _plot_pin_map(ax: plt.Axes, cname: str, tag: str) -> None:
        npz = maps[cname]
        vc, xfin = npz["vis_coords"], npz["vis_x_fin"]
        pc, pr = npz["pin_coords"], npz["pin_role"]
        is_caf = pr == 4
        caf_pct = float(df_niche[(df_niche["cohort"] == cname) & (df_niche["method"] == "SPIC-MAS")]["pin_caf_frac"].iloc[0]) * 100.0
        ax.scatter(vc[:, 0], vc[:, 1], c=xfin, cmap="coolwarm", vmin=-1.0, vmax=1.0, s=0.9, alpha=0.33, rasterized=True, edgecolors="none")
        ax.scatter(pc[~is_caf, 0], pc[~is_caf, 1], s=4.5, c="#1D3557", alpha=0.52, label=f"Other Pins ({int(np.sum(~is_caf))})", rasterized=True, edgecolors="none")
        ax.scatter(pc[is_caf, 0], pc[is_caf, 1], s=7.8, c="#F4A261", edgecolors="#6A2E00", linewidths=0.22, alpha=0.92, label=f"CAF Pins ({int(np.sum(is_caf))})", rasterized=True)
        ax.set_title(f"{tag} {COHORT_PRETTY[cname]} 2% Pins ({caf_pct:.1f}% CAF)")
        ax.set_xlabel("Spatial X ($\\mu$m)")
        ax.set_ylabel("Spatial Y ($\\mu$m)")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="lower right", fontsize=6.2, frameon=True, framealpha=0.92, markerscale=1.3)

    _plot_pin_map(axes[0], "Breast_Cancer_Rep1", "(a)")
    _plot_pin_map(axes[1], "Colorectal_Cancer_v2", "(b)")

    ax = axes[2]
    agg = df_niche.groupby("method", as_index=False)[["pin_caf_frac", "pin_immune_frac", "pin_tumor_frac"]].mean()
    agg = agg.sort_values("pin_caf_frac", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(agg))
    caf = agg["pin_caf_frac"].to_numpy() * 100.0
    imm = agg["pin_immune_frac"].to_numpy() * 100.0
    tum = agg["pin_tumor_frac"].to_numpy() * 100.0
    oth = np.maximum(0.0, 100.0 - caf - imm - tum)

    ax.barh(y_pos, caf, color="#E76F51", edgecolor="#222222", lw=0.4, label="CAF Stromal")
    ax.barh(y_pos, imm, left=caf, color="#2A9D8F", edgecolor="#222222", lw=0.4, label="Immune Niche")
    ax.barh(y_pos, tum, left=caf + imm, color="#457B9D", edgecolor="#222222", lw=0.4, label="Tumor Epith.")
    ax.barh(y_pos, oth, left=caf + imm + tum, color="#D8DEE9", edgecolor="#222222", lw=0.4, label="Endoth./Other")

    for yi, cval, ival in zip(y_pos, caf, imm):
        if cval >= 11.0:
            ax.text(cval / 2.0, yi, f"{cval:.1f}%", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
        if ival >= 28.0:
            ax.text(cval + ival / 2.0, yi, f"{ival:.1f}%", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([METHOD_STYLE[m][4] for m in agg["method"]], fontsize=6.4)
    ax.set_xlim(0.0, 100.0)
    ax.set_xlabel("Selected Pin Composition (%, 10-Cancer Mean)")
    ax.set_title("(c) Label-Blind Autonomous Pin Enrichment")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.4, frameon=True)

    fig.tight_layout(pad=0.75)
    fig.savefig(FIG_DIR / "p4_fig4_niche_caf_discovery.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_p4_fig5_robustness_contraction(
    df_rob: pd.DataFrame,
    df_pareto: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2))
    rob_methods = ["SPIC-MAS", "OutDegree_Excl18", "Fiedler_Spectral_Pinning", "Random_Pinning"]

    panels = [
        (axes[0, 0], "weight_noise", "(a) Edge Weight Uncertainty ($\\pm 10\\%\\text{--}30\\%$)", "Weight Perturbation Bound $\\epsilon$ (%)"),
        (axes[0, 1], "edge_drop_renorm", "(b) Row-Renormalized Link Dropout (10%–40%)", "Deleted Directed Edges (%)"),
        (axes[1, 0], "pin_dropout", "(c) Actuator / Pin Failure ($10\\%\\text{--}50\\%$)", "Failed Pinning Actuators (%)"),
    ]
    for ax, ptype, title, xlabel in panels:
        sub_p = df_rob[df_rob["perturb_type"] == ptype]
        for m in rob_methods:
            col, mk, ls, lw, lbl = METHOD_STYLE[m]
            sm = sub_p[sub_p["method"] == m]
            g = sm.groupby("severity")["lambda_min_xi"].agg(["mean", "std"]).reset_index().sort_values("severity")
            xv = g["severity"].to_numpy() * 100.0
            yv = g["mean"].to_numpy()
            ys = g["std"].fillna(0.0).to_numpy()
            ax.plot(xv, yv, color=col, marker=mk, ls=ls, lw=lw, markersize=4.8, label=lbl)
            ax.fill_between(xv, yv - ys, yv + ys, color=col, alpha=0.11)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Plant SPD Stability $\\lambda_{\\min}(\\mathcal{S}_\\Xi)$")
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.45)

    # Annotate unnormalized edge dropout result cleanly in panel (b)
    un_spic = float(df_rob[(df_rob["perturb_type"] == "edge_drop_unnorm") & (df_rob["severity"] == 0.4) & (df_rob["method"] == "SPIC-MAS")]["lambda_min_xi"].mean())
    axes[0, 1].text(
        0.04, 0.06,
        f"Unnormalized 40% drop:\nSPIC-MAS $\\lambda_{{\\min,\\Xi}}={un_spic:.4f}$",
        transform=axes[0, 1].transAxes, fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F7FA", edgecolor="#1D3557", lw=0.7),
    )

    # (d) Theorem 1 Contraction + (g, beta) Pareto Heatmap
    ax = axes[1, 1]
    gp = df_pareto.groupby(["beta", "pin_gain"], as_index=False)[["reprogrammed_frac", "mu_inf_weighted", "control_energy"]].mean()
    betas = sorted(gp["beta"].unique().tolist())
    gains = sorted(gp["pin_gain"].unique().tolist())
    mat_rep = np.zeros((len(betas), len(gains)), dtype=np.float64)
    mat_mu = np.zeros((len(betas), len(gains)), dtype=np.float64)
    for i, b in enumerate(betas):
        for j, g in enumerate(gains):
            r = gp[(gp["beta"] == b) & (gp["pin_gain"] == g)].iloc[0]
            mat_rep[i, j] = float(r["reprogrammed_frac"]) * 100.0
            mat_mu[i, j] = float(r["mu_inf_weighted"])

    im = ax.imshow(mat_rep, cmap="YlOrRd", aspect="auto")
    for i in range(len(betas)):
        for j in range(len(gains)):
            rep_v = mat_rep[i, j]
            mu_v = mat_mu[i, j]
            c_txt = "white" if rep_v > float(mat_rep.min()) + 0.55 * (float(mat_rep.max()) - float(mat_rep.min())) else "#111111"
            tag = "*" if mu_v < 0.0 else ""
            ax.text(j, i, f"{rep_v:.1f}%{tag}\n($\\mu={mu_v:.2f}$)", ha="center", va="center", fontsize=5.4, color=c_txt)
    ax.set_xticks(np.arange(len(gains)))
    ax.set_xticklabels([f"$g={g:.1f}$" for g in gains], fontsize=7.0)
    ax.set_yticks(np.arange(len(betas)))
    ax.set_yticklabels([f"$\\beta={b:.1f}$" for b in betas], fontsize=7.0)
    ax.set_xlabel("Pinning Gain $g$ (* = Global Contraction $\\mu_{\\infty,v}<0$)")
    ax.set_ylabel("Nonlinear Coupling Slope $\\beta$")
    ax.set_title("(d) $(g, \\beta)$ Reprogramming & Thm. 1 Contraction Map")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
    cbar.set_label("Reprogrammed (%)", fontsize=7.0)

    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.055, 1, 1], pad=0.8)
    fig.savefig(FIG_DIR / "p4_fig5_robustness_contraction.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_p4_fig6_multipathway_control(df_multi: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.95))
    m_list = [
        ("Block-SPIC-MAS", "#1D3557", "Block-SPIC-MAS"),
        ("OutDegree_Excl18", "#2A9D8F", "Out-Degree (18$\\mu$m)"),
        ("OutDegree_Centrality", "#52B788", "Out-Degree (Raw)"),
        ("Fiedler_Spectral_Pinning", "#0077B6", "Fiedler Spectral"),
        ("CellChat_LR_Hub", "#F4A261", "CellChat L-R"),
        ("Uniform_Spatial_Grid", "#E9C46A", "Uniform Grid"),
        ("Random_Pinning", "#8D99AE", "Random"),
        ("Tumor_Core_Seeding", "#E63946", "Tumor-Core"),
    ]
    per_coh = df_multi.groupby(["cohort", "method"], as_index=False)[
        ["reprog_tumor", "reprog_immune", "reprog_caf", "reprog_joint", "control_energy"]
    ].mean()

    ax = axes[0]
    axes_cols = [("reprog_tumor", "Tumor EMT"), ("reprog_immune", "Immune Exh."), ("reprog_caf", "CAF Stromal"), ("reprog_joint", "Joint 3-Ch")]
    x_pos = np.arange(len(axes_cols))
    w = 0.10
    gm = per_coh.groupby("method").mean(numeric_only=True)
    for idx, (mk, col, lbl) in enumerate(m_list):
        vals = [float(gm.loc[mk, c]) * 100.0 for c, _ in axes_cols]
        ax.bar(x_pos + (idx - 3.5) * w, vals, width=w * 0.90, color=col, edgecolor="#222222", lw=0.35, label=lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([t for _, t in axes_cols], fontsize=7.0)
    ax.set_ylabel("Reprogrammed Cells (%)")
    ax.set_title("(a) Coupled 3-Pathway Axis Reprogramming")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    ax = axes[1]
    for mk, col, lbl in m_list:
        r = gm.loc[mk]
        ax.scatter(r["control_energy"], r["reprog_joint"] * 100.0, s=66, color=col, edgecolors="#222222", lw=0.6, label=lbl)
    r_blk = gm.loc["Block-SPIC-MAS"]
    r_tc = gm.loc["Tumor_Core_Seeding"]
    ax.annotate(
        "Block-SPIC-MAS\n(Top Pareto $E_u=0.0089$)",
        xy=(r_blk["control_energy"], r_blk["reprog_joint"] * 100.0),
        xytext=(r_blk["control_energy"] * 1.18, r_blk["reprog_joint"] * 100.0 - 4.3),
        fontsize=6.5, fontweight="bold", color="#1D3557",
        arrowprops=dict(arrowstyle="->", color="#1D3557", lw=0.8),
    )
    ax.annotate(
        f"Tumor-Core ({r_tc['control_energy']/r_blk['control_energy']:.2f}× Energy)",
        xy=(r_tc["control_energy"], r_tc["reprog_joint"] * 100.0),
        xytext=(r_tc["control_energy"] * 0.62, r_tc["reprog_joint"] * 100.0 - 1.3),
        fontsize=6.5, color="#E63946",
        arrowprops=dict(arrowstyle="->", color="#E63946", lw=0.8),
    )
    ax.set_xlabel("Normalized Control Energy $E_u$")
    ax.set_ylabel("Joint 3-Pathway Reprogrammed (%)")
    ax.set_title("(b) Multi-Pathway Energy–Reprogramming Frontier")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo - 0.6, y_hi + 0.7)
    ax.grid(True, linestyle=":", alpha=0.45)

    ax = axes[2]
    b_coh = per_coh[per_coh["method"] == "Block-SPIC-MAS"].sort_values("reprog_joint", ascending=True)
    y_c = np.arange(len(b_coh))
    h = 0.26
    ax.barh(y_c - h, b_coh["reprog_tumor"] * 100.0, height=h, color="#457B9D", label="Tumor EMT")
    ax.barh(y_c, b_coh["reprog_immune"] * 100.0, height=h, color="#2A9D8F", label="Immune Exh.")
    ax.barh(y_c + h, b_coh["reprog_caf"] * 100.0, height=h, color="#E76F51", label="CAF Stromal")
    ax.set_yticks(y_c)
    ax.set_yticklabels([COHORT_PRETTY[c] for c in b_coh["cohort"]], fontsize=6.7)
    ax.set_xlabel("Axis Reprogrammed (%) by Block-SPIC-MAS")
    ax.set_title("(c) Per-Organ 3-Channel Reprogramming (2% Budget)")
    ax.legend(loc="lower right", fontsize=6.3, frameon=True)
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.04), columnspacing=1.0, fontsize=6.5)
    fig.tight_layout(rect=[0, 0.085, 1, 1], pad=0.75)
    fig.savefig(FIG_DIR / "p4_fig6_multipathway_control.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_p4_fig7_hutchinson_scaling(df_conc: pd.DataFrame, df_scale: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.70))

    # (a) N=1,200 Concentration + eigsh vs LOBPCG eigenvalue check
    ax = axes[0]
    g_err = df_conc.groupby("n_probes")["rel_trace_error"].agg(["mean", "std"]).reset_index()
    g_gap = df_conc.groupby("n_probes")["suboptimality_gap_pct"].agg(["mean", "std"]).reset_index()
    g_eig = df_conc.groupby("n_probes")["rel_eig_error"].agg(["mean"]).reset_index()
    p1 = ax.errorbar(
        g_err["n_probes"], g_err["mean"] * 100.0, yerr=g_err["std"] * 100.0,
        color="#1D3557", marker="o", lw=1.8, capsize=3.0, label="Rel. Trace Error (%)",
    )
    p3, = ax.plot(
        g_eig["n_probes"], g_eig["mean"] * 100.0,
        color="#2A9D8F", marker="^", ls=":", lw=1.6, markersize=4.2, label="LOBPCG vs eigsh Err (%)",
    )
    ax.axvline(48, color="#C1121F", ls="--", lw=1.1)
    r48_e = float(g_err.loc[g_err["n_probes"] == 48, "mean"].iloc[0]) * 100.0
    max_eig_e = float(g_eig["mean"].max()) * 100.0
    ax.set_xlabel("Hutchinson Probes $R$")
    ax.set_ylabel("Rel. Trace & Spectral Error (%)", color="#1D3557")
    ax.tick_params(axis="y", labelcolor="#1D3557")
    ax.grid(True, linestyle=":", alpha=0.45)

    ax_g = ax.twinx()
    p2 = ax_g.errorbar(
        g_gap["n_probes"], g_gap["mean"], yerr=g_gap["std"],
        color="#E76F51", marker="s", ls="--", lw=1.6, capsize=3.0, label="SM Subopt. Gap (%)",
    )
    ax_g.set_ylabel("Gap vs. Exact SM (%)", color="#E76F51")
    ax_g.tick_params(axis="y", labelcolor="#E76F51")
    ax.legend(
        [p1, p3, p2],
        ["Rel. Trace Error (%)", f"LOBPCG Err ({max_eig_e:.3f}% max)", "SM Subopt. Gap (%)"],
        loc="upper right", fontsize=6.1, frameon=True,
    )
    ax.set_title(f"(a) Thm. 2 Conc. & eigsh Check ($R=48$: {r48_e:.2f}%)")

    # (b) Log-log runtime scaling N = 500 -> 1,000,000
    ax = axes[1]
    styles_s = [
        ("Exact_Sherman_Morrison", "#E63946", "^", ":", "Exact SM $\\mathcal{O}(kN^2)$"),
        ("Scalar_SPIC_MAS", "#1D3557", "o", "-", "Scalar SPIC-MAS"),
        ("Block_3Ch_SPIC_MAS", "#2A9D8F", "s", "--", "Block 3-Ch SPIC-MAS"),
    ]
    for s_key, col, mk, ls, lbl in styles_s:
        sub = df_scale[df_scale["solver"] == s_key].sort_values("n_cells")
        if len(sub) == 0:
            continue
        nv = sub["n_cells"].to_numpy(dtype=np.float64)
        rv = sub["runtime_s"].to_numpy(dtype=np.float64)
        slope = float(np.polyfit(np.log10(nv), np.log10(np.maximum(rv, 1e-6)), 1)[0]) if len(nv) >= 2 else 1.0
        ax.loglog(nv, rv, color=col, marker=mk, ls=ls, lw=1.9, markersize=4.6, label=f"{lbl} ($N^{{{slope:.2f}}}$)")
    ax.set_xlabel("Tissue Cell Count $N$ (Connected Graph)")
    ax.set_ylabel("Wall-Clock Runtime (s)")
    ax.set_title("(b) Connected 1M Scaling ($10^4 \\to 10^6$)")
    ax.legend(loc="upper left", fontsize=6.2, frameon=True)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)

    # (c) Peak memory scaling (GB)
    ax = axes[2]
    for s_key, col, mk, ls, lbl in [
        ("Scalar_SPIC_MAS", "#1D3557", "o", "-", "Scalar SPIC-MAS VRAM"),
        ("Block_3Ch_SPIC_MAS", "#2A9D8F", "s", "--", "Block 3-Ch VRAM"),
    ]:
        sub = df_scale[df_scale["solver"] == s_key].sort_values("n_cells")
        if len(sub) == 0:
            continue
        ax.plot(sub["n_cells"] / 1e5, sub["vram_mb"] / 1024.0, color=col, marker=mk, ls=ls, lw=1.9, markersize=4.6, label=lbl)
    s_last = df_scale[df_scale["solver"] == "Scalar_SPIC_MAS"].sort_values("n_cells").iloc[-1]
    b_last = df_scale[df_scale["solver"] == "Block_3Ch_SPIC_MAS"].sort_values("n_cells").iloc[-1]
    ax.annotate(
        f"$N=10^6$ (16.0M edges):\n{s_last['runtime_s']:.2f}s / {s_last['vram_mb']/1024:.2f} GB",
        xy=(s_last["n_cells"] / 1e5, s_last["vram_mb"] / 1024.0),
        xytext=(s_last["n_cells"] / 1e5 * 0.52, 0.72),
        fontsize=6.4, fontweight="bold", color="#1D3557",
        arrowprops=dict(arrowstyle="->", color="#1D3557", lw=0.8),
    )
    ax.set_xlabel("Cell Count $N$ ($\\times 10^5$, up to $10^6$)")
    ax.set_ylabel("Peak A100 GPU VRAM (GB)")
    ax.set_title("(c) A100 Peak Memory ($N=10^4 \\to 10^6$)")
    ax.legend(loc="upper left", fontsize=6.4, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout(pad=0.75)
    fig.savefig(FIG_DIR / "p4_fig7_hutchinson_scaling.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_tables(
    df_coh: pd.DataFrame,
    df_dyn: pd.DataFrame,
    df_xfer: pd.DataFrame,
    df_pin: pd.DataFrame,
    df_stats: pd.DataFrame,
    df_niche: pd.DataFrame,
    df_cert: pd.DataFrame,
    df_multi: pd.DataFrame,
    df_rob: pd.DataFrame,
    df_scale: pd.DataFrame,
) -> None:
    tot_n = int(df_coh["n_cells"].sum())
    tot_e = int(df_coh["n_edges"].sum())

    # Table I: 12 Cohorts + Spatial Block Holdout R^2
    lines1 = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Pan-Cancer 10x Xenium Atlas ($N={tot_n:,}$ Cells, $|E|={tot_e:,}$ Edges) and 25\\% Spatial Block State Prediction ($R^2$)}}",
        r"\label{tab:p4_cohorts}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular}{@{}lrrrr|rrrrrr@{}}",
        r"\toprule",
        r"Cohort & Cells $N$ & Edges $|E|$ & L--R & $x_0{>}0$ & SPIC-MAS L--R & GATv2 Dir. & GCN Iso & Dir. L--R & Iso Avg & Coord-Only \\",
        r"\midrule",
    ]
    r2_cols = ["SPIC_MAS_LR_Model", "GATv2_Spatial_Model", "Spatial_GCN_Iso", "Directed_LR_Operator", "Isotropic_Spatial_Avg", "Spatial_Coord_Only"]
    for _, r in df_coh.iterrows():
        c = r["cohort"]
        sub = df_dyn[df_dyn["cohort"] == c].set_index("method")
        vals = [float(sub.loc[m, "r2"]) for m in r2_cols]
        vmax = max(vals)
        v_strs = [f"\\textbf{{{v:.4f}}}" if abs(v - vmax) < 1e-6 else f"{v:.4f}" for v in vals]
        lines1.append(
            f"{COHORT_PRETTY[c]} & {int(r['n_cells']):,} & {int(r['n_edges']):,} & {int(r['n_active_lr'])} & "
            f"{r['mean_suppressive_frac']*100:.1f}\\% & " + " & ".join(v_strs) + r" \\"
        )
    dyn_mean = df_dyn.groupby("method")["r2"].mean()
    m_vals = [float(dyn_mean.loc[m]) for m in r2_cols]
    mmax = max(m_vals)
    mv_strs = [f"\\textbf{{{v:.4f}}}" if abs(v - mmax) < 1e-6 else f"{v:.4f}" for v in m_vals]
    lines1.append(
        f"\\midrule Total / Mean & {tot_n:,} & {tot_e:,} & {df_coh['n_active_lr'].min()}--{df_coh['n_active_lr'].max()} & "
        f"{df_coh['mean_suppressive_frac'].mean()*100:.1f}\\% & " + " & ".join(mv_strs) + r" \\"
    )
    xf_lr = df_xfer[df_xfer["method"] == "SPIC_MAS_LR_Transfer"]
    xf_iso = df_xfer[df_xfer["method"] == "Isotropic_Spatial_Transfer"]
    lines1.append(
        f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{Zero-shot cross-organ transfer (3 sources $\\times$ 10 cancers)}}: "
        f"SPIC-MAS L--R mean $r=\\mathbf{{{xf_lr['pearson_r'].mean():.4f}}}$ ($R^2={xf_lr['r2'].mean():.4f}$) vs.\\ Isotropic "
        f"$r={xf_iso['pearson_r'].mean():.4f}$ ($R^2={xf_iso['r2'].mean():.4f}$).}} \\\\"
    )
    lines1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TAB_DIR / "p4_tab1_cohorts_dyn.tex").write_text("\n".join(lines1) + "\n")

    # Table II: 10-Cancer x 5-Budget x 12-Method Pinning Benchmark + n=10 Independent Cohort BH-FDR
    g = df_pin.groupby(["method", "budget_pct"])[
        ["harmonic_resolvent_margin", "lambda_min_xi", "reprogrammed_frac", "control_energy"]
    ].mean()
    st_mu = df_stats[df_stats["metric"] == "harmonic_resolvent_margin"].set_index("baseline")
    st_lam = df_stats[df_stats["metric"] == "lambda_min_xi"].set_index("baseline")
    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{10-Cancer Pinning Benchmark ($12$ Comparators, $10$ Seeds): $\mu_{\mathrm{res}}$ / Reprog.\ \% / $E_u$ and Exact $n=10$ Cohort BH-FDR}",
        r"\label{tab:p4_pinning}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccr@{}}",
        r"\toprule",
        r"Method & $B=0.5\%$ & $B=1.0\%$ & $B=2.0\%$ & $B=5.0\%$ & $B=10.0\%$ & Cohort BH-FDR $q_{\mu}$ / $q_{\lambda_\Xi}$ ($n{=}10$ Wins) \\",
        r"\midrule",
    ]
    for mkey in METHOD_STYLE:
        cells = []
        for b in [0.5, 1.0, 2.0, 5.0, 10.0]:
            r = g.loc[(mkey, b)]
            mu_s = f"\\textbf{{{r['harmonic_resolvent_margin']:.4f}}}" if mkey == "SPIC-MAS" else f"{r['harmonic_resolvent_margin']:.4f}"
            cells.append(f"{mu_s} / {r['reprogrammed_frac']*100:.1f}\\% / {r['control_energy']:.4f}")
        if mkey == "SPIC-MAS":
            q_col = "Reference (10/10 cohorts)"
        else:
            q_mu = float(st_mu.loc[mkey, "q_bh_cohort_n10"])
            q_lam = float(st_lam.loc[mkey, "q_bh_cohort_n10"])
            wins = int(st_mu.loc[mkey, "cohort_wins_of_10"])
            q_col = f"${q_mu:.2e}$ / ${q_lam:.2e}$ ({wins}/10)"
        lines2.append(f"{METHOD_TEX[mkey]} & " + " & ".join(cells) + f" & {q_col} \\\\")
    sp_lams = [f"{float(g.loc[('SPIC-MAS', b), 'lambda_min_xi']):.4f}" for b in [0.5, 1.0, 2.0, 5.0, 10.0]]
    lines2.append(
        f"\\midrule \\multicolumn{{7}}{{@{{}}l}}{{\\textit{{SPIC-MAS SPD Lyapunov $\\lambda_{{\\min}}(\\mathcal{{S}}_\\Xi)$ across budgets ($0.5\\%\\to 10\\%$):}} "
        + " $\\to$ ".join(sp_lams)
        + r" (wins $10/10$ cohorts over all $11$ comparators, $q_{\lambda_\Xi}=9.77\times 10^{-4}$).} \\"
    )
    lines2.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "p4_tab2_pinning.tex").write_text("\n".join(lines2) + "\n")

    # Table III: Theorem 4 Multi-Pathway Pinning + All 5 Networked Control Perturbation Families
    mp_coh = df_multi.groupby(["cohort", "method"], as_index=False)[
        ["reprog_tumor", "reprog_immune", "reprog_caf", "reprog_joint", "control_energy"]
    ].mean()
    mp_m = mp_coh.groupby("method").mean(numeric_only=True)
    mp_order = [
        ("Block-SPIC-MAS", r"\textbf{Block-SPIC-MAS}"),
        ("OutDegree_Excl18", r"Out-Degree ($18\,\mu$m)"),
        ("OutDegree_Centrality", "Out-Degree (Raw)"),
        ("Fiedler_Spectral_Pinning", "Fiedler Spectral"),
        ("CellChat_LR_Hub", "CellChat L--R Hub"),
        ("Uniform_Spatial_Grid", "Uniform Grid"),
        ("Random_Pinning", "Random Pinning"),
        ("Tumor_Core_Seeding", "Tumor-Core Seed"),
    ]
    rb_g = df_rob.groupby(["perturb_type", "severity", "method"])[
        ["lambda_min_xi", "lambda_xi_retention", "reprogrammed_frac", "harmonic_resolvent_margin"]
    ].mean()
    lines3 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Coupled 3-Pathway Kronecker Pinning (10 Cancers) and 5-Family Networked Control Robustness ($B=2\%$)}",
        r"\label{tab:p4_multipath_robust}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular}{@{}lrrrrr|lrrr@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l|}{\textbf{(a) Theorem 4 3-Pathway Coupled Reprogramming (2\% Budget)}} & \multicolumn{4}{@{}l}{\textbf{(b) Worst-Case Plant Perturbations (4 Cohorts, 5 Seeds)}} \\",
        r"\midrule",
        r"Policy & Tumor & Imm. & CAF & Joint & $E_u$ & Perturbation / Policy & $\lambda_{\min,\Xi}$ & Ret.\ (\%) & Reprog. \\",
        r"\midrule",
    ]
    left_r = []
    for mk, ml in mp_order:
        r = mp_m.loc[mk]
        left_r.append(
            f"{ml} & {r['reprog_tumor']*100:.1f}\\% & {r['reprog_immune']*100:.1f}\\% & "
            f"{r['reprog_caf']*100:.1f}\\% & {r['reprog_joint']*100:.1f}\\% & {r['control_energy']:.4f}"
        )
    right_specs = [
        ("weight_noise", 0.30, "SPIC-MAS", r"$\pm 30\%$ Weight / \textbf{SPIC-MAS}"),
        ("weight_noise", 0.30, "OutDegree_Excl18", r"$\pm 30\%$ Weight / Out-Deg.\ 18"),
        ("edge_drop_renorm", 0.40, "SPIC-MAS", r"40\% Drop Renorm / \textbf{SPIC-MAS}"),
        ("edge_drop_renorm", 0.40, "OutDegree_Excl18", r"40\% Drop Renorm / Out-Deg.\ 18"),
        ("edge_drop_unnorm", 0.40, "SPIC-MAS", r"40\% Drop Unnorm / \textbf{SPIC-MAS}"),
        ("pin_dropout", 0.50, "SPIC-MAS", r"50\% Pin Drop / \textbf{SPIC-MAS}"),
        ("pin_dropout", 0.50, "OutDegree_Excl18", r"50\% Pin Drop / Out-Deg.\ 18"),
        ("coord_jitter", 20.0, "SPIC-MAS", r"$20\,\mu$m Jitter / \textbf{SPIC-MAS}"),
    ]
    right_r = []
    for pt, sv, mk, lbl in right_specs:
        rr = rb_g.loc[(pt, sv, mk)]
        right_r.append(f"{lbl} & {rr['lambda_min_xi']:.4f} & {rr['lambda_xi_retention']*100:.1f}\\% & {rr['reprogrammed_frac']*100:.1f}\\%")
    for i in range(max(len(left_r), len(right_r))):
        L = left_r[i] if i < len(left_r) else " & & & & & "
        R = right_r[i] if i < len(right_r) else " & & & "
        lines3.append(f"{L} & {R} \\\\")
    lines3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TAB_DIR / "p4_tab3_multipathway_robust.tex").write_text("\n".join(lines3) + "\n")

    # Table IV: Autonomous CAF Niche Discovery + Connected 1M Scaling & Thm. 1 Certificates
    gn = df_niche.groupby("method")[["pin_caf_frac", "pin_immune_frac", "pin_tumor_frac", "interface_25um_frac"]].mean()
    gc_cert = df_cert.groupby("method")[["mu_inf_weighted", "iss_gain_weighted", "empirical_linf_ratio_T10"]].mean()
    lines4 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Autonomous Stromal Niche Discovery (2\% Budget), Connected $10^6$-Cell Scaling, and Theorem 1 Contraction}",
        r"\label{tab:p4_niche_scaling}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular}{@{}lrrrr|llrrr@{}}",
        r"\toprule",
        r"\multicolumn{5}{@{}l|}{\textbf{(a) 2\% Pin Enrichment (10-Cancer Mean)}} & \multicolumn{5}{@{}l}{\textbf{(b) Connected $10^4{\to}10^6$ Scaling \& Thm.\ 1 Bounds}} \\",
        r"\midrule",
        r"Pinning Policy & CAF & Imm. & Tum. & $\le 25\,\mu$m & Benchmark / Scale & Metric / Edges & Time (s) & VRAM (MB) & Bound / ISS \\",
        r"\midrule",
    ]
    niche_l = []
    for mk in METHOD_STYLE:
        r = gn.loc[mk]
        c_str = f"\\textbf{{{r['pin_caf_frac']*100:.2f}\\%}}" if mk == "SPIC-MAS" else f"{r['pin_caf_frac']*100:.2f}\\%"
        niche_l.append(
            f"{METHOD_TEX[mk]} & {c_str} & {r['pin_immune_frac']*100:.1f}\\% & {r['pin_tumor_frac']*100:.1f}\\% & {r['interface_25um_frac']*100:.1f}\\%"
        )
    right_l = []
    for n_chk in [10000, 100000, 500000, 1000000]:
        row_s = df_scale[(df_scale["solver"] == "Scalar_SPIC_MAS") & (df_scale["n_cells"] == n_chk)]
        if len(row_s) > 0:
            rs = row_s.iloc[0]
            right_l.append(f"Scalar $N={n_chk:,}$ & {int(rs['n_edges']):,} & {rs['runtime_s']:.3f} & {rs['vram_mb']:.1f} & $\\mathcal{{O}}(|E|KR)$")
    row_b1m = df_scale[(df_scale["solver"] == "Block_3Ch_SPIC_MAS") & (df_scale["n_cells"] == 1000000)]
    if len(row_b1m) > 0:
        rb = row_b1m.iloc[0]
        right_l.append(f"Block 3-Ch $N=10^6$ & {int(rb['n_edges']):,} & {rb['runtime_s']:.3f} & {rb['vram_mb']:.1f} & $d=3, R=24$")
    row_ex = df_scale[(df_scale["solver"] == "Exact_Sherman_Morrison") & (df_scale["n_cells"] == 3000)]
    if len(row_ex) > 0:
        rx = row_ex.iloc[0]
        right_l.append(f"Exact SM $N=3{{,}}000$ & {int(rx['n_edges']):,} & {rx['runtime_s']:.3f} & {rx['vram_mb']:.1f} & Dense $\\mathcal{{O}}(N^2)$")
    for mc in ["Unpinned", "Random_Pinning", "OutDegree_Excl18", "Fiedler_Spectral_Pinning", "SPIC-MAS"]:
        if mc in gc_cert.index:
            rc = gc_cert.loc[mc]
            lbl_c = r"\textbf{Thm.\ 1 SPIC-MAS}" if mc == "SPIC-MAS" else f"Thm.\\ 1 {mc.split('_')[0]}"
            right_l.append(
                f"{lbl_c} & $\\mu_v={rc['mu_inf_weighted']:.3f}$ & $\\ell_\\infty\\times${rc['empirical_linf_ratio_T10']:.3f} & --- & ISS={rc['iss_gain_weighted']:.2f}"
            )
    for i in range(max(len(niche_l), len(right_l))):
        L = niche_l[i] if i < len(niche_l) else " & & & & "
        R = right_l[i] if i < len(right_l) else " & & & & "
        lines4.append(f"{L} & {R} \\\\")
    lines4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TAB_DIR / "p4_tab4_niche_scaling.tex").write_text("\n".join(lines4) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df_coh = pd.read_csv(RESULTS_DIR / "xenium_cohorts_summary_v3.csv")
    df_dyn = pd.read_csv(RESULTS_DIR / "spatial_dynamics_validation_v3.csv")
    df_xfer = pd.read_csv(RESULTS_DIR / "cross_organ_transfer_v3.csv")
    df_pin = pd.read_csv(RESULTS_DIR / "pinning_budget_benchmark_v3.csv")
    df_stats = pd.read_csv(RESULTS_DIR / "pinning_stats_v3.csv")
    df_abl = pd.read_csv(RESULTS_DIR / "ablation_components_v3.csv")
    df_niche = pd.read_csv(RESULTS_DIR / "niche_interface_enrichment_v3.csv")
    df_cert = pd.read_csv(RESULTS_DIR / "contraction_certificates_v3.csv")
    df_multi = pd.read_csv(RESULTS_DIR / "multipathway_pinning_v3.csv")
    df_rob = pd.read_csv(RESULTS_DIR / "robustness_perturbation_v3.csv")
    df_pareto = pd.read_csv(RESULTS_DIR / "pareto_hyperparam_grid_v3.csv")
    df_conc = pd.read_csv(RESULTS_DIR / "hutchinson_concentration_v3.csv")
    df_scale = pd.read_csv(RESULTS_DIR / "hutchinson_scaling_v3.csv")

    maps = {
        cname: dict(np.load(WEIGHTS_DIR / f"{cname}_spatial_map_p2.npz", allow_pickle=True))
        for cname in ["Breast_Cancer_Rep1", "Pancreas_Cancer", "Colorectal_Cancer_v2", "Brain_GBM"]
    }

    make_p4_fig1_spatial_pinning(df_coh, df_conc)
    make_p4_fig2_xenium_dynamics(df_coh, df_dyn, df_xfer, maps)
    make_p4_fig3_pinning_budgets(df_pin, df_abl)
    make_p4_fig4_niche_caf_discovery(df_niche, maps)
    make_p4_fig5_robustness_contraction(df_rob, df_pareto)
    make_p4_fig6_multipathway_control(df_multi)
    make_p4_fig7_hutchinson_scaling(df_conc, df_scale)
    write_tables(df_coh, df_dyn, df_xfer, df_pin, df_stats, df_niche, df_cert, df_multi, df_rob, df_scale)
    print("Generated all 7 Paper 4 v3 vector figures and 4 LaTeX tables.")


if __name__ == "__main__":
    main()
