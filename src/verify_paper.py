"""Paper 4 (SPIC-MAS) v3 artifact, TeX layout, code-to-TeX parity, citation, and submission kit verifier."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pypdfium2 as pdfium


ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT_DIR = ROOT / "manuscript"
RESULTS_V3_DIR = ROOT / "results_v3"
WEIGHTS_V3_DIR = ROOT / "weights_v3"

EXPECTED_CSVS_V3 = [
    "xenium_cohorts_summary_v3.csv",
    "spatial_dynamics_validation_v3.csv",
    "cross_organ_transfer_v3.csv",
    "pinning_budget_benchmark_v3.csv",
    "pinning_budget_seeds_v3.csv",
    "pinning_stats_v3.csv",
    "ablation_components_v3.csv",
    "niche_interface_enrichment_v3.csv",
    "contraction_certificates_v3.csv",
    "multipathway_pinning_v3.csv",
    "robustness_perturbation_v3.csv",
    "pareto_hyperparam_grid_v3.csv",
    "hutchinson_concentration_v3.csv",
    "hutchinson_scaling_v3.csv",
]

EXPECTED_FIGURES = [
    "p4_fig1_spatial_pinning.pdf",
    "p4_fig2_xenium_dynamics.pdf",
    "p4_fig3_pinning_budgets.pdf",
    "p4_fig4_niche_caf_discovery.pdf",
    "p4_fig5_robustness_contraction.pdf",
    "p4_fig6_multipathway_control.pdf",
    "p4_fig7_hutchinson_scaling.pdf",
]

EXPECTED_TABLES = [
    "p4_tab1_cohorts_dyn.tex",
    "p4_tab2_pinning.tex",
    "p4_tab3_multipathway_robust.tex",
    "p4_tab4_niche_scaling.tex",
]

EXPECTED_WEIGHTS_V3 = [
    "Breast_Cancer_Rep1_spatial_map_p2.npz",
    "Pancreas_Cancer_spatial_map_p2.npz",
    "Colorectal_Cancer_v2_spatial_map_p2.npz",
    "Brain_GBM_spatial_map_p2.npz",
]

EXPECTED_SUBMISSION_FILES = [
    "LICENSE",
    "requirements.txt",
    ".gitignore",
    "README.md",
    "STUDY_GUIDE_CN.md",
    "SUBMISSION_GUIDE.md",
    "submission/COVER_LETTER_IEEE.md",
    "submission/DECLARATIONS_AND_METADATA.md",
]

FORBIDDEN_CROSS_PAPER = [
    "MIVS-CL",
    "MAVS",
    "CL-VSSC",
    "KGC-MPC",
    "GRAM-UIO",
    "Dual-Causal",
    "SB-CBF",
    "PH-CCM",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify() -> int:
    errors: list[str] = []

    # 1. Legacy v1 & v2 results preserved
    for leg in ["results", "weights", "results_v2", "weights_v2"]:
        if not (ROOT / leg).is_dir():
            errors.append(f"Legacy directory missing: {leg}/")

    # 2. results_v3 & environment_v3.json
    for csv_name in EXPECTED_CSVS_V3:
        p = RESULTS_V3_DIR / csv_name
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty results_v3 CSV: {csv_name}")
    env_path = RESULTS_V3_DIR / "environment_v3.json"
    if not env_path.exists():
        errors.append("Missing results_v3/environment_v3.json")
    else:
        env = json.loads(env_path.read_text())
        if env.get("n_cohorts") != 12 or env.get("n_cancer_cohorts") != 10:
            errors.append(f"Unexpected cohort counts in environment_v3.json: {env}")
        if env.get("n_stochastic_seeds") != 10:
            errors.append(f"Expected 10 stochastic seeds, got {env.get('n_stochastic_seeds')}")
        if env.get("total_cells") != 3713745 or env.get("total_edges") != 58983598:
            errors.append(f"Unexpected atlas totals in environment_v3.json: {env}")

    # 3. weights_v3
    for w_name in EXPECTED_WEIGHTS_V3:
        p = WEIGHTS_V3_DIR / w_name
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing weights_v3 file: {w_name}")

    # 4. Submission kit & open-source scaffolding
    for rel in EXPECTED_SUBMISSION_FILES:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty submission/repo file: {rel}")

    # 5. Exact figures & tables
    fig_dir = MANUSCRIPT_DIR / "figures"
    for f_name in EXPECTED_FIGURES:
        if not (fig_dir / f_name).exists():
            errors.append(f"Missing figure: {f_name}")
    tab_dir = MANUSCRIPT_DIR / "tables"
    for t_name in EXPECTED_TABLES:
        if not (tab_dir / t_name).exists():
            errors.append(f"Missing table: {t_name}")

    # 6. PDF parity & 12-14 page check
    root_pdf = ROOT / "SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf"
    main_pdf = MANUSCRIPT_DIR / "main.pdf"
    if not root_pdf.exists() or not main_pdf.exists():
        errors.append("Missing compiled PDF (main.pdf or root SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf).")
    else:
        if _sha256(root_pdf) != _sha256(main_pdf):
            errors.append("Root PDF and manuscript/main.pdf SHA-256 mismatch.")
        doc = pdfium.PdfDocument(str(main_pdf))
        n_pages = len(doc)
        if not (12 <= n_pages <= 14):
            errors.append(f"Expected 12-14 IEEEtran pages, found {n_pages}.")
        doc.close()

    # 7. TeX log checks
    log_path = MANUSCRIPT_DIR / "main.log"
    if not log_path.exists():
        errors.append("Missing manuscript/main.log.")
    else:
        log_txt = log_path.read_text(errors="replace")
        if "LaTeX Font Warning:" in log_txt:
            errors.append("LaTeX Font Warning found in main.log.")
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt):
            pts = float(m.group(1))
            if pts > 0.0:
                errors.append(f"Overfull \\hbox ({pts:.2f}pt) found in main.log.")
        if "Underfull \\vbox" in log_txt:
            errors.append("Underfull \\vbox warning found in main.log.")
        if "Underfull \\hbox" in log_txt:
            errors.append("Underfull \\hbox warning found in main.log.")
        if re.search(r"Warning:.*(Undefined|Citation|Reference)", log_txt):
            errors.append("Undefined citation or reference warning in main.log.")

    # 8. Manuscript integrity, citations, code-to-TeX parity, and zero leaks
    tex_txt = (MANUSCRIPT_DIR / "main.tex").read_text()
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", (MANUSCRIPT_DIR / "references.bib").read_text()))
    cited_keys: set[str] = set()
    for grp in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex_txt):
        for k in grp.split(","):
            cited_keys.add(k.strip())
    if len(bib_keys) < 44:
        errors.append(f"Expected >= 44 BibTeX keys, found {len(bib_keys)}.")
    if cited_keys - bib_keys:
        errors.append(f"Missing BibTeX definitions for cited keys: {sorted(cited_keys - bib_keys)}")
    if bib_keys - cited_keys:
        errors.append(f"Uncited BibTeX entries in references.bib: {sorted(bib_keys - cited_keys)}")
    if "`" in tex_txt:
        errors.append("Markdown backtick (`) found in manuscript/main.tex.")
    for leak in FORBIDDEN_CROSS_PAPER:
        if leak in tex_txt:
            errors.append(f"Cross-paper leakage term found in main.tex: {leak}")
    for f_name in EXPECTED_FIGURES:
        if f"figures/{f_name}" not in tex_txt:
            errors.append(f"Figure not included in main.tex: {f_name}")
    for t_name in EXPECTED_TABLES:
        stem = t_name[:-4]
        if f"tables/{stem}" not in tex_txt:
            errors.append(f"Table not included in main.tex: {t_name}")

    # Code-to-TeX parity & proof hygiene checks
    if "38" not in tex_txt:
        errors.append("Missing curated 38 L-R pair count in main.tex.")
    if "0.25" not in tex_txt:
        errors.append("Missing dt=0.25 integration step in main.tex.")
    if "0.90" not in tex_txt:
        errors.append("Missing omega_jac=0.90 Jacobi relaxation factor in main.tex.")
    if "Löwner" in tex_txt or "L\\\"owner" in tex_txt or "Lowner" in tex_txt:
        errors.append("Invalid asymmetric Lowner ordering reference found in main.tex.")
    if "10^{-14}" in tex_txt or "10^{-15}" in tex_txt:
        errors.append("Pseudo-replicated n=50 p/q-value token (10^{-14}/10^{-15}) found in main.tex.")
    if "https://github.com/dashitongzhi/SPIC-MAS" not in tex_txt:
        errors.append("Missing GitHub URL https://github.com/dashitongzhi/SPIC-MAS in main.tex.")
    if "-1.5, 1.5" not in tex_txt:
        errors.append("Missing [-1.5, 1.5] Euler state box clamping in main.tex.")
    if "-0.8, 0.8" not in tex_txt:
        errors.append("Missing Unif[-0.8, 0.8] dual-initial-state contraction protocol in main.tex.")
    if r"\omega_{\mathrm{jac}} = 0.90" not in tex_txt:
        errors.append("Missing explicit \\omega_{\\mathrm{jac}} = 0.90 damped Jacobi factor in main.tex.")
    if r"\lceil k / \min(B_{\mathrm{rnd}}, k) \rceil" not in tex_txt:
        errors.append("Missing exact per-round quota q_b formula in main.tex.")

    # 9. Exact CSV-to-manuscript numerical consistency checks (v3)
    df_coh = pd.read_csv(RESULTS_V3_DIR / "xenium_cohorts_summary_v3.csv")
    df_dyn = pd.read_csv(RESULTS_V3_DIR / "spatial_dynamics_validation_v3.csv")
    df_pin = pd.read_csv(RESULTS_V3_DIR / "pinning_budget_benchmark_v3.csv")
    df_stats = pd.read_csv(RESULTS_V3_DIR / "pinning_stats_v3.csv")
    df_niche = pd.read_csv(RESULTS_V3_DIR / "niche_interface_enrichment_v3.csv")
    df_multi = pd.read_csv(RESULTS_V3_DIR / "multipathway_pinning_v3.csv")
    df_scale = pd.read_csv(RESULTS_V3_DIR / "hutchinson_scaling_v3.csv")
    df_rob = pd.read_csv(RESULTS_V3_DIR / "robustness_perturbation_v3.csv")

    tot_cells = int(df_coh["n_cells"].sum())
    tot_edges = int(df_coh["n_edges"].sum())
    spic_r2 = float(df_dyn[df_dyn["method"] == "SPIC_MAS_LR_Model"]["r2"].mean())
    spic_mu10 = float(df_pin[(df_pin["method"] == "SPIC-MAS") & (df_pin["budget_pct"] == 10.0)]["harmonic_resolvent_margin"].mean())
    spic_lam10 = float(df_pin[(df_pin["method"] == "SPIC-MAS") & (df_pin["budget_pct"] == 10.0)]["lambda_min_xi"].mean())
    spic_caf = float(df_niche[(df_niche["method"] == "SPIC-MAS") & (df_niche["budget_pct"] == 2.0)]["pin_caf_frac"].mean()) * 100.0
    blk_joint = float(df_multi[df_multi["method"] == "Block-SPIC-MAS"].groupby("cohort")["reprog_joint"].mean().mean()) * 100.0
    sc_1m_t = float(df_scale[(df_scale["solver"] == "Scalar_SPIC_MAS") & (df_scale["n_cells"] == 1000000)]["runtime_s"].iloc[0])
    bk_1m_t = float(df_scale[(df_scale["solver"] == "Block_3Ch_SPIC_MAS") & (df_scale["n_cells"] == 1000000)]["runtime_s"].iloc[0])
    wn_ret = float(
        df_rob[(df_rob["perturb_type"] == "weight_noise") & (df_rob["severity"] == 0.3) & (df_rob["method"] == "SPIC-MAS")][
            "lambda_xi_retention"
        ].mean()
    ) * 100.0
    max_q_n10 = float(df_stats[df_stats["metric"] == "lambda_min_xi"]["q_bh_cohort_n10"].max())
    if max_q_n10 > 1e-3:
        errors.append(f"Expected n=10 cohort BH-FDR <= 1e-3 for lambda_min_xi, got {max_q_n10}")

    required_tokens = [
        f"{tot_cells:,}".replace(",", "{,}"),
        f"{tot_edges:,}".replace(",", "{,}"),
        f"{spic_r2:.4f}",
        f"{spic_mu10:.4f}",
        f"{spic_lam10:.4f}",
        f"{spic_caf:.2f}\\%",
        f"{blk_joint:.2f}\\%",
        f"{sc_1m_t:.3f}",
        f"{bk_1m_t:.3f}",
        f"{wn_ret:.2f}\\%",
        r"9.77\times 10^{-4}",
    ]
    for tok in required_tokens:
        if tok not in tex_txt:
            errors.append(f"CSV-backed metric token missing from main.tex: {tok}")

    if errors:
        print("[Paper 4 verify_paper.py FAILED]")
        for e in errors:
            print("  -", e)
        return 1

    print(
        f"[Paper 4 verify_paper.py PASSED] 12 cohorts ({tot_cells:,} cells, {tot_edges:,} edges), "
        f"14 CSVs, 7 figs, 4 tabs, 44 bib keys, R2={spic_r2:.4f}, mu10={spic_mu10:.4f}, lam_xi10={spic_lam10:.4f}, "
        f"CAF={spic_caf:.2f}%, 3Ch={blk_joint:.2f}%, 1M={sc_1m_t:.3f}s/{bk_1m_t:.3f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(verify())
