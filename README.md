# Paper 4 — SPIC-MAS & Block-SPIC-MAS: Resolvent-Guided Spatial Pinning Control of Ligand–Receptor Multi-Agent Tumor Microenvironments at Million-Cell Scale

- **Target Venues**: *IEEE Transactions on Automatic Control (IEEE TAC)* (1st), *IEEE Transactions on Control of Network Systems (IEEE TCNS)* (2nd), *IEEE Transactions on Biomedical Engineering (IEEE TBME)* (3rd)
- **Public Code & Benchmark Archive**: [`https://github.com/dashitongzhi/SPIC-MAS`](https://github.com/dashitongzhi/SPIC-MAS)
- **Main Manuscript PDF**: [`SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf`](SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf) (**14 pages**, `IEEEtran` two-column Regular Paper with Appendices A–E)
- **Submission Kit & Guide**: [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md), [`submission/COVER_LETTER_IEEE.md`](submission/COVER_LETTER_IEEE.md), [`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)

---

## Core Idea & Control-Theoretic Highlights (`v3` Top-Journal Revision)

We cast therapeutic remodeling of solid tumor microenvironments profiled by subcellular spatial transcriptomics (**10x Genomics Xenium**) as a directed nonlinear multi-agent pinning control problem over $38$ curated ligand--receptor (L--R) paracrine pairs ($d=1$ scalar and $d=3$ coupled Tumor EMT / Immune Exhaustion / CAF Stromal Kronecker plant):

$$\dot{X}(t) = \alpha\big(W_{\mathrm{LR}}\tanh(\beta X(t))K^\top - (1+\eta)X(t)\big) + g D_{\mathcal{P}}\big(\mathbf{1}x_{\mathrm{ref},3}^\top - X(t)\big)$$

1. **Grounded Nonsingular $M$-Matrix & Perron SPD Lyapunov Operator (Proposition 1)**: Pinning $\mathcal{P}$ yields strictly row diagonally dominant nonsingular $M$-matrices $M(\mathcal{P}) = (1+\eta)I - W_{\mathrm{LR}} + g D_{\mathcal{P}}$ ($\eta=0.08$, $\beta_{\mathrm{crit}} = 1.08$) and a strictly positive-definite Perron-symmetrized Lyapunov operator $\mathcal{S}_{\Xi}(\mathcal{P}) = \Xi^{-1/2}\mathcal{L}_{\Xi}(\mathcal{P})\Xi^{-1/2} \succ 0$ ($\Xi = \mathrm{diag}(u_0 / v_0)$).
2. **Weighted $\ell_\infty$ Global Contraction & $L_\infty$ ISS (Theorem 1)**: Weighting $\ell_\infty$ by $v(\mathcal{P}) = M_\alpha(\mathcal{P})^{-1}\mathbf{1} > 0$ establishes global contraction $\mu_{\infty,v}(J_{\mathcal{P}}) \le -\alpha\beta/\|v(\mathcal{P})\|_\infty < 0$ for $\beta \le 1$, ISS gain $\gamma_{\mathrm{ISS}} = 35.61$, forward invariance of the Euler state box `[-1.5, 1.5]` ($T=35, \Delta t=0.25$), `19.10%` potential reduction, and tightest $T=10$ (`40` steps, $\mathrm{Unif}[-0.8, 0.8]^N$ dual initializations, `seed=42`, $x_{\mathrm{ref}}=-0.55$) empirical $\ell_\infty$ trajectory contraction (`0.1988` vs.\ `0.3521` unpinned and `0.3328` `Out-Degree (18 um)`).
3. **Exact $M$-Matrix Weak Submodularity & Linear-Time GPU Primal--Adjoint Oracle (Theorem 2)**: Proves entrywise $M$-matrix weak submodularity ratio $\alpha_s \ge \frac{\eta(1+\eta+g)}{(1+\eta)(\eta+g)} > 0$ ($\alpha_s \ge 0.1028 \implies 1 - e^{-\alpha_s} \ge 9.77\%$ worst-case guarantee vs.\ `91.86%` empirical trace retention at $R=48$ and `92.84%` at $R=192$) without asymmetric Löwner assumptions. Multi-round selection (`q_b = min(ceil(k / min(B_rnd, k)), k - |P|)`) with GPU damped Jacobi ($\omega_{\mathrm{jac}}=0.90$, contraction factor $\rho_\omega \le 1 - \omega_{\mathrm{jac}}\eta/(1+\eta) = 0.9333$, $K_{\mathrm{it}}=30$) over $R=48$ Rademacher probes achieves **`0.50% ± 0.41%`** trace error and **`0.000% (<1e-5)`** discrepancy between 80-step seeded preconditioned LOBPCG and exact sparse `eigsh` across 80 test graphs.
4. **Five-Family Networked Control Robustness (Theorem 3, 4 Organs × 5 Seeds, $B=2\%$)**:
   - **$\pm 30\%$ Edge Uncertainty**: SPIC-MAS retains **`97.95%`** SPD stability ($\lambda_{\min,\Xi}: 0.0838 \to 0.0826$; $\mu_{\mathrm{res}}$ retention `100.03%`; empirical $|\Delta \mathrm{Tr}/N| = 0.00037$ vs.\ conservative bound `3.6646` at $\|\Delta_W\|_\infty = 0.2932$) vs.\ `Fiedler` (`37.40%`), `Out-Degree (18 um)` (`12.08%`), and `Random` (`0.68%`).
   - **Row-Renormalized vs.\ Unnormalized 40% Link Dropout**: Retains **`99.72%`** ($\lambda_{\min,\Xi}=0.0841$) under row renormalization and leads at $\lambda_{\min,\Xi}=\mathbf{0.4395}$ under unnormalized pruning.
   - **50% Actuator Loss & $20\,\mu\text{m}$ Coordinate Jitter**: Leads all 4 comparators with $\lambda_{\min,\Xi}=\mathbf{0.0800}$ (`95.05%` retention, $\mu_{\mathrm{res}}=0.9031$) and $\lambda_{\min,\Xi}=\mathbf{0.0807}$ (`95.93%`, $\mu_{\mathrm{res}}=0.9138$).
5. **Coupled 3-Pathway Kronecker Control (`Block-SPIC-MAS`, Theorem 4)**: Rank-$d$ Woodbury updates across Tumor EMT (`43.10%`), Immune Exhaustion (`53.30%`), and CAF Stromal (`48.30%`) achieve **`48.43%`** joint channel-mean reprogramming ($\bar{X}_i(T) < 0$ given $\bar{X}_i(0) > 0$) at **$E_u = 0.0089$** (`1.81x` lower energy than `Tumor-Core` `48.61%` at `0.0162`, and lower energy than `Out-Degree (18 um)` `49.14%` at `0.0093`).
6. **12-Tissue Pan-Cancer Atlas (`N = 3,713,745` Cells, `|E| = 58,983,598` Edges) & Stitched Connected 1M Scaling (`NVIDIA A100-SXM4-80GB`)**:
   - **25% Spatial Block Holdout & Cross-Organ Transfer**: Directed L--R operator attains top holdout $R^2 = \mathbf{0.1492}$ ($r=0.3860$) across all 12 tissues.
   - **10-Cancer × 5-Budget × 12-Comparator Benchmark (`10` Seeds, Exact $n=10$ Cohort BH-FDR)**: Harmonic $\mu_{\mathrm{res}}: 0.8903 \to \mathbf{1.0247}$ and SPD $\lambda_{\min}(\mathcal{S}_{\Xi}): 0.0784 \to \mathbf{0.1341}$, winning **`10/10` independent cohorts** against all `11` comparators including fair `Out-Degree (18 um)`, `CellChat (18 um)`, and `Primal-Only SPIC` ($q_{\mathrm{BH}} = 9.77\times 10^{-4}$), cutting energy **$3.23\times$** vs.\ `Tumor-Core` at `B=10%` (`0.0341` vs.\ `0.1104`).
   - **Component Ablation (`B=2%`)**: Removing adjoint solves (`Primal-Only SPIC`) lowers $\mu_{\mathrm{res}}$ (`0.9174 -> 0.9132`) down to `Out-Degree (18 um)` (`0.9133`).
   - **Label-Blind Stromal CAF Niche Discovery (`B=2%`)**: Allocates **`25.32%`** of pins to CAFs (#1 of `12` policies; `48.69%` Melanoma, `46.94%` Breast Rep2, `39.94%` Breast Rep1).
   - **Stitched Connected `1,000,000`-Cell Graph (`15,995,290` Edges, `3,975` Cross-Seam Links)**: Under shared A100 load (`99%` SM util., `19.6–22.9 GB` total), scalar `SPIC-MAS` runs in **`10.128 s`** / **`1,998.0 MB` (`1.95 GB`)** ($N^{0.92}$) and `Block-SPIC-MAS` in **`11.846 s`** / **`3,199.9 MB` (`3.12 GB`)** ($N^{0.87}$) vs.\ Exact SM `8.130 s` at $N=3{,}000$ ($N^{3.07}$).

---

## Directory Structure

```text
Paper4_SPIC-MAS_Spatial_Pinning_Control/
├── SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf   # Compiled 14-page IEEEtran Regular Paper PDF
├── README.md / STUDY_GUIDE_CN.md               # English overview & Chinese defense guide
├── SUBMISSION_GUIDE.md                         # IEEE TAC/TCNS submission checklist & reviewer Q&A
├── LICENSE / requirements.txt / .gitignore     # Open-source MIT release scaffolding
├── colab_spic_mas_benchmark.ipynb              # Colab GPU reproduction notebook
├── submission/                                 # COVER_LETTER_IEEE.md & DECLARATIONS_AND_METADATA.md
├── manuscript/                                 # main.tex (Appendices A–E), references.bib (44 keys), 7 figs, 4 tabs
├── src/                                        # spic_mas.py, baselines.py, run_spic_suite_v3.py, make_assets.py, verify_paper.py
├── tests/smoke_test.py                         # Offline regression & eigsh/LOBPCG parity unit test
├── results/ & weights/                         # Legacy v1 T4 artifacts (preserved intact)
├── results_v2/ & weights_v2/                   # v2 intermediate A100 archive (preserved intact)
└── results_v3/ & weights_v3/                   # Final v3 A100 14 CSVs + environment_v3.json + 4 .npz maps
```

---

## Reproduction & Verification Commands

```bash
pip install -r requirements.txt

# 1. Regenerate 7 vector figures & 4 Booktabs tables from results_v3/ & weights_v3/
python3 -B src/make_assets.py

# 2. Compile zero-warning 14-page IEEEtran PDF (T1 + microtype) and sync root copy
(cd manuscript && tectonic --keep-logs main.tex) && cp manuscript/main.pdf SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf

# 3. Run offline smoke tests and strict v3 code/CSV/typography parity verification
PYTHONPATH=src python3 -B tests/smoke_test.py
PYTHONPATH=src python3 -B src/verify_paper.py
```

---

## Submission Separation & Ethics

Paper 4 (`SPIC-MAS`) is completely self-contained and shares zero figures, tables, proofs, datasets, or problem formulations with any companion work (Papers 1–3, 5–8). Prior to submitting to *IEEE TAC* / *IEEE TCNS*, replace all `TODO(PERSONAL_INFO)` / `[Author ...]` placeholders listed in [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md).
