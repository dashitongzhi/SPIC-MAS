# PaperPlaza / ScholarOne Metadata & Declarations (Ready to Copy-Paste)

---

## 1. Manuscript Metadata

- **Full Title**:
  `Resolvent-Guided Spatial Pinning Control of Ligand--Receptor Multi-Agent Tumor Microenvironments at Million-Cell Scale`
- **Short Running Title** (`<= 50` characters):
  `Spatial Pinning Control of TME Networks` *(39 chars)*
- **Article Type**: Regular Paper
- **Target Primary Venue**: *IEEE Transactions on Automatic Control* (*IEEE TAC*)
- **Alternative Venues**: *IEEE Transactions on Control of Network Systems* (*IEEE TCNS*), *IEEE Transactions on Biomedical Engineering* (*IEEE TBME*)
- **Manuscript Length**: 14 double-column `IEEEtran` pages (including proofs and 44 references)
- **GitHub Public Repository**: `https://github.com/dashitongzhi/SPIC-MAS`

---

## 2. Plain-Text Abstract (PaperPlaza / ScholarOne `<= 250` Words Compliant)

> Copy-paste verbatim into the submission portal Abstract box (`<= 250` words):

Tumor immune evasion arises from directed paracrine feedback across malignant nests, cancer-associated fibroblasts (CAFs), and lymphocytes. Because dense O(N^3) resolvent and eigenvalue solvers fail on 10^5-10^6 cell spatial transcriptomics tissues, we propose SPIC-MAS and coupled multi-pathway Block-SPIC-MAS. Modeling tissues as directed ligand-receptor (L-R) networks, pinning subset P yields grounded nonsingular M-matrices M(P)=(1+eta)I-W_LR+g D_P and Kronecker operators M_blk(P). Using weighted l_infty measures, we prove global exponential contraction, L_infty input-to-state stability, Lipschitz-Gershgorin/Weyl perturbation margins, exact M-matrix weak submodularity of trace reduction, and a d x d Woodbury update. A matrix-free GPU primal-adjoint Hutchinson-Jacobi oracle with R=48 probes (0.50% trace error) runs in O(|E|KR) time. Across 12 Xenium tissues (N=3,713,745 cells, |E|=58,983,598 edges) on an A100 GPU, SPIC-MAS wins 10/10 cancer cohorts over all 11 comparators across 5 budgets (0.5%-10%, 10 seeds) on harmonic resolvent margin (0.8903 to 1.0247) and Perron-symmetrized Lyapunov stability (0.0784 to 0.1341; exact cohort BH-FDR q <= 9.77e-4), cuts energy 3.23x vs. tumor-core seeding at 10%, enriches 25.32% of 2% pins on CAFs label-free (up to 48.69%), retains 97.95% stability under +/-30% edge noise and 99.72% under 40% renormalized dropout, steers 48.43% three-pathway states (0.0089 energy), and scales to 1,000,000 stitched cells (16.00M edges) in 10.128 s / 1.95 GB VRAM (11.846 s / 3.12 GB block).

---

## 3. Keywords (`IEEE Index Terms`)

`Pinning control, multi-agent systems, M-matrix resolvent trace, contraction theory, Hutchinson estimator, Kronecker systems, spatial transcriptomics.`

---

## 4. Standard Compliance Declarations (Copy-Paste Ready)

- **Data and Code Availability Statement**:
  > All experiments rely exclusively on publicly available, de-identified 10x Genomics Xenium human spatial transcriptomics tissues (12 primary cohorts totaling 3,713,745 cells and 58,983,598 directed ligand--receptor edges). Complete Python/PyTorch solver implementations, Google Colab A100 reproduction notebooks, figure/table generators, LaTeX source files, and verified experimental result archives (`results_v3/`) are publicly released under the MIT license at `https://github.com/dashitongzhi/SPIC-MAS`.
- **Declaration of Competing Interest**:
  > The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.
- **Ethics & Consent Statement**:
  > This study conducts secondary methodological analysis exclusively on publicly released, de-identified 10x Genomics Xenium spatial transcriptomics datasets. No new human participants, clinical trials, or animal experiments were performed.
- **Funding Statement**:
  > `[TODO(PERSONAL_INFO): Insert grant agency and grant number, OR state "This research received no specific external grant from funding agencies in the public, commercial, or not-for-profit sectors."]`
- **CRediT Authorship Contribution Statement** *(if requested)*:
  > **[TODO(PERSONAL_INFO): Author 1 Name]**: Conceptualization, Methodology, Software, Formal analysis, Validation, Writing - original draft, Visualization. *(Add co-authors' Supervision / Funding acquisition / Writing - review & editing roles if applicable.)*

---

## 5. Control / *Automatica* Backup Highlights (`<= 85` Characters Each)

1. Directed M-matrix pinning guarantees weighted l_infty contraction and L_infty ISS.
2. Exact M-matrix weak submodularity removes asymmetric Lowner ordering flaws.
3. GPU Hutchinson-Jacobi oracle matches exact eigsh (<1e-5) in O(|E|KR) time.
4. Wins 10/10 Xenium cancer cohorts over 11 comparators (BH-FDR q <= 9.77e-4).
5. Scales across a connected 1M-cell spatial graph in 10.13 s and 1.95 GB VRAM.
