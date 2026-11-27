# Cover Letter Template — IEEE Transactions Submission

> **Target Journal**: *IEEE Transactions on Automatic Control* (*IEEE TAC*)  
> *(Note: If submitting to IEEE TCNS or IEEE TBME instead, replace the journal name in the salutation, first paragraph, and `manuscript/main.tex` `\markboth` line.)*  
> **Instructions**: Replace every bracketed `[TODO(PERSONAL_INFO): ...]` field below, export or paste into PaperPlaza / ScholarOne submission comments, and upload alongside the compiled 14-page manuscript.

---

[TODO(PERSONAL_INFO): Date, e.g., November 27, 2026]

To the Editor-in-Chief and Editorial Board  
*IEEE Transactions on Automatic Control*

Dear Editor-in-Chief and Associate Editors,

We submit our manuscript entitled **"Resolvent-Guided Spatial Pinning Control of Ligand--Receptor Multi-Agent Tumor Microenvironments at Million-Cell Scale"** for consideration as a Regular Paper in *IEEE Transactions on Automatic Control*.

Reprogramming immunosuppressive solid tumor microenvironments (TMEs) via localized therapeutic perturbations naturally defines a large-scale directed multi-agent pinning control problem over $10^5\text{--}10^6$ spatially localized cells. Classical leader-selection algorithms optimizing the grounded Laplacian resolvent trace $\mathrm{Tr}(M(\mathcal{P})^{-1})$ or Fiedler algebraic connectivity either assume symmetric undirected couplings or require $\mathcal{O}(N^3)$ matrix inversions that fail far below tissue atlas scales. We resolve both limitations through **SPIC-MAS** (Spatial Pinning Control for Multi-Agent Ligand--Receptor Systems) and its coupled three-pathway Kronecker extension **Block-SPIC-MAS**. Its rigorous nonsingular $M$-matrix contraction analysis, entrywise weak submodularity guarantee, five-family perturbation bounds, and linear-edge-time GPU matrix-free oracle sit directly within the scope of *IEEE TAC*.

### Summary of Main Contributions
1. **Grounded directed $M$-matrix and Kronecker TME formulation (Proposition 1 & Theorem 4)**: Constructs directed paracrine operators $W_{\mathrm{LR}}$ from $38$ curated ligand--receptor (L--R) axes across $12$ real 10x Genomics Xenium cohorts ($N=3{,}713{,}745$ cells, $|E|=58{,}983{,}598$ directed edges), inducing strictly diagonally dominant nonsingular $M$-matrices $M(\mathcal{P})=(1+\eta)I_N - W_{\mathrm{LR}} + g D_{\mathcal{P}}$, positive-definite Perron-symmetrized Lyapunov operators $\mathcal{S}_{\Xi}(\mathcal{P}) \succ 0$, and $dN\times dN$ coupled Kronecker plants $M_{\mathrm{blk}}(\mathcal{P})$.
2. **Weighted $\ell_\infty$ contraction, exact $M$-matrix weak submodularity, and $d\times d$ Woodbury identity (Theorems 1, 2, & 4)**: Establishes global exponential contraction and finite $L_\infty$ input-to-state stability (ISS) using resolvent potential weights $v = M_\alpha(\mathcal{P})^{-1}\mathbf{1}$, proves entrywise $M$-matrix monotonicity and weak submodularity ratio $\alpha_s \ge \frac{\eta(1+\eta+g)}{(1+\eta)(\eta+g)} > 0$ for grounded trace reduction without relying on invalid asymmetric Löwner ordering, and derives a closed-form $d\times d$ block Woodbury gain update.
3. **Matrix-free GPU primal--adjoint Hutchinson--Jacobi oracle ($R=48$ probes)**: Achieves $0.50\% \pm 0.41\%$ trace error and exact $0.000\%$ ($<10^{-5}$) discrepancy vs.\ sparse `eigsh` across 80-step seeded LOBPCG evaluations, winning $10/10$ independent cancer cohorts over all $11$ comparators (including $18\,\mu\text{m}$-excluded `Out-Degree`, `CellChat`, and `Primal-Only SPIC` ablations) on both $\mu_{\mathrm{res}}$ ($0.8903 \to 1.0247$) and $\lambda_{\min}(\mathcal{S}_{\Xi})$ ($0.0784 \to 0.1341$; exact cohort Benjamini--Hochberg $q \le 9.77\times 10^{-4}$), cutting control energy $3.23\times$ vs.\ tumor-core seeding at $10\%$ budget, and enriching $25.32\%$ of $2\%$ pins on stromal CAFs without cell-type labels.
4. **Five-family robustness and million-cell connected scaling**: Retains $97.95\%$ SPD stability under $\pm 30\%$ edge uncertainty, $99.72\%$ under $40\%$ row-renormalized link dropout, $95.05\%$ under $50\%$ actuator loss, and $95.93\%$ under $20\,\mu\text{m}$ spatial jitter, while scaling sub-linearly ($N^{0.92}$ scalar, $N^{0.87}$ 3-channel) across a spatially stitched connected $1{,}000{,}000$-cell graph ($15{,}995{,}290$ edges, $3{,}975$ cross-seam links) in $10.128\text{ s}$ / $1.95\text{ GB}$ VRAM ($11.846\text{ s}$ / $3.12\text{ GB}$ 3-channel) on an A100 GPU.

### Originality Statement
This manuscript is original, has not been published previously, and is not under concurrent consideration for publication elsewhere. All proofs, GPU implementations, figures, and Xenium benchmark archives are self-contained and original to this submission.

### Reproducibility & Conflict of Interest
Complete Python/PyTorch solver code, Google Colab A100 reproduction notebooks, figure/table generators, and verified experimental result archives are publicly released under the MIT license at `https://github.com/dashitongzhi/SPIC-MAS`. The authors declare no competing financial or non-financial interests.

Thank you for your time and consideration.

Sincerely,

**[TODO(PERSONAL_INFO): Corresponding Author Full Name]**  
[TODO(PERSONAL_INFO): Title, Department / School, University / Institution]  
[TODO(PERSONAL_INFO): City, Postal Code, Country]  
E-mail: `[TODO(PERSONAL_INFO): author@institution.edu]`  
ORCID: `[TODO(PERSONAL_INFO): 0000-0000-0000-0000]`
