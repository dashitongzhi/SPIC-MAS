"""Spatial Multi-Agent Ligand-Receptor Pinning Control (SPIC-MAS) with GPU Hutchinson Resolvent Solver."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch


# Curated Tumor Microenvironment Ligand -> Receptor interaction pairs (subsetted dynamically to panel genes)
TME_LR_PAIRS: List[Tuple[str, str, float]] = [
    ("CXCL12", "CXCR4", 1.2),     # CAF -> T-cell / tumor exclusion axis
    ("CD274", "PDCD1", 1.5),      # Tumor/TAM PD-L1 -> T-cell PD-1 exhaustion
    ("PDCD1LG2", "PDCD1", 1.3),   # TAM/DC PD-L2 -> PD-1
    ("CD80", "CTLA4", 1.2),       # APC/TAM -> Treg/T-cell checkpoint
    ("CD86", "CTLA4", 1.2),
    ("CCL5", "CCR5", 1.0),        # Immune recruitment / TAM polarization
    ("CCL2", "CCR2", 1.1),        # Monocyte/TAM recruitment
    ("TGFB1", "TGFBR2", 1.3),     # CAF/Treg immunosuppression
    ("VEGFA", "KDR", 1.1),        # Tumor -> Endothelial angiogenesis
    ("SPP1", "CD44", 1.2),        # Macrophage -> Tumor invasion
    ("JAG1", "NOTCH1", 1.0),      # Stromal/Tumor Notch signaling
    ("LGALS9", "HAVCR2", 1.2),    # Galectin-9 -> TIM-3 exhaustion
    ("COL1A1", "ITGB1", 0.9),     # ECM/CAF adhesion signaling
    ("FN1", "ITGB1", 0.9),
    ("HGF", "MET", 1.1),
    ("IL10", "IL10RA", 1.1),
    ("CSF1", "CSF1R", 1.2),       # Tumor -> TAM survival axis
    ("HLA-E", "KLRC1", 1.0),
    ("MIF", "CD74", 1.0),
    ("CXCL9", "CXCR3", 1.0),
    ("CXCL10", "CXCR3", 1.0),
    # Extended pan-cancer / CNS / epithelial-stromal L-R axes
    ("POSTN", "ITGB1", 1.0),
    ("COL1A1", "CD44", 1.0),
    ("FN1", "CD44", 1.0),
    ("PDGFB", "PDGFRB", 1.1),
    ("PDGFA", "PDGFRA", 1.1),
    ("EGF", "EGFR", 1.1),
    ("AREG", "EGFR", 1.0),
    ("DLL4", "NOTCH1", 1.0),
    ("TNFSF10", "TNFRSF10B", 1.0),
    ("CXCL13", "CXCR5", 1.0),
    ("IL6", "IL6R", 1.1),
    ("VEGFA", "FLT1", 1.0),
    ("CX3CL1", "CX3CR1", 1.0),
    ("THBS1", "CD47", 1.1),
    ("CD47", "SIRPA", 1.2),
    ("FGF2", "FGFR1", 1.0),
    ("PTN", "PTPRZ1", 1.1),
]

CELLTYPE_MARKERS: Dict[str, List[str]] = {
    "Tumor_Epithelial": ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19", "ERBB2", "CDH1", "MUC1", "TACSTD2", "CEACAM6"],
    "CD8_T": ["CD3D", "CD3E", "CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "NKG7"],
    "CD4_Treg": ["CD4", "IL7R", "FOXP3", "CTLA4", "TIGIT", "CCR7"],
    "TAM_Myeloid": ["CD68", "CD163", "MRC1", "CSF1R", "C1QA", "C1QB", "SPP1", "LYZ", "FCGR3A", "ITGAM"],
    "CAF_Stromal": ["ACTA2", "FAP", "COL1A1", "COL1A2", "FN1", "POSTN", "PDGFRB", "DCN", "LUM"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "CLDN5", "CDH5"],
    "B_Plasma": ["MS4A1", "CD79A", "CD79B", "MZB1", "SDC1", "JCHAIN"],
}

PRO_IMMUNE_GENES = ["CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "NKG7", "IFNG", "CXCL9", "CXCL10", "IL7R", "CD3D", "CD3E"]
SUPPRESSIVE_INVASION_GENES = [
    "FOXP3", "CTLA4", "PDCD1", "LAG3", "HAVCR2", "TIGIT", "CD274",
    "TGFB1", "FAP", "COL1A1", "POSTN", "SPP1", "CD163", "MRC1", "VEGFA", "EPCAM", "KRT19",
]


def get_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def enable_a100_tf32() -> None:
    """Enable TF32 Tensor Cores and high matmul precision on Ampere+ GPUs (no-op on CPU)."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


enable_a100_tf32()


def annotate_tme_agents(
    X_log: np.ndarray,
    gene_names: List[str],
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Classify spatial cells into TME agent roles and compute continuous immunosuppressive/invasion state x0 in [-1, 1]."""
    gmap = {g.upper(): i for i, g in enumerate(gene_names)}
    n_cells = X_log.shape[0]
    role_names = list(CELLTYPE_MARKERS.keys())
    scores = np.zeros((n_cells, len(role_names)), dtype=np.float32)

    # Z-score per marker globally to avoid high-count gene bias
    X_z_cache: Dict[int, np.ndarray] = {}
    for r_idx, r_name in enumerate(role_names):
        cols = [gmap[g.upper()] for g in CELLTYPE_MARKERS[r_name] if g.upper() in gmap]
        if not cols:
            continue
        acc = np.zeros(n_cells, dtype=np.float32)
        for ci in cols:
            if ci not in X_z_cache:
                col = X_log[:, ci].astype(np.float32)
                std = float(np.std(col)) + 1e-5
                X_z_cache[ci] = (col - float(np.mean(col))) / std
            acc += X_z_cache[ci]
        scores[:, r_idx] = acc / float(len(cols))

    role_idx = np.argmax(scores, axis=1)

    # Continuous TME pathological state x0: positive = immunosuppressive/pro-tumor; negative = anti-tumor immune active
    sup_cols = [gmap[g.upper()] for g in SUPPRESSIVE_INVASION_GENES if g.upper() in gmap]
    pro_cols = [gmap[g.upper()] for g in PRO_IMMUNE_GENES if g.upper() in gmap]
    sup_score = np.zeros(n_cells, dtype=np.float32)
    pro_score = np.zeros(n_cells, dtype=np.float32)
    for ci in sup_cols:
        col = X_log[:, ci].astype(np.float32)
        sup_score += (col - float(np.mean(col))) / (float(np.std(col)) + 1e-5)
    for ci in pro_cols:
        col = X_log[:, ci].astype(np.float32)
        pro_score += (col - float(np.mean(col))) / (float(np.std(col)) + 1e-5)
    if sup_cols:
        sup_score /= float(len(sup_cols))
    if pro_cols:
        pro_score /= float(len(pro_cols))
    raw_state = sup_score - pro_score
    raw_state = raw_state / (float(np.std(raw_state)) + 1e-5)
    x_state = np.tanh(0.65 * raw_state).astype(np.float32)
    return role_idx, role_names, x_state


def build_spatial_lr_operator(
    coords: np.ndarray,
    X_log: np.ndarray,
    gene_names: List[str],
    k_neighbors: int = 16,
    radius_um: float = 50.0,
    sigma_um: float = 20.0,
    lr_boost: float = 2.5,
    base_weight: float = 0.20,
) -> Tuple[sp.csr_matrix, sp.csr_matrix, Dict[str, object]]:
    """Build directed spatial Ligand-Receptor multi-agent coupling W_LR and undirected isotropic graph W_iso."""
    n = coords.shape[0]
    tree = cKDTree(coords)
    dists, nbrs = tree.query(coords, k=min(k_neighbors + 1, n), workers=-1)
    # Exclude self (col 0)
    dists = dists[:, 1:]
    nbrs = nbrs[:, 1:]

    rows = np.repeat(np.arange(n, dtype=np.int32), dists.shape[1])
    cols = nbrs.ravel().astype(np.int32)
    d_flat = dists.ravel().astype(np.float32)

    valid = (d_flat > 1e-6) & (d_flat <= radius_um)
    rows = rows[valid]
    cols = cols[valid]
    d_flat = d_flat[valid]

    k_phys = np.exp(-(d_flat ** 2) / (2.0 * (sigma_um ** 2))).astype(np.float32)

    # Directed edge rows (receiver i) <- cols (sender j): L(j) * R(i)
    gmap = {g.upper(): i for i, g in enumerate(gene_names)}
    active_pairs = []
    lr_signal = np.zeros(len(rows), dtype=np.float32)
    for lig, rec, pw in TME_LR_PAIRS:
        if lig.upper() in gmap and rec.upper() in gmap:
            li = gmap[lig.upper()]
            ri = gmap[rec.upper()]
            l_val = X_log[:, li].astype(np.float32)
            r_val = X_log[:, ri].astype(np.float32)
            l_max = float(np.percentile(l_val, 99)) + 1e-5
            r_max = float(np.percentile(r_val, 99)) + 1e-5
            l_norm = np.clip(l_val / l_max, 0.0, 1.5)
            r_norm = np.clip(r_val / r_max, 0.0, 1.5)
            lr_signal += np.float32(pw) * (l_norm[cols] * r_norm[rows])
            active_pairs.append((lig, rec))

    if len(active_pairs) > 0:
        lr_signal /= float(len(active_pairs))

    w_lr_raw = k_phys * (base_weight + lr_boost * lr_signal)
    W_iso_raw = sp.csr_matrix((k_phys, (rows, cols)), shape=(n, n), dtype=np.float32)
    W_lr_mat = sp.csr_matrix((w_lr_raw, (rows, cols)), shape=(n, n), dtype=np.float32)

    # Row-normalize into row-stochastic Markov communication operators
    def row_norm(M: sp.csr_matrix) -> sp.csr_matrix:
        rs = np.asarray(M.sum(axis=1)).ravel()
        inv = np.where(rs > 1e-8, 1.0 / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
        return sp.diags(inv) @ M

    W_lr_norm = row_norm(W_lr_mat)
    W_iso_norm = row_norm(W_iso_raw)
    info = {
        "n_cells": int(n),
        "n_edges": int(len(rows)),
        "mean_degree": float(len(rows) / max(1, n)),
        "n_active_lr_pairs": int(len(active_pairs)),
        "active_lr_pairs": [f"{l}->{r}" for l, r in active_pairs],
    }
    return W_lr_norm, W_iso_norm, info


def _solve_sparse_gpu(
    M_csr_t: torch.Tensor,
    rhs: torch.Tensor,
    n_jacobi: int = 28,
    diag_M: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast matrix-free damped Jacobi/Richardson solver for strictly diagonally dominant M-matrix M x = rhs on GPU."""
    # Since L_LR = I - W_LR has diag 1 and off-diag sum <= 1, M = (1 + eta)*I + g*D_p - W_LR is an M-matrix!
    # Jacobi splitting M = D - N satisfies rho(D^{-1} N) <= 1 / (1 + eta + g*d_i) < 1, converging geometrically!
    if diag_M is None:
        diag_M = torch.ones((M_csr_t.shape[0], 1), dtype=rhs.dtype, device=rhs.device)
    else:
        diag_M = diag_M.unsqueeze(1)
    # Pre-split N = diag_M * I - M, wait: easier to run damped residual step x <- x + omega * (rhs - M @ x) / diag_M
    x = rhs / diag_M
    for _ in range(n_jacobi):
        res = rhs - torch.sparse.mm(M_csr_t, x)
        x = x + 0.90 * (res / diag_M)
    return x


def scipy_to_torch_csr(M: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    M_csr = M if sp.isspmatrix_csr(M) else M.tocsr()
    if not M_csr.has_canonical_format:
        M_csr = M_csr.copy()
        M_csr.sum_duplicates()
    if not M_csr.has_sorted_indices:
        M_csr.sort_indices()
    crow = torch.tensor(M_csr.indptr, dtype=torch.int64, device=device)
    col = torch.tensor(M_csr.indices, dtype=torch.int64, device=device)
    val = torch.tensor(M_csr.data, dtype=torch.float32, device=device)
    return torch.sparse_csr_tensor(crow, col, val, size=M_csr.shape, check_invariants=False)


def _compute_xi_sym_operator(
    W_lr: sp.csr_matrix,
    W_t: torch.Tensor,
    WT_t: torch.Tensor,
    eta: float,
    device: torch.device,
    n_jacobi: int = 80,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Perron-resolvent Lyapunov weights xi = u0 / v0 and normalized SPD off-diagonal S_xi_off."""
    n = W_lr.shape[0]
    with torch.no_grad():
        ones = torch.ones((n, 1), dtype=torch.float32, device=device)
        d0 = 1.0 + eta
        v = ones / d0
        u = ones / d0
        for _ in range(n_jacobi):
            v = torch.clamp(v + 0.90 * ((ones - (d0 * v - torch.sparse.mm(W_t, v))) / d0), min=1e-4)
            u = torch.clamp(u + 0.90 * ((ones - (d0 * u - torch.sparse.mm(WT_t, u))) / d0), min=1e-4)
        v_1d = v.squeeze(1)
        u_1d = u.squeeze(1)
        xi = torch.clamp(u_1d / v_1d, min=1e-4, max=1e4)
        s_xi = torch.sqrt(xi).cpu().numpy().astype(np.float32)
        inv_s_xi = (1.0 / np.maximum(s_xi, 1e-4)).astype(np.float32)
        v_unit = v_1d / (torch.linalg.norm(v_1d) + 1e-8)

    W_scaled = (sp.diags(s_xi, format="csr") @ W_lr @ sp.diags(inv_s_xi, format="csr")).tocsr()
    S_xi_off = (0.5 * (W_scaled + W_scaled.T)).tocsr()
    S_xi_off_t = scipy_to_torch_csr(S_xi_off, device)
    return xi, v_unit, S_xi_off_t


def build_gpu_graph_cache(
    W_lr: sp.csr_matrix,
    eta: float = 0.08,
    device: Optional[str] = None,
    eval_seed: int = 2026,
    n_eval_probes: int = 64,
) -> Dict[str, torch.Tensor]:
    """Pre-upload sparse graph operators, Lyapunov symmetrizer, & held-out probes once per cohort."""
    dev = get_device(device)
    n = W_lr.shape[0]
    W_t = scipy_to_torch_csr(W_lr, dev)
    WT_t = scipy_to_torch_csr(W_lr.T.tocsr(), dev)
    M_base = ((1.0 + eta) * sp.eye(n, dtype=np.float32, format="csr") - W_lr).tocsr()
    M_t = scipy_to_torch_csr(M_base, dev)
    MT_t = scipy_to_torch_csr(M_base.T.tocsr(), dev)
    W_sym = (0.5 * (W_lr + W_lr.T)).tocsr()
    W_sym_t = scipy_to_torch_csr(W_sym, dev)
    M_sym_base = ((1.0 + eta) * sp.eye(n, dtype=np.float32, format="csr") - W_sym).tocsr()
    M_sym_t = scipy_to_torch_csr(M_sym_base, dev)
    deg_sym = np.asarray(W_sym.sum(axis=1)).ravel().astype(np.float32)
    L_sym = sp.diags(deg_sym, format="csr") - W_sym
    L_sym_t = scipy_to_torch_csr(L_sym, dev)
    xi, v0_unit, S_xi_off_t = _compute_xi_sym_operator(W_lr, W_t, WT_t, eta=eta, device=dev)

    rng_eval = np.random.default_rng(eval_seed)
    Z_eval_t = torch.tensor(rng_eval.choice([-1.0, 1.0], size=(n, n_eval_probes)).astype(np.float32), device=dev)
    return {
        "W_t": W_t,
        "WT_t": WT_t,
        "M_t": M_t,
        "MT_t": MT_t,
        "W_sym_t": W_sym_t,
        "M_sym_t": M_sym_t,
        "L_sym_t": L_sym_t,
        "deg_sym": torch.tensor(deg_sym, dtype=torch.float32, device=dev),
        "max_row_sum_W": torch.tensor(float(np.asarray(W_lr.sum(axis=1)).ravel().max()) if n > 0 else 0.0, device=dev),
        "xi": xi,
        "v0_unit": v0_unit,
        "S_xi_off_t": S_xi_off_t,
        "Z_eval_t": Z_eval_t,
    }


def compute_exact_resolvent_trace(
    W: sp.csr_matrix,
    pinned_idx: np.ndarray,
    pin_gain: float = 2.5,
    eta: float = 0.08,
) -> float:
    """Exact Tr(M(P)^{-1}) for small verification graphs (smoke tests)."""
    n = W.shape[0]
    L = (1.0 + eta) * sp.eye(n, format="csc") - W.tocsc()
    if len(pinned_idx) > 0:
        d = np.zeros(n, dtype=np.float64)
        d[pinned_idx] = pin_gain
        L = L + sp.diags(d, format="csc")
    inv_M = spla.inv(L)
    return float(inv_M.diagonal().sum())


def select_pins_spic_mas(
    W_lr: sp.csr_matrix,
    coords: np.ndarray,
    budget_k: int,
    pin_gain: float = 2.5,
    eta: float = 0.08,
    n_probes: int = 48,
    n_rounds: int = 10,
    exclusion_radius_um: float = 18.0,
    seed: int = 42,
    use_adjoint: bool = True,
    symmetrize_operator: bool = False,
    device: Optional[str] = None,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Select optimal spatial pinning set P via batch-greedy Sherman-Morrison Hutchinson resolvent estimator on GPU."""
    dev = get_device(device)
    n = W_lr.shape[0]
    budget_k = min(int(budget_k), n)
    if budget_k <= 0:
        return np.array([], dtype=np.int64), {"resolvent_trace": []}

    rng = np.random.default_rng(seed)
    Z_np = rng.choice([-1.0, 1.0], size=(n, n_probes)).astype(np.float32)
    Z_t = torch.tensor(Z_np, device=dev)

    if symmetrize_operator:
        if gpu_cache is not None and "M_sym_t" in gpu_cache:
            M_t = gpu_cache["M_sym_t"]
            MT_t = M_t
        else:
            W_sym = (0.5 * (W_lr + W_lr.T)).tocsr()
            M_sym = ((1.0 + eta) * sp.eye(n, dtype=np.float32, format="csr") - W_sym).tocsr()
            M_t = scipy_to_torch_csr(M_sym, dev)
            MT_t = M_t
    elif gpu_cache is not None and "M_t" in gpu_cache and "MT_t" in gpu_cache:
        M_t = gpu_cache["M_t"]
        MT_t = gpu_cache["MT_t"]
    else:
        M_base = ((1.0 + eta) * sp.eye(n, dtype=np.float32, format="csr") - W_lr).tocsr()
        M_base_T = M_base.T.tocsr()
        M_t = scipy_to_torch_csr(M_base, dev)
        MT_t = scipy_to_torch_csr(M_base_T, dev)

    pinned_mask = np.zeros(n, dtype=bool)
    selected_order: List[int] = []
    trace_hist: List[float] = []

    tree = cKDTree(coords) if exclusion_radius_um > 0 else None
    pin_vec = torch.zeros(n, dtype=torch.float32, device=dev)

    rounds = min(n_rounds, budget_k)
    per_round = max(1, int(np.ceil(budget_k / rounds)))

    def apply_M(x: torch.Tensor, transposed: bool = False) -> torch.Tensor:
        mat = MT_t if transposed else M_t
        return torch.sparse.mm(mat, x) + (pin_gain * pin_vec).unsqueeze(1) * x

    def solve_M(rhs: torch.Tensor, transposed: bool = False, iters: int = 30) -> torch.Tensor:
        diag = (1.0 + eta) + pin_gain * pin_vec
        d_col = diag.unsqueeze(1)
        x = rhs / d_col
        for _ in range(iters):
            res = rhs - apply_M(x, transposed=transposed)
            x = x + 0.90 * (res / d_col)
        return x

    with torch.no_grad():
        for _ in range(rounds):
            rem = budget_k - len(selected_order)
            if rem <= 0:
                break
            take_k = min(per_round, rem)

            Y = solve_M(Z_t, transposed=False, iters=30)
            d_inv = torch.clamp(torch.mean(Z_t * Y, dim=1), min=1e-4)
            if symmetrize_operator:
                Yt = Y
                d_m2 = torch.clamp(torch.mean(Y * Yt, dim=1), min=1e-6)
            elif use_adjoint:
                Yt = solve_M(Z_t, transposed=True, iters=30)
                d_m2 = torch.clamp(torch.mean(Y * Yt, dim=1), min=1e-6)
            else:
                # Primal-only ablation: ignores directed adjoint sensitivity M^{-T}
                d_m2 = torch.clamp(d_inv * d_inv, min=1e-6)
            gain = (pin_gain * d_m2) / (1.0 + pin_gain * d_inv)
            tr_est = float(torch.sum(d_inv).cpu().item())
            trace_hist.append(tr_est)

            gain_np = gain.cpu().numpy()
            gain_np[pinned_mask] = -1e18
            cand_order = np.argsort(gain_np)[::-1]

            picked_this_round = []
            suppressed = pinned_mask.copy()
            for idx in cand_order:
                if suppressed[idx]:
                    continue
                picked_this_round.append(int(idx))
                pinned_mask[idx] = True
                suppressed[idx] = True
                if tree is not None and exclusion_radius_um > 0 and len(picked_this_round) < take_k:
                    nbr_supp = tree.query_ball_point(coords[idx], r=exclusion_radius_um)
                    suppressed[nbr_supp] = True
                if len(picked_this_round) >= take_k:
                    break

            if len(picked_this_round) < take_k:
                for idx in cand_order:
                    if not pinned_mask[idx]:
                        picked_this_round.append(int(idx))
                        pinned_mask[idx] = True
                        if len(picked_this_round) >= take_k:
                            break

            selected_order.extend(picked_this_round)
            pin_vec[picked_this_round] = 1.0

        Y_fin = solve_M(Z_t, transposed=False, iters=32)
        tr_fin = float(torch.sum(torch.mean(Z_t * Y_fin, dim=1)).cpu().item())
        trace_hist.append(tr_fin)

    return np.array(selected_order[:budget_k], dtype=np.int64), {"resolvent_trace": trace_hist}


def evaluate_grounded_resolvent_metrics(
    W_lr: sp.csr_matrix,
    pinned_idx: np.ndarray,
    pin_gain: float = 2.5,
    eta: float = 0.08,
    n_eval_probes: int = 64,
    n_jacobi: int = 60,
    n_lobpcg: int = 80,
    eval_seed: int = 2026,
    compute_lobpcg: bool = True,
    device: Optional[str] = None,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Evaluate held-out normalized resolvent trace, harmonic resolvent margin, steady gain, & SPD Xi-Lyapunov lambda_min."""
    dev = get_device(device)
    n = W_lr.shape[0]
    pin_vec = torch.zeros(n, dtype=torch.float32, device=dev)
    if len(pinned_idx) > 0:
        pin_vec[pinned_idx] = 1.0

    if gpu_cache is not None and "M_t" in gpu_cache:
        M_t = gpu_cache["M_t"]
        W_t = gpu_cache["W_t"]
        WT_t = gpu_cache["WT_t"]
    else:
        W_t = scipy_to_torch_csr(W_lr, dev)
        WT_t = scipy_to_torch_csr(W_lr.T.tocsr(), dev)
        M_base = ((1.0 + eta) * sp.eye(n, dtype=np.float32, format="csr") - W_lr).tocsr()
        M_t = scipy_to_torch_csr(M_base, dev)

    if gpu_cache is not None and "Z_eval_t" in gpu_cache and gpu_cache["Z_eval_t"].shape[1] == n_eval_probes:
        Z_eval = gpu_cache["Z_eval_t"]
    else:
        rng_ev = np.random.default_rng(eval_seed)
        Z_eval = torch.tensor(rng_ev.choice([-1.0, 1.0], size=(n, n_eval_probes)).astype(np.float32), device=dev)

    diag_p = (1.0 + eta) + pin_gain * pin_vec
    d_col = diag_p.unsqueeze(1)
    with torch.no_grad():
        # 1. Held-out Hutchinson resolvent trace Tr(M(P)^{-1}) / N & harmonic resolvent margin
        Y = Z_eval / d_col
        for _ in range(n_jacobi):
            res = Z_eval - (torch.sparse.mm(M_t, Y) + pin_gain * pin_vec.unsqueeze(1) * Y)
            Y = Y + 0.90 * (res / d_col)
        tr_per_cell = float(torch.mean(torch.sum(Z_eval * Y, dim=1) / float(n_eval_probes)).cpu().item())
        tr_per_cell = max(tr_per_cell, 1e-6)
        harm_margin = 1.0 / tr_per_cell

        # 2. Deterministic steady-state disturbance gain M(P)^{-1} 1
        ones = torch.ones((n, 1), dtype=torch.float32, device=dev)
        v_ss = ones / d_col
        for _ in range(n_jacobi + 10):
            res_v = ones - (torch.sparse.mm(M_t, v_ss) + pin_gain * pin_vec.unsqueeze(1) * v_ss)
            v_ss = torch.clamp(v_ss + 0.90 * (res_v / d_col), min=1e-6)
        steady_l1_mean = float(v_ss.mean().cpu().item())
        steady_linf = float(v_ss.max().cpu().item())

        # 3. Seeded preconditioned LOBPCG on strictly SPD Perron-symmetrized Lyapunov operator S_xi(P)
        lam_min_xi = np.nan
        if compute_lobpcg and n > 3:
            if gpu_cache is not None and "S_xi_off_t" in gpu_cache and "v0_unit" in gpu_cache:
                S_off_t = gpu_cache["S_xi_off_t"]
                v0_unit = gpu_cache["v0_unit"]
            else:
                _, v0_unit, S_off_t = _compute_xi_sym_operator(W_lr, W_t, WT_t, eta=eta, device=dev)

            gen = torch.Generator(device=dev)
            gen.manual_seed(eval_seed)
            x = v0_unit.clone()
            x = x / (torch.linalg.norm(x) + 1e-8)
            p = torch.randn(n, generator=gen, dtype=torch.float32, device=dev)
            p = p - torch.dot(x, p) * x
            p = p / (torch.linalg.norm(p) + 1e-8)
            inv_d = 1.0 / torch.clamp(diag_p, min=1e-4)

            for _ in range(n_lobpcg):
                sx = diag_p * x - torch.sparse.mm(S_off_t, x.unsqueeze(1)).squeeze(1)
                rq = torch.dot(x, sx)
                w = inv_d * (sx - rq * x)
                Q_cols: List[torch.Tensor] = []
                for b in (x, w, p):
                    q = b.clone()
                    for prev in Q_cols:
                        q = q - torch.dot(prev, q) * prev
                    qn = torch.linalg.norm(q)
                    if qn > 1e-7:
                        Q_cols.append(q / qn)
                if len(Q_cols) == 1:
                    break
                Q = torch.stack(Q_cols, dim=1)
                SQ = diag_p.unsqueeze(1) * Q - torch.sparse.mm(S_off_t, Q)
                H = 0.5 * (Q.t() @ SQ + (Q.t() @ SQ).t())
                _, evecs = torch.linalg.eigh(H)
                c = evecs[:, 0]
                x_new = Q @ c
                p_new = torch.zeros_like(x)
                for idx_c in range(1, len(Q_cols)):
                    p_new = p_new + c[idx_c] * Q_cols[idx_c]
                x = x_new / (torch.linalg.norm(x_new) + 1e-8)
                pn = torch.linalg.norm(p_new)
                p = p_new / pn if pn > 1e-7 else torch.zeros_like(x)

            sx_fin = diag_p * x - torch.sparse.mm(S_off_t, x.unsqueeze(1)).squeeze(1)
            lam_min_xi = float(max(0.0, torch.dot(x, sx_fin).cpu().item()))

    return {
        "resolvent_trace_per_cell": tr_per_cell,
        "harmonic_resolvent_margin": harm_margin,
        "steady_gain_l1_mean": steady_l1_mean,
        "steady_gain_linf": steady_linf,
        "lambda_min_xi": float(lam_min_xi),
    }


def simulate_pinned_tme_dynamics(
    W_lr: sp.csr_matrix,
    x0: np.ndarray,
    pinned_idx: np.ndarray,
    x_ref: float = -0.0732,
    alpha: float = 0.35,
    pin_gain: float = 2.5,
    steps: int = 35,
    device: Optional[str] = None,
    beta: float = 1.0,
    eta: float = 0.08,
    compute_lobpcg: bool = True,
    eval_seed: int = 2026,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, object]:
    """Simulate nonlinear pinned multi-agent TME dynamics and measure resolvent margin, SPD lambda_min_xi, reprog %, & energy."""
    dev = get_device(device)
    n = W_lr.shape[0]
    W_t = gpu_cache["W_t"] if (gpu_cache is not None and "W_t" in gpu_cache) else scipy_to_torch_csr(W_lr, dev)
    x = torch.tensor(x0, dtype=torch.float32, device=dev)
    x_ref_t = torch.full((n,), float(x_ref), dtype=torch.float32, device=dev)
    pin_vec = torch.zeros(n, dtype=torch.float32, device=dev)
    if len(pinned_idx) > 0:
        pin_vec[pinned_idx] = 1.0

    dt = 0.25
    energy_acc_t = torch.zeros((), dtype=torch.float32, device=dev)
    traj_mean_t = torch.empty(steps + 1, dtype=torch.float32, device=dev)
    traj_sup_t = torch.empty(steps + 1, dtype=torch.float32, device=dev)

    with torch.no_grad():
        traj_mean_t[0] = x.mean()
        traj_sup_t[0] = (x > 0.0).float().mean()
        for step_idx in range(steps):
            wx = torch.sparse.mm(W_t, torch.tanh(beta * x).unsqueeze(1)).squeeze(1)
            u_pin = pin_gain * pin_vec * (x_ref_t - x)
            dx = alpha * (wx - (1.0 + eta) * x) + u_pin
            x = torch.clamp(x + dt * dx, -1.5, 1.5)
            energy_acc_t = energy_acc_t + dt * torch.sum(u_pin * u_pin)
            traj_mean_t[step_idx + 1] = x.mean()
            traj_sup_t[step_idx + 1] = (x > 0.0).float().mean()

    energy_acc = float(energy_acc_t.cpu().item())
    trajectory_mean = traj_mean_t.cpu().tolist()
    suppress_frac_traj = traj_sup_t.cpu().tolist()

    res_met = evaluate_grounded_resolvent_metrics(
        W_lr,
        pinned_idx,
        pin_gain=pin_gain,
        eta=eta,
        eval_seed=eval_seed,
        compute_lobpcg=compute_lobpcg,
        device=str(dev),
        gpu_cache=gpu_cache,
    )

    x_fin = x.cpu().numpy()
    init_sup = (x0 > 0.0)
    reprogrammed = float(np.mean(x_fin[init_sup] < 0.0)) if np.any(init_sup) else 0.0
    overall_antitumor = float(np.mean(x_fin < 0.0))
    return {
        "lambda_min": res_met["lambda_min_xi"],
        "lambda_min_xi": res_met["lambda_min_xi"],
        "resolvent_trace_per_cell": res_met["resolvent_trace_per_cell"],
        "harmonic_resolvent_margin": res_met["harmonic_resolvent_margin"],
        "steady_gain_l1_mean": res_met["steady_gain_l1_mean"],
        "steady_gain_linf": res_met["steady_gain_linf"],
        "reprogrammed_frac": reprogrammed,
        "antitumor_frac": overall_antitumor,
        "mean_state_final": float(np.mean(x_fin)),
        "control_energy": energy_acc / max(1, n),
        "trajectory_mean": trajectory_mean,
        "suppress_frac_traj": suppress_frac_traj,
        "x_final": x_fin,
    }


DEFAULT_K_PATH = np.array(
    [
        [0.45, 0.30, 0.25],
        [0.30, 0.45, 0.25],
        [0.25, 0.20, 0.55],
    ],
    dtype=np.float32,
)

MULTIPATHWAY_MARKERS: Dict[str, List[str]] = {
    "Tumor_Prolif_EMT": [
        "EPCAM", "MKI67", "TOP2A", "KRT8", "KRT18", "KRT19", "ERBB2", "CCND1", "EGFR", "CDH2",
    ],
    "Immune_Sup_Eff": [
        "FOXP3", "CTLA4", "PDCD1", "LAG3", "HAVCR2", "TIGIT", "CD274", "IL10", "TGFB1",
    ],
    "CAF_Stromal": [
        "ACTA2", "FAP", "COL1A1", "COL1A2", "FN1", "POSTN", "PDGFRB", "LUM", "DCN",
    ],
}


def compute_contraction_certificate(
    W_lr: sp.csr_matrix,
    pinned_idx: np.ndarray,
    alpha: float = 0.35,
    beta: float = 1.0,
    pin_gain: float = 2.5,
    eta: float = 0.08,
    n_jacobi: int = 40,
    device: Optional[str] = None,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Compute exact weighted/unweighted l_inf matrix-measure contraction bounds (Theorem 1)."""
    dev = get_device(device)
    n = W_lr.shape[0]
    if gpu_cache is not None and "max_row_sum_W" in gpu_cache:
        max_row_sum = float(gpu_cache["max_row_sum_W"].cpu().item())
    else:
        row_sums = np.asarray(W_lr.sum(axis=1)).ravel()
        max_row_sum = float(np.max(row_sums)) if n > 0 else 0.0
    beta_critical = (1.0 + eta) / max(1e-8, max_row_sum)
    mu_inf_unweighted = float(alpha * (beta * max_row_sum - (1.0 + eta)))

    W_t = gpu_cache["W_t"] if (gpu_cache is not None and "W_t" in gpu_cache) else scipy_to_torch_csr(W_lr, dev)
    pin_vec = torch.zeros(n, dtype=torch.float32, device=dev)
    if len(pinned_idx) > 0:
        pin_vec[pinned_idx] = 1.0

    with torch.no_grad():
        ones = torch.ones(n, dtype=torch.float32, device=dev)
        # Solve [(1 + eta) I - W_lr + (g/alpha) D_P] v = 1 via damped Jacobi (exact positive Perron-resolvent weights)
        g_norm = pin_gain / max(1e-8, alpha)
        diag_pinned = (1.0 + eta) + g_norm * pin_vec
        v = ones / diag_pinned
        for _ in range(n_jacobi):
            wv = torch.sparse.mm(W_t, v.unsqueeze(1)).squeeze(1)
            res = ones - (diag_pinned * v - wv)
            v = torch.clamp(v + 0.90 * (res / diag_pinned), min=1e-4)

        diag_unpinned = torch.full((n,), 1.0 + eta, dtype=torch.float32, device=dev)
        v_unp = ones / diag_unpinned
        for _ in range(n_jacobi):
            wv_u = torch.sparse.mm(W_t, v_unp.unsqueeze(1)).squeeze(1)
            res_u = ones - (diag_unpinned * v_unp - wv_u)
            v_unp = torch.clamp(v_unp + 0.90 * (res_u / diag_unpinned), min=1e-4)

        wv_fin = torch.sparse.mm(W_t, v.unsqueeze(1)).squeeze(1)
        row_meas = (alpha * beta * wv_fin - (alpha * (1.0 + eta) + pin_gain * pin_vec) * v) / v
        mu_inf_weighted = float(torch.max(row_meas).cpu().item())
        mean_row_meas = float(torch.mean(row_meas).cpu().item())
        v_min = float(torch.min(v).cpu().item())
        v_max = float(torch.max(v).cpu().item())
        v_mean = float(torch.mean(v).cpu().item())
        v_unp_mean = float(torch.mean(v_unp).cpu().item())

    return {
        "max_row_sum_W": max_row_sum,
        "beta_critical": float(beta_critical),
        "mu_inf_unweighted": mu_inf_unweighted,
        "mu_inf_weighted": mu_inf_weighted,
        "mean_row_measure_weighted": mean_row_meas,
        "iss_gain_weighted": float(1.0 / max(1e-8, -mu_inf_weighted)) if mu_inf_weighted < 0.0 else float("inf"),
        "v_min": v_min,
        "v_max": v_max,
        "v_mean": v_mean,
        "v_unpinned_mean": v_unp_mean,
        "resolvent_v_l1_reduction": float((v_unp_mean - v_mean) / max(1e-8, v_unp_mean)),
    }


def annotate_multipathway_state(
    X_log: np.ndarray,
    gene_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Extract d=3 coupled TME biological module states in [-1, 1]^3 per cell."""
    gmap = {g.upper(): i for i, g in enumerate(gene_names)}
    n_cells = X_log.shape[0]
    channels = ["Tumor_Prolif_EMT", "Immune_Suppression", "CAF_Stromal_Remodel"]
    out = np.zeros((n_cells, 3), dtype=np.float32)

    def _zmean(genes: List[str]) -> np.ndarray:
        cols = [gmap[g.upper()] for g in genes if g.upper() in gmap]
        if not cols:
            return np.zeros(n_cells, dtype=np.float32)
        acc = np.zeros(n_cells, dtype=np.float32)
        for ci in cols:
            col = X_log[:, ci].astype(np.float32)
            acc += (col - float(np.mean(col))) / (float(np.std(col)) + 1e-5)
        return acc / float(len(cols))

    ch0_raw = _zmean(MULTIPATHWAY_MARKERS["Tumor_Prolif_EMT"])
    ch1_raw = _zmean(MULTIPATHWAY_MARKERS["Immune_Sup_Eff"]) - _zmean(PRO_IMMUNE_GENES)
    ch2_raw = _zmean(MULTIPATHWAY_MARKERS["CAF_Stromal"])

    for d_idx, raw in enumerate([ch0_raw, ch1_raw, ch2_raw]):
        std = float(np.std(raw))
        if std > 1e-6:
            out[:, d_idx] = np.tanh(0.65 * (raw / std)).astype(np.float32)
        else:
            out[:, d_idx] = 0.0
    return out, channels


def compute_exact_block_resolvent_trace(
    W: sp.csr_matrix,
    K_path: np.ndarray,
    pinned_idx: np.ndarray,
    pin_gain: float = 2.5,
    eta: float = 0.08,
) -> float:
    """Exact Tr(M_blk(P)^{-1}) for block M-matrix M_blk = (1+eta)I - W kron K + g(D_P kron I_d) on small graphs."""
    n = W.shape[0]
    d = K_path.shape[0]
    K_sp = sp.csc_matrix(K_path.astype(np.float64))
    M = (1.0 + eta) * sp.eye(n * d, format="csc") - sp.kron(W.tocsc(), K_sp, format="csc")
    if len(pinned_idx) > 0:
        pvec = np.zeros(n, dtype=np.float64)
        pvec[pinned_idx] = pin_gain
        M = M + sp.kron(sp.diags(pvec, format="csc"), sp.eye(d, format="csc"), format="csc")
    inv_M = spla.inv(M)
    return float(inv_M.diagonal().sum())


def select_pins_block_spic_mas(
    W_lr: sp.csr_matrix,
    coords: np.ndarray,
    K_path: np.ndarray,
    budget_k: int,
    pin_gain: float = 2.5,
    eta: float = 0.08,
    n_probes: int = 24,
    n_rounds: int = 10,
    exclusion_radius_um: float = 18.0,
    seed: int = 42,
    device: Optional[str] = None,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Select pinning set P for d-pathway Kronecker block M-matrix via matrix-free GPU Woodbury-Hutchinson (Theorem 4)."""
    dev = get_device(device)
    n = W_lr.shape[0]
    d = K_path.shape[0]
    budget_k = min(int(budget_k), n)
    if budget_k <= 0:
        return np.array([], dtype=np.int64), {"resolvent_trace": []}

    rng = np.random.default_rng(seed)
    Z_np = rng.choice([-1.0, 1.0], size=(n, d, n_probes)).astype(np.float32)
    Z_t = torch.tensor(Z_np, device=dev)  # (N, d, R)

    W_t = gpu_cache["W_t"] if (gpu_cache is not None and "W_t" in gpu_cache) else scipy_to_torch_csr(W_lr, dev)
    WT_t = gpu_cache["WT_t"] if (gpu_cache is not None and "WT_t" in gpu_cache) else scipy_to_torch_csr(W_lr.T.tocsr(), dev)
    K_t = torch.tensor(K_path, dtype=torch.float32, device=dev)       # (d, d)
    KT_t = K_t.t().contiguous()

    pinned_mask = np.zeros(n, dtype=bool)
    selected_order: List[int] = []
    trace_hist: List[float] = []

    tree = cKDTree(coords) if exclusion_radius_um > 0 else None
    pin_vec = torch.zeros(n, dtype=torch.float32, device=dev)

    rounds = min(n_rounds, budget_k)
    per_round = max(1, int(np.ceil(budget_k / rounds)))

    def apply_M_blk(X: torch.Tensor, transposed: bool = False) -> torch.Tensor:
        # X shape: (N, d, R). (W kron K) X = W @ (K @ X) along spatial and pathway modes
        k_mat = KT_t if transposed else K_t
        w_mat = WT_t if transposed else W_t
        KX = torch.einsum("ab,nbr->nar", k_mat, X).reshape(n, d * n_probes)
        WKX = torch.sparse.mm(w_mat, KX).reshape(n, d, n_probes)
        diag_scale = ((1.0 + eta) + pin_gain * pin_vec).view(n, 1, 1)
        return diag_scale * X - WKX

    def solve_M_blk(rhs: torch.Tensor, transposed: bool = False, iters: int = 28) -> torch.Tensor:
        d_col = ((1.0 + eta) + pin_gain * pin_vec).view(n, 1, 1)
        X = rhs / d_col
        for _ in range(iters):
            res = rhs - apply_M_blk(X, transposed=transposed)
            X = X + 0.90 * (res / d_col)
        return X

    inv_g_eye = (1.0 / max(1e-8, pin_gain)) * torch.eye(d, dtype=torch.float32, device=dev)
    reg_eye = 1e-4 * torch.eye(d, dtype=torch.float32, device=dev)

    with torch.no_grad():
        for _ in range(rounds):
            rem = budget_k - len(selected_order)
            if rem <= 0:
                break
            take_k = min(per_round, rem)

            Y = solve_M_blk(Z_t, transposed=False, iters=28)   # ~ M_blk^{-1} Z
            Yt = solve_M_blk(Z_t, transposed=True, iters=28)   # ~ M_blk^{-T} Z

            # Diagonal d x d block estimates: D1[i] ~ (M_blk^{-1})_{ii}, D2[i] ~ (M_blk^{-2})_{ii}
            D1 = torch.einsum("nar,nbr->nab", Y, Z_t) / float(n_probes)
            D2 = torch.einsum("nar,nbr->nab", Y, Yt) / float(n_probes)
            tr_est = float(torch.diagonal(D1, dim1=-2, dim2=-1).sum().cpu().item())
            trace_hist.append(tr_est)

            # Stabilize d x d block inverse in Woodbury gain: Tr((g^{-1}I + D1_sym)^{-1} D2)
            D1_sym = 0.5 * (D1 + D1.transpose(-1, -2))
            # Enforce non-negative diagonal floor for small-R probe noise immunity
            diag_idx = torch.arange(d, device=dev)
            D1_sym[:, diag_idx, diag_idx] = torch.clamp(D1_sym[:, diag_idx, diag_idx], min=1e-4)
            A_blk = inv_g_eye.unsqueeze(0) + D1_sym + reg_eye.unsqueeze(0)
            solved = torch.linalg.solve(A_blk, D2)
            gain = torch.diagonal(solved, dim1=-2, dim2=-1).sum(dim=-1)

            gain_np = gain.cpu().numpy()
            gain_np[pinned_mask] = -1e18
            cand_order = np.argsort(gain_np)[::-1]

            picked_this_round = []
            suppressed = pinned_mask.copy()
            for idx in cand_order:
                if suppressed[idx]:
                    continue
                picked_this_round.append(int(idx))
                pinned_mask[idx] = True
                suppressed[idx] = True
                if tree is not None and exclusion_radius_um > 0 and len(picked_this_round) < take_k:
                    nbr_supp = tree.query_ball_point(coords[idx], r=exclusion_radius_um)
                    suppressed[nbr_supp] = True
                if len(picked_this_round) >= take_k:
                    break

            if len(picked_this_round) < take_k:
                for idx in cand_order:
                    if not pinned_mask[idx]:
                        picked_this_round.append(int(idx))
                        pinned_mask[idx] = True
                        if len(picked_this_round) >= take_k:
                            break

            selected_order.extend(picked_this_round)
            pin_vec[picked_this_round] = 1.0

        Y_fin = solve_M_blk(Z_t, transposed=False, iters=30)
        D1_fin = torch.einsum("nar,nbr->nab", Y_fin, Z_t) / float(n_probes)
        tr_fin = float(torch.diagonal(D1_fin, dim1=-2, dim2=-1).sum().cpu().item())
        trace_hist.append(tr_fin)

    return np.array(selected_order[:budget_k], dtype=np.int64), {"resolvent_trace": trace_hist}


def simulate_multipathway_dynamics(
    W_lr: sp.csr_matrix,
    X3_0: np.ndarray,
    pinned_idx: np.ndarray,
    K_path: Optional[np.ndarray] = None,
    x_ref_vec: Optional[np.ndarray] = None,
    alpha: float = 0.35,
    beta: float = 1.0,
    eta: float = 0.08,
    pin_gain: float = 2.5,
    steps: int = 35,
    device: Optional[str] = None,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, object]:
    """Simulate 3-channel coupled nonlinear TME pinning dynamics dX/dt = alpha*(W*phi(X)*K^T - (1+eta)X) + g D_P (X_ref - X)."""
    dev = get_device(device)
    n, d = X3_0.shape
    if K_path is None:
        K_path = DEFAULT_K_PATH
    if x_ref_vec is None:
        x_ref_vec = np.full(d, -0.55, dtype=np.float32)

    W_t = gpu_cache["W_t"] if (gpu_cache is not None and "W_t" in gpu_cache) else scipy_to_torch_csr(W_lr, dev)
    KT_t = torch.tensor(K_path.T.copy(), dtype=torch.float32, device=dev)
    X = torch.tensor(X3_0, dtype=torch.float32, device=dev)
    X_ref_t = torch.tensor(x_ref_vec, dtype=torch.float32, device=dev).view(1, d).expand(n, d)
    pin_vec = torch.zeros(n, dtype=torch.float32, device=dev)
    if len(pinned_idx) > 0:
        pin_vec[pinned_idx] = 1.0

    dt = 0.25
    energy_acc_t = torch.zeros((), dtype=torch.float32, device=dev)
    traj_ch_means_t = torch.empty((steps + 1, d), dtype=torch.float32, device=dev)

    with torch.no_grad():
        traj_ch_means_t[0] = X.mean(dim=0)
        for step_idx in range(steps):
            phi_k = torch.tanh(beta * X) @ KT_t
            wkx = torch.sparse.mm(W_t, phi_k)
            u_pin = pin_gain * pin_vec.unsqueeze(1) * (X_ref_t - X)
            dX = alpha * (wkx - (1.0 + eta) * X) + u_pin
            X = torch.clamp(X + dt * dX, -1.5, 1.5)
            energy_acc_t = energy_acc_t + dt * torch.sum(u_pin * u_pin)
            traj_ch_means_t[step_idx + 1] = X.mean(dim=0)

    energy_acc = float(energy_acc_t.cpu().item())
    traj_ch_means = traj_ch_means_t.cpu().tolist()

    X_fin = X.cpu().numpy()
    reprog_per_ch = []
    for c_idx in range(d):
        sup = X3_0[:, c_idx] > 0.0
        reprog_per_ch.append(float(np.mean(X_fin[sup, c_idx] < 0.0)) if np.any(sup) else 0.0)
    sup_any = np.mean(X3_0, axis=1) > 0.0
    reprog_overall = float(np.mean(np.mean(X_fin[sup_any], axis=1) < 0.0)) if np.any(sup_any) else 0.0

    return {
        "reprog_tumor": reprog_per_ch[0] if d > 0 else 0.0,
        "reprog_immune": reprog_per_ch[1] if d > 1 else 0.0,
        "reprog_caf": reprog_per_ch[2] if d > 2 else 0.0,
        "reprog_joint": reprog_overall,
        "mean_state_norm_final": float(np.mean(np.linalg.norm(X_fin, axis=1))),
        "control_energy": energy_acc / max(1, n * d),
        "traj_ch_means": traj_ch_means,
        "X_final": X_fin,
    }


def perturb_lr_graph(
    W_lr: sp.csr_matrix,
    coords: np.ndarray,
    X_log: np.ndarray,
    gene_names: List[str],
    edge_drop_rate: float = 0.0,
    weight_noise_std: float = 0.0,
    uniform_weight_bound: float = 0.0,
    coord_jitter_um: float = 0.0,
    renormalize: bool = True,
    seed: int = 42,
) -> Tuple[sp.csr_matrix, float]:
    """Generate perturbed directed L-R graph (edge drop/noise or spatial jitter) and measure ||Delta W||_inf."""
    rng = np.random.default_rng(seed)
    n = W_lr.shape[0]
    if coord_jitter_um > 0.0:
        coords_p = coords + rng.normal(0.0, coord_jitter_um, size=coords.shape).astype(np.float32)
        W_pert, _, _ = build_spatial_lr_operator(coords_p, X_log, gene_names)
    else:
        W_coo = W_lr.tocoo()
        if edge_drop_rate > 0.0:
            keep = rng.random(W_coo.nnz) >= edge_drop_rate
            rows = W_coo.row[keep]
            cols = W_coo.col[keep]
            vals = W_coo.data[keep].astype(np.float32, copy=True)
        else:
            rows = W_coo.row
            cols = W_coo.col
            vals = W_coo.data.astype(np.float32, copy=True)
        if uniform_weight_bound > 0.0 and len(vals) > 0:
            u_noise = rng.uniform(-uniform_weight_bound, uniform_weight_bound, size=len(vals)).astype(np.float32)
            vals = vals * np.clip(1.0 + u_noise, 0.05, 3.0)
        elif weight_noise_std > 0.0 and len(vals) > 0:
            noise = rng.normal(0.0, weight_noise_std, size=len(vals)).astype(np.float32)
            vals = vals * np.clip(1.0 + noise, 0.05, 3.0)
        W_raw = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
        if renormalize:
            rs = np.asarray(W_raw.sum(axis=1)).ravel()
            inv = np.where(rs > 1e-8, 1.0 / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
            W_pert = sp.diags(inv) @ W_raw
        else:
            W_pert = W_raw

    diff = (W_pert - W_lr).tocsr()
    diff_abs = diff.copy()
    diff_abs.data = np.abs(diff_abs.data)
    abs_row_sums = np.asarray(diff_abs.sum(axis=1)).ravel()
    delta_w_linf = float(np.max(abs_row_sums)) if len(abs_row_sums) > 0 else 0.0
    return W_pert, delta_w_linf
