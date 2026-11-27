"""Spatial dynamics validation and pinning control baselines for Paper 4 (SPIC-MAS)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
import torch
import torch.nn as nn

from spic_mas import enable_a100_tf32, get_device, scipy_to_torch_csr


def _train_eval_gatv2_spatial(
    W_lr: sp.csr_matrix,
    W_iso: sp.csr_matrix,
    Z_cell: np.ndarray,
    x_state: np.ndarray,
    tr_sub: np.ndarray,
    test_mask: np.ndarray,
    seed: int = 42,
    epochs: int = 24,
    batch_size: int = 8192,
) -> np.ndarray:
    """Train a leakage-free 2-layer directed GATv2 spatial regressor over W_lr using mini-batch subgraphs."""
    enable_a100_tf32()
    dev = get_device()
    if dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 20e9 and batch_size == 8192:
        batch_size = 16384
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n, d_in = Z_cell.shape
    h_dim = 24
    # Neighbor-only base query eliminates direct self-cell marker leakage at receiver nodes
    Z_nbr_base = (W_iso @ Z_cell).astype(np.float32)

    Z_t = torch.tensor(Z_cell.astype(np.float32), device=dev)
    Q_t = torch.tensor(Z_nbr_base, device=dev)
    y_t = torch.tensor(x_state.astype(np.float32), device=dev)

    W_csr = W_lr.tocsr()
    indptr = W_csr.indptr
    indices = W_csr.indices
    weights = W_csr.data.astype(np.float32)

    class DirectedGATv2(nn.Module):
        def __init__(self, in_dim: int, hid: int) -> None:
            super().__init__()
            self.W_q = nn.Linear(in_dim, hid, bias=False)
            self.W_k = nn.Linear(in_dim, hid, bias=True)
            self.w_edge = nn.Linear(1, hid, bias=False)
            self.att = nn.Parameter(torch.empty(hid))
            nn.init.xavier_uniform_(self.att.unsqueeze(0))
            self.lrelu = nn.LeakyReLU(0.2)
            self.head = nn.Sequential(
                nn.Linear(hid * 2, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )

        def forward_targets(self, tgt_idx_np: np.ndarray) -> torch.Tensor:
            # Extract incoming edges ONLY for tgt_idx_np (row-sliced CSR -> O(batch * k) memory)
            starts = indptr[tgt_idx_np]
            ends = indptr[tgt_idx_np + 1]
            counts = ends - starts
            m = len(tgt_idx_np)
            total_e = int(counts.sum())
            if total_e == 0:
                zeros = torch.zeros((m, h_dim * 2), device=dev, dtype=torch.float32)
                return self.head(zeros).squeeze(-1)

            local_rows = torch.repeat_interleave(
                torch.arange(m, device=dev, dtype=torch.long),
                torch.tensor(counts, device=dev, dtype=torch.long),
            )
            edge_slices = [indices[s:e] for s, e in zip(starts, ends) if e > s]
            weight_slices = [weights[s:e] for s, e in zip(starts, ends) if e > s]
            src_nodes = torch.tensor(np.concatenate(edge_slices), device=dev, dtype=torch.long)
            edge_w = torch.log(torch.tensor(np.concatenate(weight_slices), device=dev, dtype=torch.float32) + 1e-4).unsqueeze(1)

            tgt_t = torch.tensor(tgt_idx_np, device=dev, dtype=torch.long)
            q = self.W_q(Q_t[tgt_t])[local_rows]          # Neighbor query (never self Z_t[tgt])
            k_src = self.W_k(Z_t[src_nodes])                # Sender neighbor state
            logits = torch.sum(self.lrelu(q + k_src + self.w_edge(edge_w)) * self.att.unsqueeze(0), dim=-1)

            # Segment-wise numerically stable softmax over incoming neighbors per target node
            max_per_row = torch.full((m,), -1e9, device=dev, dtype=torch.float32)
            max_per_row.scatter_reduce_(0, local_rows, logits, reduce="amax", include_self=True)
            exp_w = torch.exp(torch.clamp(logits - max_per_row[local_rows], max=20.0))
            sum_per_row = torch.zeros((m,), device=dev, dtype=torch.float32)
            sum_per_row.index_add_(0, local_rows, exp_w)
            alpha_att = exp_w / (sum_per_row[local_rows] + 1e-8)

            agg1 = torch.zeros((m, h_dim), device=dev, dtype=torch.float32)
            agg1.index_add_(0, local_rows, alpha_att.unsqueeze(1) * k_src)
            feat = torch.cat([agg1, self.W_q(Q_t[tgt_t])], dim=-1)
            return self.head(feat).squeeze(-1)

    model = DirectedGATv2(d_in, h_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    tr_perm = tr_sub.copy()
    for _ in range(epochs):
        rng.shuffle(tr_perm)
        for st in range(0, len(tr_perm), batch_size):
            batch_idx = tr_perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model.forward_targets(batch_idx)
            loss = loss_fn(pred, y_t[torch.tensor(batch_idx, device=dev, dtype=torch.long)])
            loss.backward()
            opt.step()

    model.eval()
    test_idx = np.where(test_mask)[0]
    preds = np.zeros(len(test_idx), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(test_idx), batch_size * 2):
            sub = test_idx[st : st + batch_size * 2]
            preds[st : st + len(sub)] = model.forward_targets(sub).cpu().numpy()
    return preds


def evaluate_spatial_state_prediction(
    W_lr: sp.csr_matrix,
    W_iso: sp.csr_matrix,
    X_genes: np.ndarray,
    x_state: np.ndarray,
    coords: np.ndarray,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Test how accurately spatial LR multi-agent coupling predicts held-out spatial block TME state."""
    # Spatial block holdout (checkerboard of 400 um tiles to avoid spatial leakage)
    tile_x = np.floor((coords[:, 0] - coords[:, 0].min()) / 400.0).astype(int)
    tile_y = np.floor((coords[:, 1] - coords[:, 1].min()) / 400.0).astype(int)
    test_mask = ((tile_x + tile_y) % 4 == 0)
    train_mask = ~test_mask

    results: Dict[str, Dict[str, float]] = {}

    def _metrics(y_t: np.ndarray, y_p: np.ndarray) -> Dict[str, float]:
        mse = float(np.mean((y_t - y_p) ** 2))
        ss_res = float(np.sum((y_t - y_p) ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        r = float(np.corrcoef(y_t, y_p)[0, 1]) if np.std(y_p) > 1e-8 else 0.0
        return {"r2": r2, "pearson_r": r, "mse": mse}

    # 1. Local isotropic neighbor average (pure spatial smoothing)
    nbr_iso = W_iso @ x_state
    reg_iso = Ridge(alpha=1.0).fit(nbr_iso[train_mask].reshape(-1, 1), x_state[train_mask])
    pred_iso = reg_iso.predict(nbr_iso[test_mask].reshape(-1, 1))
    results["Isotropic_Spatial_Avg"] = _metrics(x_state[test_mask], pred_iso)

    # 2. Directed Ligand-Receptor operator state coupling (W_LR @ x)
    nbr_lr = W_lr @ x_state
    reg_lr = Ridge(alpha=1.0).fit(nbr_lr[train_mask].reshape(-1, 1), x_state[train_mask])
    pred_lr = reg_lr.predict(nbr_lr[test_mask].reshape(-1, 1))
    results["Directed_LR_Operator"] = _metrics(x_state[test_mask], pred_lr)

    # 3. Compressed 24-dim neighbor gene context (strictly neighbor aggregated to avoid same-cell marker leakage)
    rng = np.random.default_rng(seed)
    tr_idx = np.where(train_mask)[0]
    if len(tr_idx) > 25000:
        tr_sub = rng.choice(tr_idx, size=25000, replace=False)
    else:
        tr_sub = tr_idx
    X_mean = X_genes[tr_sub].mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X_genes[tr_sub] - X_mean, full_matrices=False)
    Z_cell = (X_genes - X_mean) @ vt[: min(24, vt.shape[0])].T
    Z_nbr_iso = W_iso @ Z_cell
    Z_nbr_lr = W_lr @ Z_cell

    # Spatial-GCN (isotropic 1-hop & 2-hop neighbor features, no directed LR weighting)
    feat_gcn = np.hstack([Z_nbr_iso, W_iso @ Z_nbr_iso])
    gcn_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=35, random_state=seed, early_stopping=True)
    gcn_model.fit(feat_gcn[tr_sub], x_state[tr_sub])
    results["Spatial_GCN_Iso"] = _metrics(x_state[test_mask], gcn_model.predict(feat_gcn[test_mask]))

    # Non-spatial neighborhood-blind baseline (spatial coordinate polynomial only)
    c_norm = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-6)
    coord_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=35, random_state=seed, early_stopping=True)
    coord_model.fit(c_norm[tr_sub], x_state[tr_sub])
    results["Spatial_Coord_Only"] = _metrics(x_state[test_mask], coord_model.predict(c_norm[test_mask]))

    # Directed Graph Attention Network (GATv2 on W_lr, leakage-free neighbor query)
    pred_gat = _train_eval_gatv2_spatial(W_lr, W_iso, Z_cell, x_state, tr_sub, test_mask, seed=seed)
    results["GATv2_Spatial_Model"] = _metrics(x_state[test_mask], pred_gat)

    # SPIC-MAS Directed LR Multi-Agent Coupling (1-hop + 2-hop LR signals + local LR flux)
    feat_spic = np.hstack([Z_nbr_lr, W_lr @ Z_nbr_lr, nbr_lr.reshape(-1, 1)])
    spic_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=35, random_state=seed, early_stopping=True)
    spic_model.fit(feat_spic[tr_sub], x_state[tr_sub])
    results["SPIC_MAS_LR_Model"] = _metrics(x_state[test_mask], spic_model.predict(feat_spic[test_mask]))

    return results


def compute_fiedler_pinning_scores(
    W_lr: sp.csr_matrix,
    n_iters: int = 55,
    seed: int = 42,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> np.ndarray:
    """Compute approximate squared Fiedler eigenvector |v_2|^2 of symmetrized Laplacian L_sym via GPU LOBPCG-3."""
    n = W_lr.shape[0]
    if n <= 3:
        return np.ones(n, dtype=np.float32)
    dev = get_device()
    if gpu_cache is not None and "L_sym_t" in gpu_cache and "deg_sym" in gpu_cache:
        L_t = gpu_cache["L_sym_t"]
        deg_t = gpu_cache["deg_sym"]
    else:
        W_sym = (0.5 * (W_lr + W_lr.T)).tocsr()
        deg = np.asarray(W_sym.sum(axis=1)).ravel().astype(np.float32)
        L_sym = sp.diags(deg, format="csr") - W_sym
        L_t = scipy_to_torch_csr(L_sym, dev)
        deg_t = torch.tensor(deg, device=dev, dtype=torch.float32)

    torch.manual_seed(seed)
    with torch.no_grad():
        x = torch.randn(n, dtype=torch.float32, device=dev)
        x = x - x.mean()
        x = x / (torch.linalg.norm(x) + 1e-8)
        p = torch.zeros_like(x)
        # Preconditioner diag inverse
        inv_diag = 1.0 / torch.clamp(deg_t, min=0.25)

        for _ in range(n_iters):
            lx = torch.sparse.mm(L_t, x.unsqueeze(1)).squeeze(1)
            rq = torch.dot(x, lx)
            r = lx - rq * x
            r = inv_diag * r
            r = r - r.mean()
            basis = [x, r]
            if torch.linalg.norm(p) > 1e-6:
                p_orth = p - p.mean()
                basis.append(p_orth)
            # Orthonormalize tiny k <= 3 basis
            Q_cols: List[torch.Tensor] = []
            for b in basis:
                v = b.clone()
                for q in Q_cols:
                    v = v - torch.dot(q, v) * q
                v = v - v.mean()
                vn = torch.linalg.norm(v)
                if vn > 1e-7:
                    Q_cols.append(v / vn)
            if len(Q_cols) == 1:
                break
            Q = torch.stack(Q_cols, dim=1)  # (N, k)
            LQ = torch.sparse.mm(L_t, Q)
            H = 0.5 * (Q.t() @ LQ + (Q.t() @ LQ).t())
            evals, evecs = torch.linalg.eigh(H)
            c = evecs[:, 0]
            x_new = Q @ c
            p_new = torch.zeros_like(x)
            for idx_col in range(1, len(Q_cols)):
                p_new = p_new + c[idx_col] * Q_cols[idx_col]
            x = x_new / (torch.linalg.norm(x_new) + 1e-8)
            p = p_new
        scores = (x * x).cpu().numpy()
    return scores


def select_pins_exact_resolvent(
    W_lr: sp.csr_matrix,
    budget_k: int,
    pin_gain: float = 2.5,
    eta: float = 0.08,
) -> np.ndarray:
    """Exact O(k N^2) Sherman-Morrison greedy resolvent trace minimization on small graphs (N <= 1,500)."""
    n = W_lr.shape[0]
    budget_k = min(int(budget_k), n)
    if budget_k <= 0:
        return np.array([], dtype=np.int64)
    M0 = (1.0 + eta) * np.eye(n, dtype=np.float64) - W_lr.toarray().astype(np.float64)
    Minv = np.linalg.inv(M0)
    chosen = np.zeros(n, dtype=bool)
    selected: List[int] = []
    for _ in range(budget_k):
        m1_diag = np.diag(Minv)
        m2_diag = np.sum(Minv * Minv.T, axis=1)
        gains = (pin_gain * m2_diag) / (1.0 + pin_gain * np.maximum(m1_diag, 1e-8))
        gains[chosen] = -1e18
        v_star = int(np.argmax(gains))
        selected.append(v_star)
        chosen[v_star] = True
        denom = 1.0 + pin_gain * float(Minv[v_star, v_star])
        col = Minv[:, v_star].copy()
        row = Minv[v_star, :].copy()
        Minv -= (pin_gain / denom) * np.outer(col, row)
    return np.array(selected, dtype=np.int64)


def apply_spatial_exclusion(
    scores: np.ndarray,
    coords: np.ndarray,
    budget_k: int,
    radius_um: float = 18.0,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Greedily pick highest-scoring cells subject to minimum Euclidean exclusion radius (with score backfill)."""
    n = len(scores)
    budget_k = min(int(budget_k), n)
    if budget_k <= 0:
        return np.array([], dtype=np.int64)
    cand_order = np.argsort(scores)[::-1]
    if radius_um <= 0.0:
        return cand_order[:budget_k].astype(np.int64)
    if tree is None:
        tree = cKDTree(coords)
    pinned_mask = np.zeros(n, dtype=bool)
    suppressed = np.zeros(n, dtype=bool)
    picked: List[int] = []
    for idx in cand_order:
        if suppressed[idx]:
            continue
        i_int = int(idx)
        picked.append(i_int)
        pinned_mask[i_int] = True
        suppressed[i_int] = True
        if len(picked) < budget_k:
            suppressed[tree.query_ball_point(coords[i_int], r=radius_um)] = True
        if len(picked) >= budget_k:
            break
    if len(picked) < budget_k:
        for idx in cand_order:
            if not pinned_mask[idx]:
                picked.append(int(idx))
                pinned_mask[idx] = True
                if len(picked) >= budget_k:
                    break
    return np.array(picked[:budget_k], dtype=np.int64)


def select_pins_baselines(
    W_lr: sp.csr_matrix,
    coords: np.ndarray,
    role_idx: np.ndarray,
    role_names: list[str],
    x_state: np.ndarray,
    budget_k: int,
    seed: int = 42,
    include_fiedler: bool = True,
    precomputed_fiedler: Optional[np.ndarray] = None,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, np.ndarray]:
    """Return pinning index arrays for strong baseline strategies (OutDegree, PageRank, Fiedler, CellChat, Tumor, Immune, Grid, Random + Excl18)."""
    n = W_lr.shape[0]
    budget_k = min(budget_k, n)
    rng = np.random.default_rng(seed)

    # 1. Random pinning
    p_rand = rng.choice(n, size=budget_k, replace=False)

    # 2. Out-degree / influence strength centrality (column sum of W_lr) + fair 18 um exclusion variant
    out_strength = np.asarray(W_lr.sum(axis=0)).ravel()
    p_outdeg = np.argsort(out_strength)[::-1][:budget_k]
    p_outdeg_ex18 = apply_spatial_exclusion(out_strength, coords, budget_k=budget_k, radius_um=18.0)

    # 3. Left-eigenvector PageRank centrality on communication graph
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    WT = W_lr.T.tocsr()
    for _ in range(25):
        pr = 0.85 * (WT @ pr) + 0.15 / n
    p_pagerank = np.argsort(pr)[::-1][:budget_k]

    # 4. CellChat / NicheNet-style L-R hub-authority flux (HITS principal singular hub score) + fair 18 um exclusion variant
    auth = np.full(n, 1.0 / np.sqrt(max(1, n)), dtype=np.float64)
    hub = out_strength.astype(np.float64) + 1e-6
    hub /= np.linalg.norm(hub) + 1e-12
    for _ in range(25):
        auth = W_lr @ hub
        auth_n = np.linalg.norm(auth)
        if auth_n > 1e-12:
            auth /= auth_n
        hub = WT @ auth
        hub_n = np.linalg.norm(hub)
        if hub_n > 1e-12:
            hub /= hub_n
    cellchat_score = hub * (1.0 + 0.25 * np.abs(x_state.astype(np.float64)))
    p_cellchat = np.argsort(cellchat_score)[::-1][:budget_k]
    p_cellchat_ex18 = apply_spatial_exclusion(cellchat_score, coords, budget_k=budget_k, radius_um=18.0)

    # 5. Fiedler spectral pinning (nodal squared magnitude of v_2 on symmetrized Laplacian)
    if precomputed_fiedler is not None:
        p_fiedler = np.argsort(precomputed_fiedler)[::-1][:budget_k]
    elif include_fiedler:
        fiedler_scores = compute_fiedler_pinning_scores(W_lr, n_iters=50, seed=seed, gpu_cache=gpu_cache)
        p_fiedler = np.argsort(fiedler_scores)[::-1][:budget_k]
    else:
        p_fiedler = p_outdeg.copy()

    # 6. Tumor-core seeding (highest immunosuppressive state x_state)
    p_tumor_core = np.argsort(x_state)[::-1][:budget_k]

    # 7. Immune-hotspot seeding (CD8/CD4 T-cell enriched hubs)
    t_roles = {i for i, rn in enumerate(role_names) if "CD8" in rn or "CD4" in rn}
    t_mask = np.isin(role_idx, list(t_roles))
    t_score = np.where(t_mask, out_strength + 1.0, out_strength * 0.01)
    p_immune = np.argsort(t_score)[::-1][:budget_k]

    # 8. Uniform spatial stratified grid
    nx = max(4, int(np.sqrt(budget_k)))
    gx = np.floor((coords[:, 0] - coords[:, 0].min()) / (np.ptp(coords[:, 0]) + 1e-6) * nx).astype(int)
    gy = np.floor((coords[:, 1] - coords[:, 1].min()) / (np.ptp(coords[:, 1]) + 1e-6) * nx).astype(int)
    grid_id = gx * (nx + 1) + gy
    chosen = []
    seen_bins = set()
    order = rng.permutation(n)
    for idx in order:
        bid = int(grid_id[idx])
        if bid not in seen_bins:
            seen_bins.add(bid)
            chosen.append(int(idx))
            if len(chosen) >= budget_k:
                break
    if len(chosen) < budget_k:
        rem = np.setdiff1d(np.arange(n), np.array(chosen, dtype=np.int64), assume_unique=False)
        chosen.extend(rng.choice(rem, size=budget_k - len(chosen), replace=False).tolist())
    p_grid = np.array(chosen[:budget_k], dtype=np.int64)

    return {
        "OutDegree_Centrality": p_outdeg.astype(np.int64),
        "OutDegree_Excl18": p_outdeg_ex18.astype(np.int64),
        "PageRank_Centrality": p_pagerank.astype(np.int64),
        "CellChat_LR_Hub": p_cellchat.astype(np.int64),
        "CellChat_Excl18": p_cellchat_ex18.astype(np.int64),
        "Fiedler_Spectral_Pinning": p_fiedler.astype(np.int64),
        "Tumor_Core_Seeding": p_tumor_core.astype(np.int64),
        "Immune_Hotspot_Only": p_immune.astype(np.int64),
        "Uniform_Spatial_Grid": p_grid.astype(np.int64),
        "Random_Pinning": p_rand.astype(np.int64),
    }
