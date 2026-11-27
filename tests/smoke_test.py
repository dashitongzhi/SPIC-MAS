"""Offline smoke tests for Paper 4 (SPIC-MAS): M-matrix resolvent trace verification, Hutchinson accuracy, and spatial pinning."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import (  # noqa: E402
    evaluate_spatial_state_prediction,
    select_pins_baselines,
    select_pins_exact_resolvent,
)
from spic_mas import (  # noqa: E402
    DEFAULT_K_PATH,
    annotate_multipathway_state,
    annotate_tme_agents,
    build_gpu_graph_cache,
    build_spatial_lr_operator,
    compute_contraction_certificate,
    compute_exact_block_resolvent_trace,
    compute_exact_resolvent_trace,
    perturb_lr_graph,
    select_pins_block_spic_mas,
    select_pins_spic_mas,
    simulate_multipathway_dynamics,
    simulate_pinned_tme_dynamics,
)


def main() -> None:
    rng = np.random.default_rng(42)
    n = 180
    coords = rng.uniform(0.0, 450.0, size=(n, 2)).astype(np.float32)
    genes = ["EPCAM", "KRT8", "CD8A", "GZMB", "FOXP3", "CD68", "FAP", "CXCL12", "CXCR4", "CD274", "PDCD1", "TGFB1", "TGFBR2"]
    X = rng.exponential(0.5, size=(n, len(genes))).astype(np.float32)
    # Create spatial invasive tumor niche on x < 225 and healthy immune on x >= 225
    tumor_side = coords[:, 0] < 225.0
    X[tumor_side, 0] += 2.5   # EPCAM
    X[tumor_side, 7] += 2.0   # CXCL12
    X[tumor_side, 9] += 2.2   # CD274
    X[~tumor_side, 2] += 2.5  # CD8A
    X[~tumor_side, 3] += 2.2  # GZMB
    X[~tumor_side, 8] += 1.5  # CXCR4
    X[~tumor_side, 10] += 1.5 # PDCD1

    role_idx, role_names, x_state = annotate_tme_agents(X, genes)
    W_lr, W_iso, info = build_spatial_lr_operator(coords, X, genes, k_neighbors=12, radius_um=80.0)
    assert info["n_active_lr_pairs"] >= 3

    k_pin = 15
    pins_spic, hist = select_pins_spic_mas(W_lr, coords, budget_k=k_pin, n_probes=32, n_rounds=5, exclusion_radius_um=15.0, device="cpu")
    assert len(pins_spic) == k_pin and len(np.unique(pins_spic)) == k_pin

    # Verify exact directed Sherman-Morrison formula against dense inverse on asymmetric W_lr
    import scipy.sparse as sp_mod
    import scipy.sparse.linalg as spla_mod
    tr0 = compute_exact_resolvent_trace(W_lr, np.array([], dtype=np.int64))
    M0 = (1.08 * sp_mod.eye(n, format="csc") - W_lr.tocsc())
    M0_inv = spla_mod.inv(M0).toarray()
    v_test = 7
    g_test = 2.0
    exact_sm_gain = g_test * float((M0_inv @ M0_inv)[v_test, v_test]) / (1.0 + g_test * float(M0_inv[v_test, v_test]))
    actual_tr_drop = tr0 - compute_exact_resolvent_trace(W_lr, np.array([v_test], dtype=np.int64), pin_gain=g_test)
    assert abs(exact_sm_gain - actual_tr_drop) < 1e-6, f"Directed SM mismatch: {exact_sm_gain} vs {actual_tr_drop}"

    # Verify exact resolvent trace reduction vs fair OutDegree+Excl18, Primal-Only, & Random
    tr_spic = compute_exact_resolvent_trace(W_lr, pins_spic, pin_gain=2.5, eta=0.08)
    pins_primal, _ = select_pins_spic_mas(
        W_lr, coords, budget_k=k_pin, pin_gain=2.5, eta=0.08, n_probes=32, n_rounds=5,
        exclusion_radius_um=15.0, use_adjoint=False, device="cpu",
    )
    tr_primal = compute_exact_resolvent_trace(W_lr, pins_primal, pin_gain=2.5, eta=0.08)
    pins_all = select_pins_baselines(W_lr, coords, role_idx, role_names, x_state, budget_k=k_pin)
    tr_out = compute_exact_resolvent_trace(W_lr, pins_all["OutDegree_Centrality"], pin_gain=2.5, eta=0.08)
    tr_out_ex = compute_exact_resolvent_trace(W_lr, pins_all["OutDegree_Excl18"], pin_gain=2.5, eta=0.08)
    tr_rand = compute_exact_resolvent_trace(W_lr, pins_all["Random_Pinning"], pin_gain=2.5, eta=0.08)
    assert tr_spic < tr0 and tr_spic < tr_rand and tr_spic <= min(tr_primal, tr_out, tr_out_ex) + 1.0

    cache = build_gpu_graph_cache(W_lr, eta=0.08, device="cpu")
    sim_spic = simulate_pinned_tme_dynamics(W_lr, x_state, pins_spic, pin_gain=2.5, beta=1.0, eta=0.08, device="cpu", gpu_cache=cache)
    sim_rand = simulate_pinned_tme_dynamics(W_lr, x_state, pins_all["Random_Pinning"], pin_gain=2.5, beta=1.0, eta=0.08, device="cpu", gpu_cache=cache)
    assert sim_spic["harmonic_resolvent_margin"] > sim_rand["harmonic_resolvent_margin"]
    assert sim_spic["reprogrammed_frac"] > 0.0

    # Verify LOBPCG SPD lambda_min_xi matches exact scipy eigsh within 2.5% and resolvent trace within 1.5%
    xi_np = cache["xi"].numpy()
    S_off = (0.5 * (sp_mod.diags(np.sqrt(xi_np)) @ W_lr @ sp_mod.diags(1.0 / np.sqrt(xi_np)) + (sp_mod.diags(np.sqrt(xi_np)) @ W_lr @ sp_mod.diags(1.0 / np.sqrt(xi_np))).T))
    d_p = np.zeros(n); d_p[pins_spic] = 2.5
    S_exact = 1.08 * sp_mod.eye(n, format="csr") + sp_mod.diags(d_p) - S_off
    lam_eigsh = float(spla_mod.eigsh(S_exact, k=1, which="SA", return_eigenvectors=False)[0])
    rel_eig_err = abs(sim_spic["lambda_min_xi"] - lam_eigsh) / max(1e-8, lam_eigsh)
    rel_tr_err = abs(sim_spic["resolvent_trace_per_cell"] - tr_spic / n) / (tr_spic / n)
    assert rel_eig_err < 0.025, f"LOBPCG lambda_min_xi mismatch: {sim_spic['lambda_min_xi']:.5f} vs eigsh {lam_eigsh:.5f}"
    assert rel_tr_err < 0.015, f"Held-out resolvent trace mismatch: {sim_spic['resolvent_trace_per_cell']:.5f} vs {tr_spic/n:.5f}"

    pred_eval = evaluate_spatial_state_prediction(W_lr, W_iso, X, x_state, coords)
    assert "SPIC_MAS_LR_Model" in pred_eval and "GATv2_Spatial_Model" in pred_eval
    assert "Fiedler_Spectral_Pinning" in pins_all and "CellChat_LR_Hub" in pins_all

    # Verify v2 Theorem 1 exact weighted contraction certificate
    cert_unp = compute_contraction_certificate(W_lr, np.array([], dtype=np.int64), alpha=0.35, beta=1.0, pin_gain=2.5, eta=0.08, device="cpu")
    cert_pin = compute_contraction_certificate(W_lr, pins_spic, alpha=0.35, beta=1.0, pin_gain=2.5, eta=0.08, device="cpu")
    assert cert_unp["mu_inf_unweighted"] < 0.0 and cert_pin["mu_inf_weighted"] < 0.0
    assert cert_pin["resolvent_v_l1_reduction"] > 0.0

    # Verify v2 Theorem 4 exact block Woodbury identity on Kronecker d=3 M-matrix
    M_blk0 = (1.08 * sp_mod.eye(3 * n, format="csc") - sp_mod.kron(W_lr.tocsc(), sp_mod.csc_matrix(DEFAULT_K_PATH), format="csc"))
    M_blk0_inv = spla_mod.inv(M_blk0).toarray()
    tr_blk0 = compute_exact_block_resolvent_trace(W_lr, DEFAULT_K_PATH, np.array([], dtype=np.int64), pin_gain=2.5, eta=0.08)
    s0 = 3 * v_test
    D1_v = M_blk0_inv[s0 : s0 + 3, s0 : s0 + 3]
    D2_v = (M_blk0_inv @ M_blk0_inv)[s0 : s0 + 3, s0 : s0 + 3]
    blk_gain_exact = float(np.trace(np.linalg.solve((1.0 / 2.5) * np.eye(3) + D1_v, D2_v)))
    blk_drop_actual = tr_blk0 - compute_exact_block_resolvent_trace(W_lr, DEFAULT_K_PATH, np.array([v_test], dtype=np.int64), pin_gain=2.5, eta=0.08)
    assert abs(blk_gain_exact - blk_drop_actual) < 1e-6, f"Block Woodbury mismatch: {blk_gain_exact} vs {blk_drop_actual}"

    # Verify block SPIC-MAS, multipathway dynamics, perturbation robustness, exact resolvent greedy, & gpu_cache
    X3_0, ch_names = annotate_multipathway_state(X, genes)
    assert X3_0.shape == (n, 3) and len(ch_names) == 3
    pins_blk, _ = select_pins_block_spic_mas(W_lr, coords, DEFAULT_K_PATH, budget_k=k_pin, n_probes=16, n_rounds=5, device="cpu", gpu_cache=cache)
    sim_blk = simulate_multipathway_dynamics(W_lr, X3_0, pins_blk, K_path=DEFAULT_K_PATH, device="cpu", gpu_cache=cache)
    assert len(pins_blk) == k_pin and sim_blk["reprog_joint"] >= 0.0
    pins_ex = select_pins_exact_resolvent(W_lr, budget_k=k_pin, pin_gain=2.5, eta=0.08)
    assert compute_exact_resolvent_trace(W_lr, pins_ex, pin_gain=2.5, eta=0.08) < tr0
    W_pert, dW_inf = perturb_lr_graph(W_lr, coords, X, genes, edge_drop_rate=0.2, weight_noise_std=0.1, seed=42)
    assert W_pert.shape == W_lr.shape and dW_inf > 0.0
    W_upert, dW_u = perturb_lr_graph(W_lr, coords, X, genes, uniform_weight_bound=0.20, renormalize=False, seed=42)
    assert W_upert.shape == W_lr.shape and 0.0 < dW_u <= 0.2001, f"Unexpected bounded weight pert: {dW_u}"

    print(
        f"[Paper 4 Smoke Test PASSED] active_LR={info['n_active_lr_pairs']}, Tr0={tr0:.1f}->Tr_SPIC={tr_spic:.1f} "
        f"(Primal={tr_primal:.1f}, OutEx={tr_out_ex:.1f}, Rand={tr_rand:.1f}), "
        f"lam_xi={sim_spic['lambda_min_xi']:.4f} (eigsh={lam_eigsh:.4f}), mu_res={sim_spic['harmonic_resolvent_margin']:.4f}, "
        f"reprog={sim_spic['reprogrammed_frac']:.3f}, GATv2_R2={pred_eval['GATv2_Spatial_Model']['r2']:.3f}"
    )


if __name__ == "__main__":
    main()
