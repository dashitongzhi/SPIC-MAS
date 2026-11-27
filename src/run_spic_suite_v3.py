"""Top-journal A100 experimental suite for Paper 4 (SPIC-MAS v3) across 12 10x Xenium cohorts."""
from __future__ import annotations

import concurrent.futures as cf
import gc
import json
import multiprocessing as mp
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
import torch

_THIS_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _cand in [str(_THIS_DIR), "/content/p4/src", str(Path.cwd() / "src")]:
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from baselines import (  # noqa: E402
    compute_fiedler_pinning_scores,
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
    compute_exact_resolvent_trace,
    enable_a100_tf32,
    evaluate_grounded_resolvent_metrics,
    get_device,
    perturb_lr_graph,
    select_pins_block_spic_mas,
    select_pins_spic_mas,
    simulate_multipathway_dynamics,
    simulate_pinned_tme_dynamics,
)
from xenium_loader import XENIUM_DATASETS, download_file, load_xenium_cohort  # noqa: E402


ALL_COHORTS = [
    "Healthy_Lung",
    "Healthy_Colon",
    "Breast_Cancer_Rep1",
    "Breast_Cancer_Rep2",
    "Lung_Cancer",
    "Pancreas_Cancer",
    "Skin_Melanoma",
    "Colon_Cancer",
    "Colorectal_Cancer_v2",
    "Ovarian_Cancer",
    "Brain_GBM",
    "Kidney_Cancer",
]

CANCER_COHORTS = [c for c in ALL_COHORTS if not c.startswith("Healthy_")]
TRANSFER_SOURCES = ["Breast_Cancer_Rep1", "Lung_Cancer", "Colon_Cancer"]
MAP_SAVE_COHORTS = {"Breast_Cancer_Rep1", "Pancreas_Cancer", "Colorectal_Cancer_v2", "Brain_GBM"}
ROBUSTNESS_COHORTS = {"Breast_Cancer_Rep1", "Pancreas_Cancer", "Colorectal_Cancer_v2", "Brain_GBM"}

ALL_METHODS_12 = [
    "SPIC-MAS",
    "Primal_Only_SPIC",
    "OutDegree_Excl18",
    "OutDegree_Centrality",
    "CellChat_Excl18",
    "CellChat_LR_Hub",
    "PageRank_Centrality",
    "Fiedler_Spectral_Pinning",
    "Tumor_Core_Seeding",
    "Immune_Hotspot_Only",
    "Uniform_Spatial_Grid",
    "Random_Pinning",
]

STOCHASTIC_SEEDS_10 = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
MULTIPATHWAY_SEEDS_5 = [42, 43, 44, 45, 46]
ROBUSTNESS_SEEDS_5 = [42, 43, 44, 45, 46]

UNIFIED_ALPHA = 0.35
UNIFIED_BETA = 1.0
UNIFIED_ETA = 0.08
UNIFIED_GAIN = 2.5


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted FDR q-values."""
    m = len(pvals)
    if m == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def _choose_data_dir(work_dir: Path) -> Path:
    shm = Path("/dev/shm")
    if shm.exists():
        try:
            if shutil.disk_usage(shm).free >= 25 * (1024 ** 3):
                d = shm / "p4_data"
                d.mkdir(parents=True, exist_ok=True)
                return d
        except OSError:
            pass
    d = work_dir / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prefetch_all_cohorts(data_dir: Path) -> None:
    tasks = []
    for cname in ALL_COHORTS:
        urls = XENIUM_DATASETS[cname]
        sub = data_dir / cname
        tasks.append((urls["h5"], sub / "cell_feature_matrix.h5"))
        tasks.append((urls["cells"], sub / "cells.csv.gz"))

    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(download_file, url, dest, 500_000) for url, dest in tasks]
        for fut in cf.as_completed(futs):
            fut.result()


def compute_spatial_niche_enrichment(
    coords: np.ndarray,
    role_idx: np.ndarray,
    role_names: List[str],
    pinned_idx: np.ndarray,
) -> Dict[str, float]:
    """Measure distance of selected pins to the Tumor-Immune invasive margin and cell-type fractions."""
    tumor_id = role_names.index("Tumor_Epithelial")
    immune_ids = [role_names.index(r) for r in ["CD8_T", "CD4_Treg", "TAM_Myeloid", "B_Plasma"] if r in role_names]
    caf_id = role_names.index("CAF_Stromal")
    is_tumor = role_idx == tumor_id
    is_imm = np.isin(role_idx, immune_ids)

    if np.sum(is_tumor) < 10 or np.sum(is_imm) < 10:
        return {
            "mean_dist_to_interface_um": np.nan,
            "median_dist_to_interface_um": np.nan,
            "interface_25um_frac": np.nan,
            "interface_40um_frac": np.nan,
            "tissue_baseline_25um_frac": np.nan,
            "pin_tumor_frac": float(np.mean(is_tumor[pinned_idx])),
            "pin_immune_frac": float(np.mean(is_imm[pinned_idx])),
            "pin_caf_frac": float(np.mean(role_idx[pinned_idx] == caf_id)),
        }

    tree_imm = cKDTree(coords[is_imm])
    tree_tum = cKDTree(coords[is_tumor])
    d_to_imm, _ = tree_imm.query(coords, workers=2)
    d_to_tum, _ = tree_tum.query(coords, workers=2)
    interface_dist = np.maximum(d_to_tum, d_to_imm)

    pin_dist = interface_dist[pinned_idx]
    return {
        "mean_dist_to_interface_um": float(np.mean(pin_dist)),
        "median_dist_to_interface_um": float(np.median(pin_dist)),
        "interface_25um_frac": float(np.mean(pin_dist <= 25.0)),
        "interface_40um_frac": float(np.mean(pin_dist <= 40.0)),
        "tissue_baseline_25um_frac": float(np.mean(interface_dist <= 25.0)),
        "pin_tumor_frac": float(np.mean(is_tumor[pinned_idx])),
        "pin_immune_frac": float(np.mean(is_imm[pinned_idx])),
        "pin_caf_frac": float(np.mean(role_idx[pinned_idx] == caf_id)),
    }


def _empirical_contraction_ratio(
    W_lr,
    pinned_idx: np.ndarray,
    alpha: float = UNIFIED_ALPHA,
    beta: float = UNIFIED_BETA,
    eta: float = UNIFIED_ETA,
    pin_gain: float = UNIFIED_GAIN,
    steps: int = 40,
    seed: int = 42,
    gpu_cache=None,
) -> Tuple[float, float]:
    """Run two perturbed initial conditions under Theorem 1 contraction regime and check L_inf decay."""
    n = W_lr.shape[0]
    rng = np.random.default_rng(seed)
    x1_0 = rng.uniform(-0.8, 0.8, size=n).astype(np.float32)
    x2_0 = rng.uniform(-0.8, 0.8, size=n).astype(np.float32)
    init_linf = float(np.max(np.abs(x1_0 - x2_0)))
    sim1 = simulate_pinned_tme_dynamics(
        W_lr, x1_0, pinned_idx, x_ref=-0.55, alpha=alpha, pin_gain=pin_gain,
        steps=steps, beta=beta, eta=eta, compute_lobpcg=False, gpu_cache=gpu_cache,
    )
    sim2 = simulate_pinned_tme_dynamics(
        W_lr, x2_0, pinned_idx, x_ref=-0.55, alpha=alpha, pin_gain=pin_gain,
        steps=steps, beta=beta, eta=eta, compute_lobpcg=False, gpu_cache=gpu_cache,
    )
    fin_linf = float(np.max(np.abs(sim1["x_final"] - sim2["x_final"])))
    t_horizon = steps * 0.25
    emp_ratio = fin_linf / max(1e-8, init_linf)
    emp_rate = float(np.log(max(1e-12, emp_ratio)) / t_horizon)
    return emp_ratio, emp_rate


def _process_single_cohort(args: Tuple[str, Path, Path, float, np.ndarray, dict]) -> Dict[str, object]:
    """Worker processing one Xenium cohort end-to-end on A100 GPU with unified eta=0.08, beta=1.0, g=2.5."""
    cname, data_dir, weights_dir, healthy_ref, healthy_ref_3d, transfer_models = args
    enable_a100_tf32()
    dev = get_device()
    tc0 = time.perf_counter()
    is_cancer = not cname.startswith("Healthy_")
    print(f"[Worker start] {cname} (pid={os.getpid()})", flush=True)

    X, coords, genes, _ = load_xenium_cohort(cname, data_dir)
    role_idx, role_names, x_state = annotate_tme_agents(X, genes)
    X3_0, _ = annotate_multipathway_state(X, genes)
    W_lr, W_iso, g_info = build_spatial_lr_operator(coords, X, genes, k_neighbors=16, radius_um=50.0)
    gpu_cache = build_gpu_graph_cache(W_lr, eta=UNIFIED_ETA, device=str(dev))
    n_cells = int(len(X))

    cohort_row = {
        "cohort": cname,
        "is_cancer": int(is_cancer),
        "n_cells": n_cells,
        "n_genes": int(len(genes)),
        "n_edges": int(g_info["n_edges"]),
        "mean_degree": round(float(g_info["mean_degree"]), 2),
        "n_active_lr": int(g_info["n_active_lr_pairs"]),
        "mean_suppressive_frac": float(np.mean(x_state > 0.0)),
        "tumor_frac": float(np.mean(role_idx == role_names.index("Tumor_Epithelial"))),
        "immune_frac": float(np.mean(np.isin(role_idx, [1, 2, 3, 6]))),
        "caf_frac": float(np.mean(role_idx == role_names.index("CAF_Stromal"))),
    }

    dyn_val_rows: List[dict] = []
    pred_met = evaluate_spatial_state_prediction(W_lr, W_iso, X, x_state, coords, seed=42)
    for m_name, md in pred_met.items():
        dyn_val_rows.append({"cohort": cname, "method": m_name, **md})

    transfer_rows: List[dict] = []
    pin_rows: List[dict] = []
    pin_seed_rows: List[dict] = []
    ablation_rows: List[dict] = []
    niche_rows: List[dict] = []
    contract_rows: List[dict] = []
    multi_rows: List[dict] = []
    robust_rows: List[dict] = []
    pareto_rows: List[dict] = []
    hutch_rows: List[dict] = []

    if is_cancer:
        flux_lr = (W_lr @ x_state).reshape(-1, 1)
        flux_iso = (W_iso @ x_state).reshape(-1, 1)
        ss_tot = float(np.sum((x_state - np.mean(x_state)) ** 2)) + 1e-12
        for src_name, regs in transfer_models.items():
            for m_name, flux_vec in [("SPIC_MAS_LR_Transfer", flux_lr), ("Isotropic_Spatial_Transfer", flux_iso)]:
                p_tr = regs[m_name].predict(flux_vec)
                r2_tr = 1.0 - float(np.sum((x_state - p_tr) ** 2)) / ss_tot
                r_tr = float(np.corrcoef(x_state, p_tr)[0, 1]) if np.std(p_tr) > 1e-8 else 0.0
                mse_tr = float(np.mean((x_state - p_tr) ** 2))
                transfer_rows.append({
                    "source_cohort": src_name,
                    "target_cohort": cname,
                    "method": m_name,
                    "r2": r2_tr,
                    "pearson_r": r_tr,
                    "mse": mse_tr,
                })

        fiedler_scores = compute_fiedler_pinning_scores(W_lr, n_iters=50, seed=42, gpu_cache=gpu_cache)
        budgets_pct = [0.5, 1.0, 2.0, 5.0, 10.0]
        nom_pins_2pct: Dict[str, np.ndarray] = {}
        nom_clean_sims: Dict[str, dict] = {}

        det_methods = [
            "OutDegree_Excl18",
            "OutDegree_Centrality",
            "CellChat_Excl18",
            "CellChat_LR_Hub",
            "PageRank_Centrality",
            "Fiedler_Spectral_Pinning",
            "Tumor_Core_Seeding",
            "Immune_Hotspot_Only",
        ]

        for pct in budgets_pct:
            k_pin = max(10, int(round((pct / 100.0) * n_cells)))
            per_method_runs: Dict[str, List[dict]] = {}
            t_sel_list: List[float] = []
            spic_pin_seed0 = None

            det_pins = select_pins_baselines(
                W_lr, coords, role_idx, role_names, x_state, budget_k=k_pin, seed=42,
                precomputed_fiedler=fiedler_scores, gpu_cache=gpu_cache,
            )
            for s_name in det_methods:
                p_idx = det_pins[s_name]
                sim = simulate_pinned_tme_dynamics(
                    W_lr, x_state, p_idx, x_ref=healthy_ref, alpha=UNIFIED_ALPHA,
                    pin_gain=UNIFIED_GAIN, steps=35, beta=UNIFIED_BETA, eta=UNIFIED_ETA,
                    compute_lobpcg=True, gpu_cache=gpu_cache,
                )
                per_method_runs[s_name] = [sim]
                pin_seed_rows.append({
                    "cohort": cname, "budget_pct": pct, "k_pins": int(k_pin), "method": s_name, "seed": 42,
                    "harmonic_resolvent_margin": sim["harmonic_resolvent_margin"],
                    "resolvent_trace_per_cell": sim["resolvent_trace_per_cell"],
                    "steady_gain_l1_mean": sim["steady_gain_l1_mean"],
                    "lambda_min_xi": sim["lambda_min_xi"],
                    "reprogrammed_frac": sim["reprogrammed_frac"],
                    "antitumor_frac": sim["antitumor_frac"],
                    "mean_state_final": sim["mean_state_final"],
                    "control_energy": sim["control_energy"],
                })
                if pct == 2.0:
                    niche = compute_spatial_niche_enrichment(coords, role_idx, role_names, p_idx)
                    niche_rows.append({"cohort": cname, "budget_pct": pct, "method": s_name, **niche})

            last_base_sd = det_pins
            for sd in STOCHASTIC_SEEDS_10:
                t0 = time.perf_counter()
                pins_spic, _ = select_pins_spic_mas(
                    W_lr, coords, budget_k=k_pin, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                    n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd,
                    use_adjoint=True, symmetrize_operator=False, gpu_cache=gpu_cache,
                )
                t_sel_list.append(time.perf_counter() - t0)
                pins_primal, _ = select_pins_spic_mas(
                    W_lr, coords, budget_k=k_pin, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                    n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd,
                    use_adjoint=False, symmetrize_operator=False, gpu_cache=gpu_cache,
                )
                base_sd = select_pins_baselines(
                    W_lr, coords, role_idx, role_names, x_state, budget_k=k_pin, seed=sd,
                    include_fiedler=False,
                )
                last_base_sd = base_sd
                for s_name, p_idx in [
                    ("SPIC-MAS", pins_spic),
                    ("Primal_Only_SPIC", pins_primal),
                    ("Uniform_Spatial_Grid", base_sd["Uniform_Spatial_Grid"]),
                    ("Random_Pinning", base_sd["Random_Pinning"]),
                ]:
                    sim = simulate_pinned_tme_dynamics(
                        W_lr, x_state, p_idx, x_ref=healthy_ref, alpha=UNIFIED_ALPHA,
                        pin_gain=UNIFIED_GAIN, steps=35, beta=UNIFIED_BETA, eta=UNIFIED_ETA,
                        compute_lobpcg=True, gpu_cache=gpu_cache,
                    )
                    per_method_runs.setdefault(s_name, []).append(sim)
                    pin_seed_rows.append({
                        "cohort": cname, "budget_pct": pct, "k_pins": int(k_pin), "method": s_name, "seed": sd,
                        "harmonic_resolvent_margin": sim["harmonic_resolvent_margin"],
                        "resolvent_trace_per_cell": sim["resolvent_trace_per_cell"],
                        "steady_gain_l1_mean": sim["steady_gain_l1_mean"],
                        "lambda_min_xi": sim["lambda_min_xi"],
                        "reprogrammed_frac": sim["reprogrammed_frac"],
                        "antitumor_frac": sim["antitumor_frac"],
                        "mean_state_final": sim["mean_state_final"],
                        "control_energy": sim["control_energy"],
                    })
                    if sd == 42 and pct == 2.0:
                        niche = compute_spatial_niche_enrichment(coords, role_idx, role_names, p_idx)
                        niche_rows.append({"cohort": cname, "budget_pct": pct, "method": s_name, **niche})
                        if s_name == "SPIC-MAS":
                            spic_pin_seed0 = (p_idx, sim)

            if pct == 2.0 and spic_pin_seed0 is not None:
                spic_p0 = spic_pin_seed0[0]
                nom_pins_2pct = {
                    "SPIC-MAS": spic_p0,
                    "OutDegree_Excl18": det_pins["OutDegree_Excl18"],
                    "Fiedler_Spectral_Pinning": det_pins["Fiedler_Spectral_Pinning"],
                    "Random_Pinning": last_base_sd["Random_Pinning"],
                }
                for m_nom in nom_pins_2pct:
                    nom_clean_sims[m_nom] = per_method_runs[m_nom][0]
                for m_cert, p_cert in [
                    ("Unpinned", np.array([], dtype=np.int64)),
                    ("Random_Pinning", last_base_sd["Random_Pinning"]),
                    ("OutDegree_Excl18", det_pins["OutDegree_Excl18"]),
                    ("Fiedler_Spectral_Pinning", det_pins["Fiedler_Spectral_Pinning"]),
                    ("SPIC-MAS", spic_p0),
                ]:
                    cert = compute_contraction_certificate(
                        W_lr, p_cert, alpha=UNIFIED_ALPHA, beta=UNIFIED_BETA,
                        pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA, gpu_cache=gpu_cache,
                    )
                    emp_ratio, emp_rate = _empirical_contraction_ratio(
                        W_lr, p_cert, alpha=UNIFIED_ALPHA, beta=UNIFIED_BETA,
                        eta=UNIFIED_ETA, pin_gain=UNIFIED_GAIN, steps=40, seed=42, gpu_cache=gpu_cache,
                    )
                    contract_rows.append({
                        "cohort": cname, "budget_pct": pct, "method": m_cert,
                        **cert,
                        "empirical_linf_ratio_T10": emp_ratio,
                        "empirical_linf_rate": emp_rate,
                    })

            for s_name in ALL_METHODS_12:
                runs = per_method_runs[s_name]
                pin_rows.append({
                    "cohort": cname,
                    "budget_pct": pct,
                    "k_pins": int(k_pin),
                    "method": s_name,
                    "n_seeds": len(runs),
                    "harmonic_resolvent_margin": float(np.mean([r["harmonic_resolvent_margin"] for r in runs])),
                    "harmonic_resolvent_margin_std": float(np.std([r["harmonic_resolvent_margin"] for r in runs])),
                    "resolvent_trace_per_cell": float(np.mean([r["resolvent_trace_per_cell"] for r in runs])),
                    "resolvent_trace_per_cell_std": float(np.std([r["resolvent_trace_per_cell"] for r in runs])),
                    "steady_gain_l1_mean": float(np.mean([r["steady_gain_l1_mean"] for r in runs])),
                    "lambda_min_xi": float(np.mean([r["lambda_min_xi"] for r in runs])),
                    "lambda_min_xi_std": float(np.std([r["lambda_min_xi"] for r in runs])),
                    "reprogrammed_frac": float(np.mean([r["reprogrammed_frac"] for r in runs])),
                    "reprogrammed_frac_std": float(np.std([r["reprogrammed_frac"] for r in runs])),
                    "antitumor_frac": float(np.mean([r["antitumor_frac"] for r in runs])),
                    "mean_state_final": float(np.mean([r["mean_state_final"] for r in runs])),
                    "control_energy": float(np.mean([r["control_energy"] for r in runs])),
                    "control_energy_std": float(np.std([r["control_energy"] for r in runs])),
                    "select_time_s": float(np.mean(t_sel_list)) if s_name == "SPIC-MAS" else np.nan,
                })

            if pct == 2.0 and spic_pin_seed0 is not None and cname in MAP_SAVE_COHORTS:
                p_idx, sim = spic_pin_seed0
                rng_m = np.random.default_rng(42)
                vis_idx = rng_m.choice(n_cells, size=min(15000, n_cells), replace=False)
                np.savez_compressed(
                    weights_dir / f"{cname}_spatial_map_p2.npz",
                    vis_coords=coords[vis_idx],
                    vis_x0=x_state[vis_idx],
                    vis_x_fin=sim["x_final"][vis_idx],
                    vis_role=role_idx[vis_idx],
                    pin_coords=coords[p_idx],
                    pin_role=role_idx[p_idx],
                    traj_mean=np.array(sim["trajectory_mean"]),
                    traj_sup=np.array(sim["suppress_frac_traj"]),
                )

        # Component Ablation Study across ALL 10 cancer cohorts at B=2.0% (5 seeds)
        k_abl = max(10, int(round(0.02 * n_cells)))
        det_abl = select_pins_baselines(
            W_lr, coords, role_idx, role_names, x_state, budget_k=k_abl, seed=42,
            include_fiedler=False, gpu_cache=gpu_cache,
        )
        for v_name, p_det in [("OutDegree_r0", det_abl["OutDegree_Centrality"]), ("OutDegree_r18", det_abl["OutDegree_Excl18"])]:
            sim_a = simulate_pinned_tme_dynamics(
                W_lr, x_state, p_det, x_ref=healthy_ref, alpha=UNIFIED_ALPHA,
                pin_gain=UNIFIED_GAIN, steps=35, beta=UNIFIED_BETA, eta=UNIFIED_ETA,
                compute_lobpcg=True, gpu_cache=gpu_cache,
            )
            ablation_rows.append({
                "cohort": cname, "variant": v_name, "seed": 42,
                "resolvent_trace_per_cell": sim_a["resolvent_trace_per_cell"],
                "harmonic_resolvent_margin": sim_a["harmonic_resolvent_margin"],
                "steady_gain_l1_mean": sim_a["steady_gain_l1_mean"],
                "lambda_min_xi": sim_a["lambda_min_xi"],
                "reprogrammed_frac": sim_a["reprogrammed_frac"],
                "control_energy": sim_a["control_energy"],
            })

        abl_specs = [
            ("SPIC_r0", 0.0, 10, True, False),
            ("SPIC_r10", 10.0, 10, True, False),
            ("SPIC_r18", 18.0, 10, True, False),
            ("SPIC_r30", 30.0, 10, True, False),
            ("SPIC_PrimalOnly", 18.0, 10, False, False),
            ("SPIC_SymResolvent", 18.0, 10, True, True),
            ("SPIC_Rounds1", 18.0, 1, True, False),
            ("SPIC_Rounds4", 18.0, 4, True, False),
            ("SPIC_Rounds20", 18.0, 20, True, False),
        ]
        for sd in ROBUSTNESS_SEEDS_5:
            for v_name, r_ex, n_rnd, u_adj, sym_op in abl_specs:
                p_ab, _ = select_pins_spic_mas(
                    W_lr, coords, budget_k=k_abl, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                    n_probes=48, n_rounds=n_rnd, exclusion_radius_um=r_ex, seed=sd,
                    use_adjoint=u_adj, symmetrize_operator=sym_op, gpu_cache=gpu_cache,
                )
                sim_a = simulate_pinned_tme_dynamics(
                    W_lr, x_state, p_ab, x_ref=healthy_ref, alpha=UNIFIED_ALPHA,
                    pin_gain=UNIFIED_GAIN, steps=35, beta=UNIFIED_BETA, eta=UNIFIED_ETA,
                    compute_lobpcg=True, gpu_cache=gpu_cache,
                )
                ablation_rows.append({
                    "cohort": cname, "variant": v_name, "seed": sd,
                    "resolvent_trace_per_cell": sim_a["resolvent_trace_per_cell"],
                    "harmonic_resolvent_margin": sim_a["harmonic_resolvent_margin"],
                    "steady_gain_l1_mean": sim_a["steady_gain_l1_mean"],
                    "lambda_min_xi": sim_a["lambda_min_xi"],
                    "reprogrammed_frac": sim_a["reprogrammed_frac"],
                    "control_energy": sim_a["control_energy"],
                })

        # Theorem 4: 3-Pathway Coupled Vector Pinning Control at B=2.0%, beta=1.0, eta=0.08 (5 seeds)
        k_mp = k_abl
        det_mp = select_pins_baselines(
            W_lr, coords, role_idx, role_names, x_state, budget_k=k_mp, seed=42,
            precomputed_fiedler=fiedler_scores, gpu_cache=gpu_cache,
        )
        for s_name in ["OutDegree_Excl18", "OutDegree_Centrality", "Fiedler_Spectral_Pinning", "CellChat_LR_Hub", "Tumor_Core_Seeding"]:
            sim_m = simulate_multipathway_dynamics(
                W_lr, X3_0, det_mp[s_name], K_path=DEFAULT_K_PATH, x_ref_vec=healthy_ref_3d,
                alpha=UNIFIED_ALPHA, beta=UNIFIED_BETA, eta=UNIFIED_ETA, pin_gain=UNIFIED_GAIN,
                steps=35, gpu_cache=gpu_cache,
            )
            multi_rows.append({
                "cohort": cname, "budget_pct": 2.0, "method": s_name, "seed": 42,
                "reprog_tumor": sim_m["reprog_tumor"],
                "reprog_immune": sim_m["reprog_immune"],
                "reprog_caf": sim_m["reprog_caf"],
                "reprog_joint": sim_m["reprog_joint"],
                "mean_state_norm_final": sim_m["mean_state_norm_final"],
                "control_energy": sim_m["control_energy"],
                "select_time_s": np.nan,
            })
        for sd in MULTIPATHWAY_SEEDS_5:
            t0_m = time.perf_counter()
            pins_blk, _ = select_pins_block_spic_mas(
                W_lr, coords, DEFAULT_K_PATH, budget_k=k_mp, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                n_probes=24, n_rounds=8, exclusion_radius_um=18.0, seed=sd, gpu_cache=gpu_cache,
            )
            dt_blk = time.perf_counter() - t0_m
            base_m = select_pins_baselines(
                W_lr, coords, role_idx, role_names, x_state, budget_k=k_mp, seed=sd, include_fiedler=False,
            )
            for s_name, p_idx, stime in [
                ("Block-SPIC-MAS", pins_blk, dt_blk),
                ("Uniform_Spatial_Grid", base_m["Uniform_Spatial_Grid"], np.nan),
                ("Random_Pinning", base_m["Random_Pinning"], np.nan),
            ]:
                sim_m = simulate_multipathway_dynamics(
                    W_lr, X3_0, p_idx, K_path=DEFAULT_K_PATH, x_ref_vec=healthy_ref_3d,
                    alpha=UNIFIED_ALPHA, beta=UNIFIED_BETA, eta=UNIFIED_ETA, pin_gain=UNIFIED_GAIN,
                    steps=35, gpu_cache=gpu_cache,
                )
                multi_rows.append({
                    "cohort": cname, "budget_pct": 2.0, "method": s_name, "seed": sd,
                    "reprog_tumor": sim_m["reprog_tumor"],
                    "reprog_immune": sim_m["reprog_immune"],
                    "reprog_caf": sim_m["reprog_caf"],
                    "reprog_joint": sim_m["reprog_joint"],
                    "mean_state_norm_final": sim_m["mean_state_norm_final"],
                    "control_energy": sim_m["control_energy"],
                    "select_time_s": stime,
                })

        # Theorem 3 5-Family Networked Control Robustness (B=2.0%, beta=1.0, eta=0.08) + (g, beta) Pareto Grid
        if cname in ROBUSTNESS_COHORTS:
            k_rob = k_abl
            clean_spic_set = set(nom_pins_2pct["SPIC-MAS"].tolist())
            rob_methods = ["SPIC-MAS", "OutDegree_Excl18", "Fiedler_Spectral_Pinning", "Random_Pinning"]

            graph_pert_specs = (
                [("weight_noise", w_bnd, False) for w_bnd in [0.0, 0.10, 0.20, 0.30]]
                + [("edge_drop_unnorm", ed, False) for ed in [0.0, 0.10, 0.20, 0.30, 0.40]]
                + [("edge_drop_renorm", ed, True) for ed in [0.0, 0.10, 0.20, 0.30, 0.40]]
            )
            for p_type, sev, renorm in graph_pert_specs:
                for sd in ROBUSTNESS_SEEDS_5:
                    if sev == 0.0:
                        W_p, dW_inf = W_lr, 0.0
                        cache_p = gpu_cache
                    elif p_type == "weight_noise":
                        W_p, dW_inf = perturb_lr_graph(
                            W_lr, coords, X, genes, uniform_weight_bound=sev, renormalize=False, seed=sd,
                        )
                        cache_p = build_gpu_graph_cache(W_p, eta=UNIFIED_ETA, device=str(dev))
                    else:
                        W_p, dW_inf = perturb_lr_graph(
                            W_lr, coords, X, genes, edge_drop_rate=sev, renormalize=renorm, seed=sd,
                        )
                        cache_p = build_gpu_graph_cache(W_p, eta=UNIFIED_ETA, device=str(dev))

                    pins_p_spic, _ = select_pins_spic_mas(
                        W_p, coords, budget_k=k_rob, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                        n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd, gpu_cache=cache_p,
                    )
                    base_p = select_pins_baselines(
                        W_p, coords, role_idx, role_names, x_state, budget_k=k_rob, seed=sd,
                        include_fiedler=True, gpu_cache=cache_p,
                    )
                    cand_map = {
                        "SPIC-MAS": pins_p_spic,
                        "OutDegree_Excl18": base_p["OutDegree_Excl18"],
                        "Fiedler_Spectral_Pinning": base_p["Fiedler_Spectral_Pinning"],
                        "Random_Pinning": base_p["Random_Pinning"],
                    }
                    for m_name in rob_methods:
                        p_m = cand_map[m_name]
                        sim_p = simulate_pinned_tme_dynamics(
                            W_p, x_state, p_m, x_ref=healthy_ref, alpha=UNIFIED_ALPHA,
                            pin_gain=UNIFIED_GAIN, steps=35, beta=UNIFIED_BETA, eta=UNIFIED_ETA,
                            compute_lobpcg=True, gpu_cache=cache_p,
                        )
                        sim_clean_m = nom_clean_sims[m_name]
                        clean_m_set = set(nom_pins_2pct[m_name].tolist())
                        pset = set(p_m.tolist())
                        jacc = len(clean_m_set & pset) / max(1, len(clean_m_set | pset))
                        robust_rows.append({
                            "cohort": cname,
                            "perturb_type": p_type,
                            "severity": float(sev),
                            "method": m_name,
                            "seed": sd,
                            "delta_w_linf": float(dW_inf),
                            "theorem3_sens_bound": float(dW_inf / UNIFIED_ETA),
                            "pin_jaccard_vs_clean": float(jacc),
                            "harmonic_resolvent_margin": float(sim_p["harmonic_resolvent_margin"]),
                            "mu_res_retention": float(sim_p["harmonic_resolvent_margin"] / max(1e-8, sim_clean_m["harmonic_resolvent_margin"])),
                            "resolvent_trace_per_cell": float(sim_p["resolvent_trace_per_cell"]),
                            "lambda_min_xi": float(sim_p["lambda_min_xi"]),
                            "lambda_xi_retention": float(sim_p["lambda_min_xi"] / max(1e-8, sim_clean_m["lambda_min_xi"])),
                            "reprogrammed_frac": float(sim_p["reprogrammed_frac"]),
                            "reprog_retention": float(sim_p["reprogrammed_frac"] / max(1e-8, sim_clean_m["reprogrammed_frac"])),
                            "control_energy": float(sim_p["control_energy"]),
                        })
                    if sev > 0.0:
                        del cache_p, W_p

            # Actuator / Pin Dropout Failure (10%..50% of selected pins fail)
            for p_fail in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]:
                for sd in ROBUSTNESS_SEEDS_5:
                    rng_drop = np.random.default_rng(1000 * sd + int(round(p_fail * 100)))
                    for m_name in rob_methods:
                        p_nom = nom_pins_2pct[m_name]
                        if p_fail <= 0.0:
                            p_active = p_nom
                        else:
                            n_keep = max(1, int(round((1.0 - p_fail) * len(p_nom))))
                            p_active = rng_drop.choice(p_nom, size=n_keep, replace=False)
                        sim_drop = simulate_pinned_tme_dynamics(
                            W_lr, x_state, p_active, x_ref=healthy_ref, alpha=UNIFIED_ALPHA,
                            pin_gain=UNIFIED_GAIN, steps=35, beta=UNIFIED_BETA, eta=UNIFIED_ETA,
                            compute_lobpcg=True, gpu_cache=gpu_cache,
                        )
                        sim_clean_m = nom_clean_sims[m_name]
                        robust_rows.append({
                            "cohort": cname,
                            "perturb_type": "pin_dropout",
                            "severity": float(p_fail),
                            "method": m_name,
                            "seed": sd,
                            "delta_w_linf": float(p_fail),
                            "theorem3_sens_bound": 0.0,
                            "pin_jaccard_vs_clean": float(len(p_active) / max(1, len(p_nom))),
                            "harmonic_resolvent_margin": float(sim_drop["harmonic_resolvent_margin"]),
                            "mu_res_retention": float(sim_drop["harmonic_resolvent_margin"] / max(1e-8, sim_clean_m["harmonic_resolvent_margin"])),
                            "resolvent_trace_per_cell": float(sim_drop["resolvent_trace_per_cell"]),
                            "lambda_min_xi": float(sim_drop["lambda_min_xi"]),
                            "lambda_xi_retention": float(sim_drop["lambda_min_xi"] / max(1e-8, sim_clean_m["lambda_min_xi"])),
                            "reprogrammed_frac": float(sim_drop["reprogrammed_frac"]),
                            "reprog_retention": float(sim_drop["reprogrammed_frac"] / max(1e-8, sim_clean_m["reprogrammed_frac"])),
                            "control_energy": float(sim_drop["control_energy"]),
                        })

            # Spatial Coordinate Segmentation Jitter (5..20 um) evaluated across ALL 4 methods!
            for jit in [0.0, 5.0, 10.0, 20.0]:
                for sd in ROBUSTNESS_SEEDS_5:
                    if jit == 0.0:
                        W_j, dW_j = W_lr, 0.0
                        cache_j = gpu_cache
                        coords_j = coords
                    else:
                        rng_j = np.random.default_rng(sd + 700 + int(jit))
                        coords_j = coords + rng_j.normal(0.0, jit, size=coords.shape).astype(np.float32)
                        W_j, _, _ = build_spatial_lr_operator(coords_j, X, genes, k_neighbors=16, radius_um=50.0)
                        diff = (W_j - W_lr).tocsr()
                        diff.data = np.abs(diff.data)
                        dW_j = float(np.max(np.asarray(diff.sum(axis=1)).ravel()))
                        cache_j = build_gpu_graph_cache(W_j, eta=UNIFIED_ETA, device=str(dev))

                    pins_j_spic, _ = select_pins_spic_mas(
                        W_j, coords_j, budget_k=k_rob, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                        n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd, gpu_cache=cache_j,
                    )
                    base_j = select_pins_baselines(
                        W_j, coords_j, role_idx, role_names, x_state, budget_k=k_rob, seed=sd,
                        include_fiedler=True, gpu_cache=cache_j,
                    )
                    cand_j = {
                        "SPIC-MAS": pins_j_spic,
                        "OutDegree_Excl18": base_j["OutDegree_Excl18"],
                        "Fiedler_Spectral_Pinning": base_j["Fiedler_Spectral_Pinning"],
                        "Random_Pinning": base_j["Random_Pinning"],
                    }
                    for m_name in rob_methods:
                        p_jm = cand_j[m_name]
                        # Evaluate pins selected from noisy coordinates on the true physical tissue graph W_lr
                        sim_j = simulate_pinned_tme_dynamics(
                            W_lr, x_state, p_jm, x_ref=healthy_ref, alpha=UNIFIED_ALPHA,
                            pin_gain=UNIFIED_GAIN, steps=35, beta=UNIFIED_BETA, eta=UNIFIED_ETA,
                            compute_lobpcg=True, gpu_cache=gpu_cache,
                        )
                        sim_clean_m = nom_clean_sims[m_name]
                        clean_m_set = set(nom_pins_2pct[m_name].tolist())
                        pset_j = set(p_jm.tolist())
                        jacc_j = len(clean_m_set & pset_j) / max(1, len(clean_m_set | pset_j))
                        robust_rows.append({
                            "cohort": cname,
                            "perturb_type": "coord_jitter",
                            "severity": float(jit),
                            "method": m_name,
                            "seed": sd,
                            "delta_w_linf": float(dW_j),
                            "theorem3_sens_bound": float(dW_j / UNIFIED_ETA),
                            "pin_jaccard_vs_clean": float(jacc_j),
                            "harmonic_resolvent_margin": float(sim_j["harmonic_resolvent_margin"]),
                            "mu_res_retention": float(sim_j["harmonic_resolvent_margin"] / max(1e-8, sim_clean_m["harmonic_resolvent_margin"])),
                            "resolvent_trace_per_cell": float(sim_j["resolvent_trace_per_cell"]),
                            "lambda_min_xi": float(sim_j["lambda_min_xi"]),
                            "lambda_xi_retention": float(sim_j["lambda_min_xi"] / max(1e-8, sim_clean_m["lambda_min_xi"])),
                            "reprogrammed_frac": float(sim_j["reprogrammed_frac"]),
                            "reprog_retention": float(sim_j["reprogrammed_frac"] / max(1e-8, sim_clean_m["reprogrammed_frac"])),
                            "control_energy": float(sim_j["control_energy"]),
                        })
                    if jit > 0.0:
                        del cache_j, W_j

            # 6 x 4 (pin_gain, beta) Pareto sweep at 2.0% budget
            for g_val in [0.5, 1.0, 2.0, 2.5, 4.0, 6.0]:
                pins_g, _ = select_pins_spic_mas(
                    W_lr, coords, budget_k=k_rob, pin_gain=g_val, eta=UNIFIED_ETA,
                    n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=42, gpu_cache=gpu_cache,
                )
                for beta_val in [0.8, 1.0, 1.2, 1.5]:
                    cert_p = compute_contraction_certificate(
                        W_lr, pins_g, alpha=UNIFIED_ALPHA, beta=beta_val, pin_gain=g_val, eta=UNIFIED_ETA, gpu_cache=gpu_cache,
                    )
                    sim_p = simulate_pinned_tme_dynamics(
                        W_lr, x_state, pins_g, x_ref=healthy_ref, alpha=UNIFIED_ALPHA, pin_gain=g_val,
                        steps=35, beta=beta_val, eta=UNIFIED_ETA, compute_lobpcg=True, gpu_cache=gpu_cache,
                    )
                    pareto_rows.append({
                        "cohort": cname,
                        "budget_pct": 2.0,
                        "pin_gain": g_val,
                        "beta": beta_val,
                        "harmonic_resolvent_margin": sim_p["harmonic_resolvent_margin"],
                        "lambda_min_xi": sim_p["lambda_min_xi"],
                        "reprogrammed_frac": sim_p["reprogrammed_frac"],
                        "control_energy": sim_p["control_energy"],
                        "mu_inf_weighted": cert_p["mu_inf_weighted"],
                        "iss_gain_weighted": cert_p["iss_gain_weighted"],
                    })

        # Theorem 2 + Spectral Solver Accuracy Verification on N=1,200 Crop (k=60, 10 seeds)
        if cname == "Breast_Cancer_Rep1":
            center = np.median(coords, axis=0)
            dist_c = np.linalg.norm(coords - center[None, :], axis=1)
            crop_idx = np.argsort(dist_c)[:1200]
            Wc_lr, _, _ = build_spatial_lr_operator(coords[crop_idx], X[crop_idx], genes, k_neighbors=16, radius_um=50.0)
            crop_cache = build_gpu_graph_cache(Wc_lr, eta=UNIFIED_ETA, device=str(dev))
            tr0_crop = compute_exact_resolvent_trace(Wc_lr, np.array([], dtype=np.int64), pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA)
            pins_exact = select_pins_exact_resolvent(Wc_lr, budget_k=60, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA)
            tr_exact_gold = compute_exact_resolvent_trace(Wc_lr, pins_exact, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA)
            exact_set = set(pins_exact.tolist())

            xi_np = crop_cache["xi"].cpu().numpy()
            W_sc = sp.diags(np.sqrt(xi_np)) @ Wc_lr @ sp.diags(1.0 / np.sqrt(xi_np))
            S_off_exact = 0.5 * (W_sc + W_sc.T)

            for n_pr in [8, 16, 32, 48, 64, 96, 128, 192]:
                for sd in range(10):
                    pins_h, h_info = select_pins_spic_mas(
                        Wc_lr, coords[crop_idx], budget_k=60, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                        n_probes=n_pr, n_rounds=8, exclusion_radius_um=0.0, seed=sd, gpu_cache=crop_cache,
                    )
                    tr_true_of_h = compute_exact_resolvent_trace(Wc_lr, pins_h, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA)
                    tr_est_h = float(h_info["resolvent_trace"][-1])
                    rel_err = abs(tr_est_h - tr_true_of_h) / max(1e-8, tr_true_of_h)
                    gap_pct = (tr_true_of_h - tr_exact_gold) / max(1e-8, tr0_crop - tr_exact_gold) * 100.0
                    jacc_ex = len(exact_set & set(pins_h.tolist())) / max(1, len(exact_set | set(pins_h.tolist())))

                    d_p = np.zeros(1200)
                    d_p[pins_h] = UNIFIED_GAIN
                    S_exact = (1.0 + UNIFIED_ETA) * sp.eye(1200, format="csr") + sp.diags(d_p) - S_off_exact
                    lam_eigsh = float(spla.eigsh(S_exact, k=1, which="SA", return_eigenvectors=False)[0])
                    eval_m = evaluate_grounded_resolvent_metrics(
                        Wc_lr, pins_h, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                        eval_seed=2026, compute_lobpcg=True, gpu_cache=crop_cache,
                    )
                    rel_eig_err = abs(eval_m["lambda_min_xi"] - lam_eigsh) / max(1e-8, lam_eigsh)
                    hutch_rows.append({
                        "n_cells_crop": 1200,
                        "budget_k": 60,
                        "n_probes": n_pr,
                        "seed": sd,
                        "tr0": tr0_crop,
                        "tr_exact_gold": tr_exact_gold,
                        "tr_exact_of_spic": tr_true_of_h,
                        "tr_hutch_est": tr_est_h,
                        "rel_trace_error": rel_err,
                        "suboptimality_gap_pct": gap_pct,
                        "pin_jaccard_vs_exact": jacc_ex,
                        "lambda_min_xi_eigsh": lam_eigsh,
                        "lambda_min_xi_lobpcg": eval_m["lambda_min_xi"],
                        "rel_eig_error": rel_eig_err,
                    })
            del crop_cache

    del gpu_cache, X, coords, X3_0, W_lr, W_iso
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Worker done] {cname}: N={n_cells:,}, |E|={cohort_row['n_edges']:,} in {time.perf_counter() - tc0:.1f}s", flush=True)
    return {
        "cohort": cname,
        "cohort_row": cohort_row,
        "dyn_val_rows": dyn_val_rows,
        "transfer_rows": transfer_rows,
        "pin_rows": pin_rows,
        "pin_seed_rows": pin_seed_rows,
        "ablation_rows": ablation_rows,
        "niche_rows": niche_rows,
        "contract_rows": contract_rows,
        "multi_rows": multi_rows,
        "robust_rows": robust_rows,
        "pareto_rows": pareto_rows,
        "hutch_rows": hutch_rows,
    }


def _query_nvidia_smi() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return res.stdout.strip()
    except Exception:
        return "unavailable"


def main() -> None:
    t_start = time.perf_counter()
    enable_a100_tf32()
    work_dir = Path(os.environ.get("SPIC_WORK_DIR", "/content/p4")) if Path("/content").exists() else Path(__file__).resolve().parents[1]
    data_dir = _choose_data_dir(work_dir)
    out_dir = work_dir / "results_v3"
    weights_dir = work_dir / "weights_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    dev = get_device()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== [SPIC-MAS v3] Device: {dev} | GPU: {gpu_name} | data_dir={data_dir} ===", flush=True)

    tp0 = time.perf_counter()
    _prefetch_all_cohorts(data_dir)
    print(f"  [Prefetch] All 12 cohorts ready in {time.perf_counter() - tp0:.1f}s", flush=True)

    # Phase A: Healthy reference states (Healthy_Lung + Healthy_Colon 25th percentile)
    healthy_q25_scalar: List[float] = []
    healthy_q25_3d: List[np.ndarray] = []
    for hc in ["Healthy_Lung", "Healthy_Colon"]:
        Xh, _, gh, _ = load_xenium_cohort(hc, data_dir)
        _, _, xh = annotate_tme_agents(Xh, gh)
        Xh3, _ = annotate_multipathway_state(Xh, gh)
        q_s = float(np.quantile(xh, 0.25))
        q_3 = np.quantile(Xh3, 0.25, axis=0).astype(np.float32)
        healthy_q25_scalar.append(q_s)
        healthy_q25_3d.append(q_3)
        del Xh, xh, Xh3
        gc.collect()

    healthy_ref = float(np.mean(healthy_q25_scalar))
    healthy_ref_3d = np.mean(np.stack(healthy_q25_3d, axis=0), axis=0).astype(np.float32)
    print(f"  [Combined Healthy Reference] x_ref={healthy_ref:.4f}, x_ref_3d={np.round(healthy_ref_3d, 4)}", flush=True)

    # Phase B: Cross-organ source transfer Ridge fits
    transfer_models: Dict[str, Dict[str, Ridge]] = {}
    for src_name in TRANSFER_SOURCES:
        Xs, cs, gs, _ = load_xenium_cohort(src_name, data_dir)
        _, _, xs = annotate_tme_agents(Xs, gs)
        Ws_lr, Ws_iso, _ = build_spatial_lr_operator(cs, Xs, gs, k_neighbors=16, radius_um=50.0)
        reg_lr = Ridge(alpha=1.0).fit((Ws_lr @ xs).reshape(-1, 1), xs)
        reg_iso = Ridge(alpha=1.0).fit((Ws_iso @ xs).reshape(-1, 1), xs)
        transfer_models[src_name] = {"SPIC_MAS_LR_Transfer": reg_lr, "Isotropic_Spatial_Transfer": reg_iso}
        del Xs, cs, xs, Ws_lr, Ws_iso
        gc.collect()

    # Phase C: Parallel cohort sweep with v3 checkpointing
    cache_dir = out_dir / "_cohort_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_by_cohort: Dict[str, dict] = {}
    pending_args = []
    for cname in ALL_COHORTS:
        ck_path = cache_dir / f"{cname}.pkl"
        if ck_path.is_file():
            with open(ck_path, "rb") as fh:
                results_by_cohort[cname] = pickle.load(fh)
            print(f"[Cache hit] Loaded {cname}", flush=True)
        else:
            pending_args.append((cname, data_dir, weights_dir, healthy_ref, healthy_ref_3d, transfer_models))

    n_workers = int(os.environ.get("SPIC_WORKERS", "3"))
    if pending_args:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            futs = {pool.submit(_process_single_cohort, a): a[0] for a in pending_args}
            for fut in cf.as_completed(futs):
                res = fut.result()
                cn = str(res["cohort"])
                results_by_cohort[cn] = res
                with open(cache_dir / f"{cn}.pkl", "wb") as fh:
                    pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)

    cohort_rows: List[dict] = []
    dyn_val_rows: List[dict] = []
    transfer_rows: List[dict] = []
    pin_rows: List[dict] = []
    pin_seed_rows: List[dict] = []
    ablation_rows: List[dict] = []
    niche_rows: List[dict] = []
    contract_rows: List[dict] = []
    multi_rows: List[dict] = []
    robust_rows: List[dict] = []
    pareto_rows: List[dict] = []
    hutch_rows: List[dict] = []

    for cname in ALL_COHORTS:
        res = results_by_cohort[cname]
        cohort_rows.append(res["cohort_row"])
        dyn_val_rows.extend(res["dyn_val_rows"])
        transfer_rows.extend(res["transfer_rows"])
        pin_rows.extend(res["pin_rows"])
        pin_seed_rows.extend(res["pin_seed_rows"])
        ablation_rows.extend(res["ablation_rows"])
        niche_rows.extend(res["niche_rows"])
        contract_rows.extend(res["contract_rows"])
        multi_rows.extend(res["multi_rows"])
        robust_rows.extend(res["robust_rows"])
        pareto_rows.extend(res["pareto_rows"])
        hutch_rows.extend(res["hutch_rows"])

    # Phase D: Single Spatially Stitched Connected 1,000,000-Cell Graph Scaling Benchmark
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gpu_util_before_scaling = _query_nvidia_smi()

    # Stitch Brain_GBM (815,033) + Colon_Cancer spatial slice (184,967) with 15 um boundary overlap -> 1 single connected 1M graph
    X_gbm, c_gbm, g_gbm, _ = load_xenium_cohort("Brain_GBM", data_dir)
    X_col, c_col, g_col, _ = load_xenium_cohort("Colon_Cancer", data_dir)
    shared_genes = [g for g in g_gbm if g in set(g_col)]
    gbm_idx = [g_gbm.index(g) for g in shared_genes]
    col_idx = [g_col.index(g) for g in shared_genes]

    need_col = 1_000_000 - len(X_gbm)
    col_take = np.argsort(c_col[:, 0])[:need_col]
    c_col_sub = c_col[col_take].copy()
    c_gbm_norm = c_gbm.copy()
    c_gbm_norm[:, 0] -= float(c_gbm_norm[:, 0].min())
    c_gbm_norm[:, 1] -= float(c_gbm_norm[:, 1].min())
    # Align Colon_Cancer left seam 15 um inside Brain_GBM right boundary so spatial k-NN connects across the seam
    c_col_sub[:, 0] = c_col_sub[:, 0] - float(c_col_sub[:, 0].min()) + float(c_gbm_norm[:, 0].max()) - 15.0
    c_col_sub[:, 1] = c_col_sub[:, 1] - float(c_col_sub[:, 1].min()) + float(np.median(c_gbm_norm[:, 1]) - np.median(c_col_sub[:, 1]))

    coords_all = np.vstack([c_gbm_norm, c_col_sub]).astype(np.float32)
    X_all = np.vstack([X_gbm[:, gbm_idx], X_col[col_take][:, col_idx]]).astype(np.float32)
    n_gbm = len(X_gbm)
    del X_gbm, c_gbm, X_col, c_col
    gc.collect()

    W_all, _, _ = build_spatial_lr_operator(coords_all, X_all, shared_genes, k_neighbors=16, radius_um=50.0)
    del X_all
    gc.collect()

    w_coo = W_all.tocoo()
    n_cross_seam_edges = int(np.sum(((w_coo.row < n_gbm) & (w_coo.col >= n_gbm)) | ((w_coo.row >= n_gbm) & (w_coo.col < n_gbm))))
    del w_coo
    print(
        f"\n=== [SPIC-MAS v3] Connected Stitched 1M Scaling (N={W_all.shape[0]:,}, |E|={W_all.nnz:,}, seam_edges={n_cross_seam_edges:,}) | util={gpu_util_before_scaling} ===",
        flush=True,
    )

    # Order cells radially from seam center so prefixes 10k..1M form connected spatial crops
    seam_pt = np.array([float(c_gbm_norm[:, 0].max()), float(np.median(c_gbm_norm[:, 1]))], dtype=np.float32)
    rad_order = np.argsort(np.linalg.norm(coords_all - seam_pt[None, :], axis=1))
    coords_ord = coords_all[rad_order]
    W_ord = W_all[rad_order, :][:, rad_order].tocsr()
    del coords_all, W_all
    gc.collect()

    # Warmup
    W_warm = W_ord[:10000, :10000].tocsr()
    _ = select_pins_spic_mas(W_warm, coords_ord[:10000], budget_k=200, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA, n_probes=48, n_rounds=10)
    _ = select_pins_block_spic_mas(W_warm, coords_ord[:10000], DEFAULT_K_PATH, budget_k=200, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA, n_probes=24, n_rounds=8)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    del W_warm

    scale_rows: List[dict] = []
    for n_ex in [500, 1000, 2000, 3000]:
        W_ex = W_ord[:n_ex, :n_ex].tocsr()
        k_ex = max(10, int(0.02 * n_ex))
        ts_ex = time.perf_counter()
        _ = select_pins_exact_resolvent(W_ex, budget_k=k_ex, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA)
        el_ex = time.perf_counter() - ts_ex
        dense_mb = float((2.0 * n_ex * n_ex * 8.0) / 1e6)
        scale_rows.append({
            "cohort": "Stitched_Connected_Xenium_1M",
            "solver": "Exact_Sherman_Morrison",
            "n_cells": int(n_ex),
            "n_edges": int(W_ex.nnz),
            "runtime_s": el_ex,
            "vram_mb": dense_mb,
        })

    for n_sub in [10000, 25000, 50000, 100000, 250000, 500000, 750000, 1000000]:
        Ws = W_ord[:n_sub, :n_sub].tocsr()
        cs_sub = coords_ord[:n_sub]
        k_s = max(10, int(0.02 * n_sub))
        for solver_kind in ["Scalar_SPIC_MAS", "Block_3Ch_SPIC_MAS"]:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            ts = time.perf_counter()
            if solver_kind == "Scalar_SPIC_MAS":
                _, _ = select_pins_spic_mas(
                    Ws, cs_sub, budget_k=k_s, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                    n_probes=48, n_rounds=10, exclusion_radius_um=18.0,
                )
            else:
                _, _ = select_pins_block_spic_mas(
                    Ws, cs_sub, DEFAULT_K_PATH, budget_k=k_s, pin_gain=UNIFIED_GAIN, eta=UNIFIED_ETA,
                    n_probes=24, n_rounds=8, exclusion_radius_um=18.0,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            el = time.perf_counter() - ts
            vram_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
            scale_rows.append({
                "cohort": "Stitched_Connected_Xenium_1M",
                "solver": solver_kind,
                "n_cells": int(n_sub),
                "n_edges": int(Ws.nnz),
                "runtime_s": el,
                "vram_mb": vram_mb,
            })
            print(f"  [Scaling {solver_kind} N={n_sub:,}] edges={Ws.nnz:,}, time={el:.3f}s, vram={vram_mb:.1f} MB", flush=True)
    gpu_util_after_scaling = _query_nvidia_smi()
    del W_ord, coords_ord
    gc.collect()

    # Phase E: Rigorous n=10 Independent-Cohort Wilcoxon Exact + BH-FDR (NO n=50 Pseudo-Replication!)
    df_pin = pd.DataFrame(pin_rows)
    stat_rows: List[dict] = []
    sp_df = df_pin[df_pin["method"] == "SPIC-MAS"].set_index(["cohort", "budget_pct"])
    metrics_specs = [
        ("harmonic_resolvent_margin", "greater"),
        ("resolvent_trace_per_cell", "less"),
        ("steady_gain_l1_mean", "less"),
        ("lambda_min_xi", "greater"),
        ("reprogrammed_frac", "greater"),
        ("control_energy", "less"),
    ]
    baselines_cmp = [m for m in ALL_METHODS_12 if m != "SPIC-MAS"]
    for base_m in baselines_cmp:
        b_df = df_pin[df_pin["method"] == base_m].set_index(["cohort", "budget_pct"]).reindex(sp_df.index)
        for metric, alt in metrics_specs:
            # Cohort-level summary across budgets: n = 10 strictly independent cancer slides
            sp_coh = sp_df[metric].groupby(level="cohort").mean().reindex(CANCER_COHORTS)
            b_coh = b_df[metric].groupby(level="cohort").mean().reindex(CANCER_COHORTS)
            d_coh = (sp_coh - b_coh).to_numpy(dtype=np.float64)
            try:
                _, p_coh = wilcoxon(sp_coh.to_numpy(), b_coh.to_numpy(), alternative=alt, method="exact")
            except ValueError:
                p_coh = 1.0

            p_by_b: Dict[float, float] = {}
            wins_by_b: Dict[float, int] = {}
            for b_pct in [0.5, 1.0, 2.0, 5.0, 10.0]:
                sv = sp_df.xs(b_pct, level="budget_pct").reindex(CANCER_COHORTS)[metric].to_numpy(dtype=np.float64)
                bv = b_df.xs(b_pct, level="budget_pct").reindex(CANCER_COHORTS)[metric].to_numpy(dtype=np.float64)
                try:
                    _, p_b = wilcoxon(sv, bv, alternative=alt, method="exact")
                except ValueError:
                    p_b = 1.0
                p_by_b[b_pct] = float(p_b)
                wins_by_b[b_pct] = int(np.sum((sv - bv) > 0) if alt == "greater" else np.sum((sv - bv) < 0))

            d_grid = (sp_df[metric] - b_df[metric]).to_numpy(dtype=np.float64)
            stat_rows.append({
                "baseline": base_m,
                "metric": metric,
                "n_independent_cohorts": len(CANCER_COHORTS),
                "spic_mean_all": float(sp_coh.mean()),
                "base_mean_all": float(b_coh.mean()),
                "mean_diff_all": float(np.mean(d_coh)),
                "cohort_wins_of_10": int(np.sum(d_coh > 0) if alt == "greater" else np.sum(d_coh < 0)),
                "grid_wins_of_50": int(np.sum(d_grid > 0) if alt == "greater" else np.sum(d_grid < 0)),
                "wins_b2_of_10": wins_by_b[2.0],
                "wins_b10_of_10": wins_by_b[10.0],
                "p_wilcoxon_cohort_n10": float(p_coh),
                "p_wilcoxon_b05_n10": p_by_b[0.5],
                "p_wilcoxon_b1_n10": p_by_b[1.0],
                "p_wilcoxon_b2_n10": p_by_b[2.0],
                "p_wilcoxon_b5_n10": p_by_b[5.0],
                "p_wilcoxon_b10_n10": p_by_b[10.0],
            })
    df_stats = pd.DataFrame(stat_rows)
    # Apply BH-FDR per metric across the 11 baselines (strictly independent family per metric)
    for col_in, col_out in [
        ("p_wilcoxon_cohort_n10", "q_bh_cohort_n10"),
        ("p_wilcoxon_b2_n10", "q_bh_b2_n10"),
        ("p_wilcoxon_b10_n10", "q_bh_b10_n10"),
    ]:
        df_stats[col_out] = 1.0
        for m_name, _ in metrics_specs:
            mask = df_stats["metric"] == m_name
            df_stats.loc[mask, col_out] = bh_fdr(df_stats.loc[mask, col_in].to_numpy())

    # Write all 14 CSVs + environment JSON
    pd.DataFrame(cohort_rows).to_csv(out_dir / "xenium_cohorts_summary_v3.csv", index=False)
    pd.DataFrame(dyn_val_rows).to_csv(out_dir / "spatial_dynamics_validation_v3.csv", index=False)
    pd.DataFrame(transfer_rows).to_csv(out_dir / "cross_organ_transfer_v3.csv", index=False)
    df_pin.to_csv(out_dir / "pinning_budget_benchmark_v3.csv", index=False)
    pd.DataFrame(pin_seed_rows).to_csv(out_dir / "pinning_budget_seeds_v3.csv", index=False)
    df_stats.to_csv(out_dir / "pinning_stats_v3.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(out_dir / "ablation_components_v3.csv", index=False)
    pd.DataFrame(niche_rows).to_csv(out_dir / "niche_interface_enrichment_v3.csv", index=False)
    pd.DataFrame(contract_rows).to_csv(out_dir / "contraction_certificates_v3.csv", index=False)
    pd.DataFrame(multi_rows).to_csv(out_dir / "multipathway_pinning_v3.csv", index=False)
    pd.DataFrame(robust_rows).to_csv(out_dir / "robustness_perturbation_v3.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(out_dir / "pareto_hyperparam_grid_v3.csv", index=False)
    pd.DataFrame(hutch_rows).to_csv(out_dir / "hutchinson_concentration_v3.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(out_dir / "hutchinson_scaling_v3.csv", index=False)

    total_cells = int(sum(r["n_cells"] for r in cohort_rows))
    total_edges = int(sum(r["n_edges"] for r in cohort_rows))
    env_info = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "tf32_enabled": bool(torch.cuda.is_available()),
        "num_workers": n_workers,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "data_dir_used": str(data_dir),
        "unified_params": {
            "alpha": UNIFIED_ALPHA,
            "beta": UNIFIED_BETA,
            "eta": UNIFIED_ETA,
            "pin_gain": UNIFIED_GAIN,
            "dt": 0.25,
            "steps": 35,
        },
        "n_stochastic_seeds": len(STOCHASTIC_SEEDS_10),
        "n_cohorts": len(cohort_rows),
        "n_cancer_cohorts": len(CANCER_COHORTS),
        "total_cells": total_cells,
        "total_edges": total_edges,
        "stitched_1m_cross_seam_edges": n_cross_seam_edges,
        "healthy_ref_scalar": healthy_ref,
        "healthy_ref_3d": healthy_ref_3d.tolist(),
        "gpu_util_before_scaling": gpu_util_before_scaling,
        "gpu_util_after_scaling": gpu_util_after_scaling,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "environment_v3.json").write_text(json.dumps(env_info, indent=2))
    print(f"\n=== [SPIC-MAS v3 COMPLETE] {total_cells:,} cells | {total_edges:,} edges | {env_info['total_wall_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
