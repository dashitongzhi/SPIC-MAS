"""Top-journal 4-worker parallel A100 experimental suite for Paper 4 (SPIC-MAS v2) across 12 10x Xenium cohorts."""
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

ALL_METHODS_9 = [
    "SPIC-MAS",
    "OutDegree_Centrality",
    "PageRank_Centrality",
    "CellChat_LR_Hub",
    "Fiedler_Spectral_Pinning",
    "Tumor_Core_Seeding",
    "Immune_Hotspot_Only",
    "Uniform_Spatial_Grid",
    "Random_Pinning",
]

STOCHASTIC_SEEDS_10 = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
MULTIPATHWAY_SEEDS_5 = [42, 43, 44, 45, 46]
ROBUSTNESS_SEEDS_5 = [42, 43, 44, 45, 46]


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted FDR q-values."""
    m = len(pvals)
    if m == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * m / (np.arange(1, m + 1))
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
    alpha: float = 0.35,
    beta: float = 1.0,
    eta: float = 0.08,
    pin_gain: float = 2.5,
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
        steps=steps, beta=beta, eta=eta, gpu_cache=gpu_cache,
    )
    sim2 = simulate_pinned_tme_dynamics(
        W_lr, x2_0, pinned_idx, x_ref=-0.55, alpha=alpha, pin_gain=pin_gain,
        steps=steps, beta=beta, eta=eta, gpu_cache=gpu_cache,
    )
    fin_linf = float(np.max(np.abs(sim1["x_final"] - sim2["x_final"])))
    t_horizon = steps * 0.25
    emp_ratio = fin_linf / max(1e-8, init_linf)
    emp_rate = float(np.log(max(1e-12, emp_ratio)) / t_horizon)
    return emp_ratio, emp_rate


def _process_single_cohort(args: Tuple[str, Path, Path, float, np.ndarray, dict]) -> Dict[str, object]:
    """Worker entrypoint processing one Xenium cohort end-to-end on shared A100 GPU."""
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
    gpu_cache = build_gpu_graph_cache(W_lr, eta=0.08, device=str(dev))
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

        for pct in budgets_pct:
            k_pin = max(10, int(round((pct / 100.0) * n_cells)))
            per_method_runs: Dict[str, List[dict]] = {}
            t_sel_list: List[float] = []
            spic_pin_seed0 = None

            det_pins = select_pins_baselines(
                W_lr, coords, role_idx, role_names, x_state, budget_k=k_pin, seed=42,
                precomputed_fiedler=fiedler_scores, gpu_cache=gpu_cache,
            )
            for s_name in [
                "OutDegree_Centrality",
                "PageRank_Centrality",
                "CellChat_LR_Hub",
                "Fiedler_Spectral_Pinning",
                "Tumor_Core_Seeding",
                "Immune_Hotspot_Only",
            ]:
                p_idx = det_pins[s_name]
                sim = simulate_pinned_tme_dynamics(
                    W_lr, x_state, p_idx, x_ref=healthy_ref, alpha=0.35, pin_gain=2.5,
                    steps=35, beta=1.2, eta=0.0, gpu_cache=gpu_cache,
                )
                per_method_runs[s_name] = [sim]
                pin_seed_rows.append({
                    "cohort": cname, "budget_pct": pct, "k_pins": int(k_pin), "method": s_name, "seed": 42,
                    "lambda_min": sim["lambda_min"], "reprogrammed_frac": sim["reprogrammed_frac"],
                    "antitumor_frac": sim["antitumor_frac"], "mean_state_final": sim["mean_state_final"],
                    "control_energy": sim["control_energy"],
                })
                if pct == 2.0:
                    niche = compute_spatial_niche_enrichment(coords, role_idx, role_names, p_idx)
                    niche_rows.append({"cohort": cname, "budget_pct": pct, "method": s_name, **niche})

            last_base_sd = det_pins
            for sd in STOCHASTIC_SEEDS_10:
                t0 = time.perf_counter()
                pins_spic, _ = select_pins_spic_mas(
                    W_lr, coords, budget_k=k_pin, pin_gain=2.5, eta=0.08,
                    n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd, gpu_cache=gpu_cache,
                )
                t_sel_list.append(time.perf_counter() - t0)
                base_sd = select_pins_baselines(
                    W_lr, coords, role_idx, role_names, x_state, budget_k=k_pin, seed=sd,
                    include_fiedler=False,
                )
                last_base_sd = base_sd
                for s_name, p_idx in [
                    ("SPIC-MAS", pins_spic),
                    ("Uniform_Spatial_Grid", base_sd["Uniform_Spatial_Grid"]),
                    ("Random_Pinning", base_sd["Random_Pinning"]),
                ]:
                    sim = simulate_pinned_tme_dynamics(
                        W_lr, x_state, p_idx, x_ref=healthy_ref, alpha=0.35, pin_gain=2.5,
                        steps=35, beta=1.2, eta=0.0, gpu_cache=gpu_cache,
                    )
                    per_method_runs.setdefault(s_name, []).append(sim)
                    pin_seed_rows.append({
                        "cohort": cname, "budget_pct": pct, "k_pins": int(k_pin), "method": s_name, "seed": sd,
                        "lambda_min": sim["lambda_min"], "reprogrammed_frac": sim["reprogrammed_frac"],
                        "antitumor_frac": sim["antitumor_frac"], "mean_state_final": sim["mean_state_final"],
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
                    "OutDegree_Centrality": det_pins["OutDegree_Centrality"],
                    "Fiedler_Spectral_Pinning": det_pins["Fiedler_Spectral_Pinning"],
                    "Random_Pinning": last_base_sd["Random_Pinning"],
                }
                for m_nom in nom_pins_2pct:
                    nom_clean_sims[m_nom] = per_method_runs[m_nom][0]
                for m_cert, p_cert in [
                    ("Unpinned", np.array([], dtype=np.int64)),
                    ("Random_Pinning", last_base_sd["Random_Pinning"]),
                    ("OutDegree_Centrality", det_pins["OutDegree_Centrality"]),
                    ("Fiedler_Spectral_Pinning", det_pins["Fiedler_Spectral_Pinning"]),
                    ("SPIC-MAS", spic_p0),
                ]:
                    cert = compute_contraction_certificate(
                        W_lr, p_cert, alpha=0.35, beta=1.0, pin_gain=2.5, eta=0.08, gpu_cache=gpu_cache,
                    )
                    emp_ratio, emp_rate = _empirical_contraction_ratio(
                        W_lr, p_cert, alpha=0.35, beta=1.0, eta=0.08, pin_gain=2.5, steps=40, seed=42, gpu_cache=gpu_cache,
                    )
                    contract_rows.append({
                        "cohort": cname, "budget_pct": pct, "method": m_cert,
                        **cert,
                        "empirical_linf_ratio_T10": emp_ratio,
                        "empirical_linf_rate": emp_rate,
                    })

            for s_name in ALL_METHODS_9:
                runs = per_method_runs[s_name]
                pin_rows.append({
                    "cohort": cname,
                    "budget_pct": pct,
                    "k_pins": int(k_pin),
                    "method": s_name,
                    "n_seeds": len(runs),
                    "lambda_min": float(np.mean([r["lambda_min"] for r in runs])),
                    "lambda_min_std": float(np.std([r["lambda_min"] for r in runs])),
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

        # Theorem 4: 3-Pathway Coupled Vector Pinning Control at 2.0% budget (5 seeds)
        k_mp = max(10, int(round(0.02 * n_cells)))
        det_mp = select_pins_baselines(
            W_lr, coords, role_idx, role_names, x_state, budget_k=k_mp, seed=42,
            precomputed_fiedler=fiedler_scores, gpu_cache=gpu_cache,
        )
        for s_name in ["OutDegree_Centrality", "Fiedler_Spectral_Pinning", "CellChat_LR_Hub", "Tumor_Core_Seeding"]:
            sim_m = simulate_multipathway_dynamics(
                W_lr, X3_0, det_mp[s_name], K_path=DEFAULT_K_PATH, x_ref_vec=healthy_ref_3d,
                alpha=0.35, beta=1.2, eta=0.0, pin_gain=2.5, steps=35, gpu_cache=gpu_cache,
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
                W_lr, coords, DEFAULT_K_PATH, budget_k=k_mp, pin_gain=2.5, eta=0.08,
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
                    alpha=0.35, beta=1.2, eta=0.0, pin_gain=2.5, steps=35, gpu_cache=gpu_cache,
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

        # Theorem 3 Networked Control Robustness (weight_noise, edge_drop, pin_dropout, coord_jitter) + (g, beta) Pareto Grid
        if cname in ROBUSTNESS_COHORTS:
            k_rob = max(10, int(round(0.02 * n_cells)))
            eta_val = 0.08
            clean_spic_set = set(nom_pins_2pct["SPIC-MAS"].tolist())
            rob_methods = ["SPIC-MAS", "OutDegree_Centrality", "Fiedler_Spectral_Pinning", "Random_Pinning"]

            # 1) Multiplicative Edge-Weight Uncertainty (+-10%..30%) and 2) Random Edge Dropout (10%..40%)
            graph_pert_specs = (
                [("weight_noise", w_bnd) for w_bnd in [0.0, 0.10, 0.20, 0.30]]
                + [("edge_drop", ed) for ed in [0.0, 0.10, 0.20, 0.30, 0.40]]
            )
            for p_type, sev in graph_pert_specs:
                for sd in ROBUSTNESS_SEEDS_5:
                    if sev == 0.0:
                        W_p, dW_inf = W_lr, 0.0
                        cache_p = gpu_cache
                    elif p_type == "weight_noise":
                        W_p, dW_inf = perturb_lr_graph(
                            W_lr, coords, X, genes, uniform_weight_bound=sev, renormalize=False, seed=sd,
                        )
                        cache_p = build_gpu_graph_cache(W_p, eta=eta_val, device=str(dev))
                    else:
                        W_p, dW_inf = perturb_lr_graph(
                            W_lr, coords, X, genes, edge_drop_rate=sev, renormalize=False, seed=sd,
                        )
                        cache_p = build_gpu_graph_cache(W_p, eta=eta_val, device=str(dev))

                    pins_p_spic, _ = select_pins_spic_mas(
                        W_p, coords, budget_k=k_rob, pin_gain=2.5, eta=eta_val,
                        n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd, gpu_cache=cache_p,
                    )
                    base_p = select_pins_baselines(
                        W_p, coords, role_idx, role_names, x_state, budget_k=k_rob, seed=sd,
                        include_fiedler=True, gpu_cache=cache_p,
                    )
                    cand_map = {
                        "SPIC-MAS": pins_p_spic,
                        "OutDegree_Centrality": base_p["OutDegree_Centrality"],
                        "Fiedler_Spectral_Pinning": base_p["Fiedler_Spectral_Pinning"],
                        "Random_Pinning": base_p["Random_Pinning"],
                    }
                    for m_name in rob_methods:
                        p_m = cand_map[m_name]
                        sim_p = simulate_pinned_tme_dynamics(
                            W_p, x_state, p_m, x_ref=healthy_ref, alpha=0.35, pin_gain=2.5,
                            steps=35, beta=1.2, eta=0.0, gpu_cache=cache_p,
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
                            "theorem3_sens_bound": float(dW_inf / eta_val),
                            "pin_jaccard_vs_clean": float(jacc),
                            "lambda_min_plant": float(sim_p["lambda_min"]),
                            "lambda_retention": float(sim_p["lambda_min"] / max(1e-8, sim_clean_m["lambda_min"])),
                            "reprogrammed_frac": float(sim_p["reprogrammed_frac"]),
                            "reprog_retention": float(sim_p["reprogrammed_frac"] / max(1e-8, sim_clean_m["reprogrammed_frac"])),
                            "control_energy": float(sim_p["control_energy"]),
                        })
                    if sev > 0.0:
                        del cache_p, W_p

            # 3) Actuator / Pin Dropout Failure (10%..50% of selected pins fail at execution)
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
                            W_lr, x_state, p_active, x_ref=healthy_ref, alpha=0.35, pin_gain=2.5,
                            steps=35, beta=1.2, eta=0.0, gpu_cache=gpu_cache,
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
                            "lambda_min_plant": float(sim_drop["lambda_min"]),
                            "lambda_retention": float(sim_drop["lambda_min"] / max(1e-8, sim_clean_m["lambda_min"])),
                            "reprogrammed_frac": float(sim_drop["reprogrammed_frac"]),
                            "reprog_retention": float(sim_drop["reprogrammed_frac"] / max(1e-8, sim_clean_m["reprogrammed_frac"])),
                            "control_energy": float(sim_drop["control_energy"]),
                        })

            # 4) Spatial Coordinate Segmentation Jitter (5..20 um)
            for jit in [5.0, 10.0, 20.0]:
                for sd in ROBUSTNESS_SEEDS_5:
                    W_j, dW_j = perturb_lr_graph(W_lr, coords, X, genes, coord_jitter_um=jit, seed=sd)
                    pins_j, _ = select_pins_spic_mas(
                        W_j, coords, budget_k=k_rob, pin_gain=2.5, eta=eta_val,
                        n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd,
                    )
                    sim_j = simulate_pinned_tme_dynamics(
                        W_lr, x_state, pins_j, x_ref=healthy_ref, alpha=0.35, pin_gain=2.5,
                        steps=35, beta=1.2, eta=0.0, gpu_cache=gpu_cache,
                    )
                    sim_clean_s = nom_clean_sims["SPIC-MAS"]
                    pset_j = set(pins_j.tolist())
                    jacc_j = len(clean_spic_set & pset_j) / max(1, len(clean_spic_set | pset_j))
                    robust_rows.append({
                        "cohort": cname,
                        "perturb_type": "coord_jitter",
                        "severity": float(jit),
                        "method": "SPIC-MAS",
                        "seed": sd,
                        "delta_w_linf": float(dW_j),
                        "theorem3_sens_bound": float(dW_j / eta_val),
                        "pin_jaccard_vs_clean": float(jacc_j),
                        "lambda_min_plant": float(sim_j["lambda_min"]),
                        "lambda_retention": float(sim_j["lambda_min"] / max(1e-8, sim_clean_s["lambda_min"])),
                        "reprogrammed_frac": float(sim_j["reprogrammed_frac"]),
                        "reprog_retention": float(sim_j["reprogrammed_frac"] / max(1e-8, sim_clean_s["reprogrammed_frac"])),
                        "control_energy": float(sim_j["control_energy"]),
                    })
                    del W_j

            # 6 x 4 (pin_gain, beta) Pareto sweep at 2.0% budget
            for g_val in [0.5, 1.0, 2.0, 2.5, 4.0, 6.0]:
                pins_g, _ = select_pins_spic_mas(
                    W_lr, coords, budget_k=k_rob, pin_gain=g_val, eta=eta_val,
                    n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=42, gpu_cache=gpu_cache,
                )
                for beta_val in [0.8, 1.0, 1.2, 1.5]:
                    cert_p = compute_contraction_certificate(
                        W_lr, pins_g, alpha=0.35, beta=beta_val, pin_gain=g_val, eta=eta_val, gpu_cache=gpu_cache,
                    )
                    sim_p = simulate_pinned_tme_dynamics(
                        W_lr, x_state, pins_g, x_ref=healthy_ref, alpha=0.35, pin_gain=g_val,
                        steps=35, beta=beta_val, eta=eta_val, gpu_cache=gpu_cache,
                    )
                    pareto_rows.append({
                        "cohort": cname,
                        "budget_pct": 2.0,
                        "pin_gain": g_val,
                        "beta": beta_val,
                        "lambda_min": sim_p["lambda_min"],
                        "reprogrammed_frac": sim_p["reprogrammed_frac"],
                        "control_energy": sim_p["control_energy"],
                        "mu_inf_weighted": cert_p["mu_inf_weighted"],
                        "iss_gain_weighted": cert_p["iss_gain_weighted"],
                    })

        # Theorem 2: Exact Sherman-Morrison vs Hutchinson Concentration on N=1,200 Crop (k=60)
        if cname == "Breast_Cancer_Rep1":
            center = np.median(coords, axis=0)
            dist_c = np.linalg.norm(coords - center[None, :], axis=1)
            crop_idx = np.argsort(dist_c)[:1200]
            Wc_lr, _, _ = build_spatial_lr_operator(coords[crop_idx], X[crop_idx], genes, k_neighbors=16, radius_um=50.0)
            tr0_crop = compute_exact_resolvent_trace(Wc_lr, np.array([], dtype=np.int64), pin_gain=2.5, eta=0.08)
            pins_exact = select_pins_exact_resolvent(Wc_lr, budget_k=60, pin_gain=2.5, eta=0.08)
            tr_exact_gold = compute_exact_resolvent_trace(Wc_lr, pins_exact, pin_gain=2.5, eta=0.08)
            exact_set = set(pins_exact.tolist())

            for n_pr in [8, 16, 32, 48, 64, 96, 128, 192]:
                for sd in range(10):
                    pins_h, h_info = select_pins_spic_mas(
                        Wc_lr, coords[crop_idx], budget_k=60, pin_gain=2.5, eta=0.08,
                        n_probes=n_pr, n_rounds=8, exclusion_radius_um=0.0, seed=sd,
                    )
                    tr_true_of_h = compute_exact_resolvent_trace(Wc_lr, pins_h, pin_gain=2.5, eta=0.08)
                    tr_est_h = float(h_info["resolvent_trace"][-1])
                    rel_err = abs(tr_est_h - tr_true_of_h) / max(1e-8, tr_true_of_h)
                    gap_pct = (tr_true_of_h - tr_exact_gold) / max(1e-8, tr0_crop - tr_exact_gold) * 100.0
                    jacc_ex = len(exact_set & set(pins_h.tolist())) / max(1, len(exact_set | set(pins_h.tolist())))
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
                    })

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
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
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
    out_dir = work_dir / "results_v2"
    weights_dir = work_dir / "weights_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    dev = get_device()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== [SPIC-MAS v2] Device: {dev} | GPU: {gpu_name} | data_dir={data_dir} ===", flush=True)

    # Pre-download all 12 Xenium cohorts in parallel into RAM-disk / data_dir
    tp0 = time.perf_counter()
    _prefetch_all_cohorts(data_dir)
    print(f"  [Prefetch] All 12 cohorts ready in {time.perf_counter() - tp0:.1f}s", flush=True)

    # Phase A: Compute empirical healthy homeostasis targets from Healthy_Lung + Healthy_Colon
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
        print(f"  [Healthy Ref] {hc}: N={len(Xh):,}, q25_scalar={q_s:.4f}, q25_3d={np.round(q_3, 4)}", flush=True)
        del Xh, xh, Xh3
        gc.collect()

    healthy_ref = float(np.mean(healthy_q25_scalar))
    healthy_ref_3d = np.mean(np.stack(healthy_q25_3d, axis=0), axis=0).astype(np.float32)
    print(f"  [Combined Healthy Reference] x_ref={healthy_ref:.4f}, x_ref_3d={np.round(healthy_ref_3d, 4)}", flush=True)

    # Phase B: Pre-fit zero-shot source transfer Ridge models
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

    # Phase C: Parallel sweep across remaining Xenium cohorts on GPU with per-cohort checkpointing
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

    n_workers = int(os.environ.get("SPIC_WORKERS", "2"))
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
    niche_rows: List[dict] = []
    contract_rows: List[dict] = []
    multi_rows: List[dict] = []
    robust_rows: List[dict] = []
    pareto_rows: List[dict] = []
    hutch_rows: List[dict] = []

    largest_cohort_info: Tuple[int, str] = (0, "")
    for cname in ALL_COHORTS:
        res = results_by_cohort[cname]
        cr = res["cohort_row"]
        cohort_rows.append(cr)
        if cr["n_cells"] > largest_cohort_info[0]:
            largest_cohort_info = (cr["n_cells"], cname)
        dyn_val_rows.extend(res["dyn_val_rows"])
        transfer_rows.extend(res["transfer_rows"])
        pin_rows.extend(res["pin_rows"])
        pin_seed_rows.extend(res["pin_seed_rows"])
        niche_rows.extend(res["niche_rows"])
        contract_rows.extend(res["contract_rows"])
        multi_rows.extend(res["multi_rows"])
        robust_rows.extend(res["robust_rows"])
        pareto_rows.extend(res["pareto_rows"])
        hutch_rows.extend(res["hutch_rows"])

    # Phase D: Exclusive Single-Process A100 Scaling Benchmark N = 10^4 -> 10^6 (Multi-Slide Real Xenium Atlas)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gpu_util_before_scaling = _query_nvidia_smi()

    sorted_cohorts = sorted(cohort_rows, key=lambda r: r["n_cells"], reverse=True)
    target_max_n = 1_000_000
    W_blocks: List[sp.csr_matrix] = []
    coord_blocks: List[np.ndarray] = []
    cum_cells = 0
    x_offset = 0.0
    used_slide_names: List[str] = []
    for cr in sorted_cohorts:
        if cum_cells >= target_max_n:
            break
        sname = str(cr["cohort"])
        Xs, cs, gs, _ = load_xenium_cohort(sname, data_dir)
        med = np.median(cs, axis=0)
        order = np.argsort(np.linalg.norm(cs - med[None, :], axis=1))
        Xs_ord = Xs[order]
        cs_ord = cs[order].copy()
        del Xs, cs
        Wm, _, _ = build_spatial_lr_operator(cs_ord, Xs_ord, gs, k_neighbors=16, radius_um=50.0)
        del Xs_ord
        cs_ord[:, 0] = cs_ord[:, 0] - float(cs_ord[:, 0].min()) + x_offset
        x_offset = float(cs_ord[:, 0].max()) + 200.0
        W_blocks.append(Wm)
        coord_blocks.append(cs_ord)
        cum_cells += len(cs_ord)
        used_slide_names.append(f"{sname}({len(cs_ord):,})")
        gc.collect()

    coords_all = np.vstack(coord_blocks)[:target_max_n]
    W_all = sp.block_diag(W_blocks, format="csr")[:target_max_n, :target_max_n].tocsr()
    del W_blocks, coord_blocks
    gc.collect()
    atlas_label = "+".join(used_slide_names)
    print(
        f"\n=== [SPIC-MAS v2] Exclusive GPU Scaling Benchmark N=10^4->10^6 on {atlas_label} "
        f"(total={W_all.shape[0]:,}, |E|={W_all.nnz:,}) | util={gpu_util_before_scaling} ===",
        flush=True,
    )

    # CUDA warmup on 10k slice before timing
    W_warm = W_all[:10000, :10000].tocsr()
    _ = select_pins_spic_mas(W_warm, coords_all[:10000], budget_k=200, pin_gain=2.5, eta=0.08, n_probes=48, n_rounds=8)
    _ = select_pins_block_spic_mas(W_warm, coords_all[:10000], DEFAULT_K_PATH, budget_k=200, pin_gain=2.5, eta=0.08, n_probes=24, n_rounds=8)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    del W_warm

    scale_rows: List[dict] = []
    # Exact O(k N^2) Sherman-Morrison wall-clock reference up to N=3,000
    for n_ex in [500, 1000, 2000, 3000]:
        W_ex = W_all[:n_ex, :n_ex].tocsr()
        k_ex = max(10, int(0.02 * n_ex))
        ts_ex = time.perf_counter()
        _ = select_pins_exact_resolvent(W_ex, budget_k=k_ex, pin_gain=2.5, eta=0.08)
        el_ex = time.perf_counter() - ts_ex
        dense_mb = float((2.0 * n_ex * n_ex * 8.0) / 1e6)
        scale_rows.append({
            "cohort": "MultiSlide_Xenium_Atlas",
            "solver": "Exact_Sherman_Morrison",
            "n_cells": int(n_ex),
            "n_edges": int(W_ex.nnz),
            "runtime_s": el_ex,
            "vram_mb": dense_mb,
        })
        print(f"  [Scaling Exact_Sherman_Morrison N={n_ex:,}] time={el_ex:.3f}s, dense_mem={dense_mb:.1f} MB", flush=True)

    scaling_sizes = [10000, 25000, 50000, 100000, 250000, 500000, 750000, 1000000]
    for n_sub in scaling_sizes:
        if n_sub > W_all.shape[0]:
            continue
        Ws = W_all[:n_sub, :n_sub].tocsr()
        cs_sub = coords_all[:n_sub]
        k_s = max(10, int(0.02 * n_sub))
        for solver_kind in ["Scalar_SPIC_MAS", "Block_3Ch_SPIC_MAS"]:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            ts = time.perf_counter()
            if solver_kind == "Scalar_SPIC_MAS":
                _, _ = select_pins_spic_mas(
                    Ws, cs_sub, budget_k=k_s, pin_gain=2.5, eta=0.08, n_probes=48, n_rounds=8, exclusion_radius_um=18.0,
                )
            else:
                _, _ = select_pins_block_spic_mas(
                    Ws, cs_sub, DEFAULT_K_PATH, budget_k=k_s, pin_gain=2.5, eta=0.08, n_probes=24, n_rounds=8, exclusion_radius_um=18.0,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            el = time.perf_counter() - ts
            vram_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
            scale_rows.append({
                "cohort": "MultiSlide_Xenium_Atlas",
                "solver": solver_kind,
                "n_cells": int(n_sub),
                "n_edges": int(Ws.nnz),
                "runtime_s": el,
                "vram_mb": vram_mb,
            })
            print(f"  [Scaling {solver_kind} N={n_sub:,}] edges={Ws.nnz:,}, time={el:.3f}s, vram={vram_mb:.1f} MB", flush=True)
    gpu_util_after_scaling = _query_nvidia_smi()
    del W_all, coords_all
    gc.collect()

    # Phase E: 10-Seed Paired Wilcoxon Signed-Rank + BH-FDR Summary Across All 50 Cohort-Budget Pairs
    df_pin = pd.DataFrame(pin_rows)
    stat_rows: List[dict] = []
    sp_df = df_pin[df_pin["method"] == "SPIC-MAS"].set_index(["cohort", "budget_pct"])
    for base_m in [m for m in ALL_METHODS_9 if m != "SPIC-MAS"]:
        b_df = df_pin[df_pin["method"] == base_m].set_index(["cohort", "budget_pct"]).reindex(sp_df.index)
        for metric, alt in [("lambda_min", "greater"), ("reprogrammed_frac", "greater"), ("control_energy", "less")]:
            diff_vals = (sp_df[metric] - b_df[metric]).to_numpy(dtype=np.float64)
            try:
                _, p_all = wilcoxon(sp_df[metric].to_numpy(), b_df[metric].to_numpy(), alternative=alt)
            except ValueError:
                p_all = 1.0
            sp_b2 = sp_df.xs(2.0, level="budget_pct")[metric].to_numpy()
            b_b2 = b_df.xs(2.0, level="budget_pct")[metric].to_numpy()
            try:
                _, p_b2 = wilcoxon(sp_b2, b_b2, alternative=alt)
            except ValueError:
                p_b2 = 1.0
            stat_rows.append({
                "baseline": base_m,
                "metric": metric,
                "n_pairs_all": len(diff_vals),
                "spic_mean_all": float(sp_df[metric].mean()),
                "base_mean_all": float(b_df[metric].mean()),
                "mean_diff_all": float(np.mean(diff_vals)),
                "win_count_all": int(np.sum(diff_vals > 0)) if alt == "greater" else int(np.sum(diff_vals < 0)),
                "p_wilcoxon_all": float(p_all),
                "p_wilcoxon_budget2": float(p_b2),
            })
    df_stats = pd.DataFrame(stat_rows)
    df_stats["p_bh_fdr_all"] = bh_fdr(df_stats["p_wilcoxon_all"].to_numpy())
    df_stats["p_bh_fdr_budget2"] = bh_fdr(df_stats["p_wilcoxon_budget2"].to_numpy())

    # Write all 12 CSVs + environment JSON
    pd.DataFrame(cohort_rows).to_csv(out_dir / "xenium_cohorts_summary_v2.csv", index=False)
    pd.DataFrame(dyn_val_rows).to_csv(out_dir / "spatial_dynamics_validation_v2.csv", index=False)
    pd.DataFrame(transfer_rows).to_csv(out_dir / "cross_organ_transfer_v2.csv", index=False)
    df_pin.to_csv(out_dir / "pinning_budget_benchmark_v2.csv", index=False)
    pd.DataFrame(pin_seed_rows).to_csv(out_dir / "pinning_budget_seeds_v2.csv", index=False)
    df_stats.to_csv(out_dir / "pinning_stats_v2.csv", index=False)
    pd.DataFrame(niche_rows).to_csv(out_dir / "niche_interface_enrichment_v2.csv", index=False)
    pd.DataFrame(contract_rows).to_csv(out_dir / "contraction_certificates_v2.csv", index=False)
    pd.DataFrame(multi_rows).to_csv(out_dir / "multipathway_pinning_v2.csv", index=False)
    pd.DataFrame(robust_rows).to_csv(out_dir / "robustness_perturbation_v2.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(out_dir / "pareto_hyperparam_grid_v2.csv", index=False)
    pd.DataFrame(hutch_rows).to_csv(out_dir / "hutchinson_concentration_v2.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(out_dir / "hutchinson_scaling_v2.csv", index=False)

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
        "n_stochastic_seeds": len(STOCHASTIC_SEEDS_10),
        "n_cohorts": len(cohort_rows),
        "n_cancer_cohorts": len(CANCER_COHORTS),
        "total_cells": total_cells,
        "total_edges": total_edges,
        "healthy_ref_scalar": healthy_ref,
        "healthy_ref_3d": healthy_ref_3d.tolist(),
        "gpu_util_before_scaling": gpu_util_before_scaling,
        "gpu_util_after_scaling": gpu_util_after_scaling,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "environment_v2.json").write_text(json.dumps(env_info, indent=2))
    print(f"\n=== [SPIC-MAS v2 COMPLETE] {total_cells:,} cells | {total_edges:,} edges | {env_info['total_wall_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
