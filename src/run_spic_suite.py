"""Full Colab GPU experimental suite for Paper 4 (SPIC-MAS) across ~591,000 real 10x Xenium spatial cells."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch

_THIS_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _cand in [str(_THIS_DIR), "/content", str(Path.cwd() / "src")]:
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from baselines import evaluate_spatial_state_prediction, select_pins_baselines  # noqa: E402
from spic_mas import (  # noqa: E402
    annotate_tme_agents,
    build_spatial_lr_operator,
    compute_exact_resolvent_trace,
    get_device,
    select_pins_spic_mas,
    simulate_pinned_tme_dynamics,
)
from xenium_loader import XENIUM_DATASETS, load_xenium_cohort  # noqa: E402


def compute_spatial_niche_enrichment(
    coords: np.ndarray,
    role_idx: np.ndarray,
    role_names: List[str],
    pinned_idx: np.ndarray,
) -> Dict[str, float]:
    """Measure distance of selected pins to the Tumor-Immune/Stromal invasive margin."""
    tumor_id = role_names.index("Tumor_Epithelial")
    immune_ids = [role_names.index(r) for r in ["CD8_T", "CD4_Treg", "TAM_Myeloid", "B_Plasma"] if r in role_names]
    is_tumor = role_idx == tumor_id
    is_imm = np.isin(role_idx, immune_ids)

    if np.sum(is_tumor) < 10 or np.sum(is_imm) < 10:
        return {"mean_dist_to_interface_um": np.nan, "interface_25um_frac": np.nan, "random_interface_25um_frac": np.nan}

    tree_imm = cKDTree(coords[is_imm])
    tree_tum = cKDTree(coords[is_tumor])
    d_to_imm, _ = tree_imm.query(coords, workers=-1)
    d_to_tum, _ = tree_tum.query(coords, workers=-1)
    # Distance to invasive tumor-immune interface = max(dist_to_tumor, dist_to_immune)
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
        "pin_caf_frac": float(np.mean(role_idx[pinned_idx] == role_names.index("CAF_Stromal"))),
    }


def main() -> None:
    t_start = time.perf_counter()
    work_dir = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parents[1]
    data_dir = work_dir / "data"
    out_dir = work_dir / "results"
    weights_dir = work_dir / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    cohorts = ["Breast_Cancer_Rep1", "Breast_Cancer_Rep2", "Lung_Cancer", "Healthy_Lung"]
    cohort_rows = []
    dyn_val_rows = []
    pin_rows = []
    pin_seed_rows = []
    niche_rows = []
    scale_rows = []
    hutch_rows = []

    # First compute empirical healthy reference state from Healthy_Lung
    X_hl, coords_hl, genes_hl, _ = load_xenium_cohort("Healthy_Lung", data_dir)
    _, _, x_hl = annotate_tme_agents(X_hl, genes_hl)
    healthy_ref = float(np.quantile(x_hl, 0.25))  # Empirical healthy homeostasis target (~ -0.55)
    print(f"  Healthy_Lung empirical reference x_ref={healthy_ref:.3f} (N={len(X_hl)})", flush=True)
    del X_hl, coords_hl, x_hl
    gc.collect()

    loaded_summary = {}

    for cname in cohorts:
        print(f"\n=== [Paper 4] Xenium Cohort: {cname} ===", flush=True)
        X, coords, genes, _ = load_xenium_cohort(cname, data_dir)
        role_idx, role_names, x_state = annotate_tme_agents(X, genes)
        W_lr, W_iso, g_info = build_spatial_lr_operator(coords, X, genes, k_neighbors=16, radius_um=50.0)
        print(f"  N={len(X)}, genes={len(genes)}, edges={g_info['n_edges']}, active_LR={g_info['n_active_lr_pairs']}", flush=True)

        cohort_rows.append({
            "cohort": cname,
            "n_cells": int(len(X)),
            "n_genes": int(len(genes)),
            "n_edges": int(g_info["n_edges"]),
            "mean_degree": round(float(g_info["mean_degree"]), 2),
            "n_active_lr": int(g_info["n_active_lr_pairs"]),
            "mean_suppressive_frac": float(np.mean(x_state > 0.0)),
            "tumor_frac": float(np.mean(role_idx == role_names.index("Tumor_Epithelial"))),
            "immune_frac": float(np.mean(np.isin(role_idx, [1, 2, 3, 6]))),
            "caf_frac": float(np.mean(role_idx == role_names.index("CAF_Stromal"))),
        })

        # 1. Empirical Spatial Dynamics Validation (held-out spatial tiles)
        pred_met = evaluate_spatial_state_prediction(W_lr, W_iso, X, x_state, coords, seed=42)
        for m_name, md in pred_met.items():
            dyn_val_rows.append({"cohort": cname, "method": m_name, **md})
            if m_name in ("SPIC_MAS_LR_Model", "Spatial_GCN_Iso", "Spatial_Coord_Only"):
                print(f"  [Spatial Val] {m_name}: R2={md['r2']:.4f}, r={md['pearson_r']:.4f}", flush=True)

        # Save downsampled spatial coordinates & states for Breast_Cancer_Rep1 and Lung_Cancer figure maps (plus pins)
        save_map = cname in ("Breast_Cancer_Rep1", "Lung_Cancer")

        # 2. Pinning Budget Sweep across 7 strategies (3 stochastic seeds for SPIC-MAS, Uniform_Spatial_Grid, Random_Pinning)
        if cname != "Healthy_Lung":
            budgets_pct = [0.5, 1.0, 2.0, 5.0, 10.0]
            stochastic_seeds = [42, 43, 44]
            for pct in budgets_pct:
                k_pin = max(10, int(round((pct / 100.0) * len(X))))
                per_method_runs: Dict[str, List[dict]] = {}
                t_sel_list = []
                spic_pin_seed0 = None

                # Run deterministic baselines once (seed invariant)
                det_pins_all = select_pins_baselines(W_lr, coords, role_idx, role_names, x_state, budget_k=k_pin, seed=42)
                for s_name in ["OutDegree_Centrality", "PageRank_Centrality", "Tumor_Core_Seeding", "Immune_Hotspot_Only"]:
                    p_idx = det_pins_all[s_name]
                    sim = simulate_pinned_tme_dynamics(
                        W_lr, x_state, p_idx, x_ref=healthy_ref, alpha=0.35, pin_gain=2.5, steps=35,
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

                # Run stochastic methods across 3 seeds [42, 43, 44]
                for sd in stochastic_seeds:
                    t0 = time.perf_counter()
                    pins_spic, p_info = select_pins_spic_mas(
                        W_lr, coords, budget_k=k_pin, pin_gain=2.5, eta=0.08,
                        n_probes=48, n_rounds=10, exclusion_radius_um=18.0, seed=sd,
                    )
                    t_sel_list.append(time.perf_counter() - t0)
                    base_sd = select_pins_baselines(W_lr, coords, role_idx, role_names, x_state, budget_k=k_pin, seed=sd)
                    stoch_sets = {
                        "SPIC-MAS": pins_spic,
                        "Uniform_Spatial_Grid": base_sd["Uniform_Spatial_Grid"],
                        "Random_Pinning": base_sd["Random_Pinning"],
                    }
                    for s_name, p_idx in stoch_sets.items():
                        sim = simulate_pinned_tme_dynamics(
                            W_lr, x_state, p_idx, x_ref=healthy_ref, alpha=0.35, pin_gain=2.5, steps=35,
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
                            if s_name == "SPIC-MAS" and save_map:
                                spic_pin_seed0 = (p_idx, sim)

                # Aggregate mean + std per strategy
                for s_name in [
                    "SPIC-MAS", "OutDegree_Centrality", "PageRank_Centrality",
                    "Tumor_Core_Seeding", "Immune_Hotspot_Only", "Uniform_Spatial_Grid", "Random_Pinning",
                ]:
                    runs = per_method_runs[s_name]
                    lams = [r["lambda_min"] for r in runs]
                    reps = [r["reprogrammed_frac"] for r in runs]
                    ants = [r["antitumor_frac"] for r in runs]
                    mfs = [r["mean_state_final"] for r in runs]
                    engs = [r["control_energy"] for r in runs]
                    pin_rows.append({
                        "cohort": cname,
                        "budget_pct": pct,
                        "k_pins": int(k_pin),
                        "method": s_name,
                        "n_seeds": len(runs),
                        "lambda_min": float(np.mean(lams)),
                        "lambda_min_std": float(np.std(lams)),
                        "reprogrammed_frac": float(np.mean(reps)),
                        "reprogrammed_frac_std": float(np.std(reps)),
                        "antitumor_frac": float(np.mean(ants)),
                        "mean_state_final": float(np.mean(mfs)),
                        "control_energy": float(np.mean(engs)),
                        "control_energy_std": float(np.std(engs)),
                        "select_time_s": float(np.mean(t_sel_list)) if s_name == "SPIC-MAS" else np.nan,
                    })
                if spic_pin_seed0 is not None:
                    p_idx, sim = spic_pin_seed0
                    rng_m = np.random.default_rng(42)
                    vis_idx = rng_m.choice(len(X), size=min(15000, len(X)), replace=False)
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
                spic_row = [r for r in pin_rows[-7:] if r["method"] == "SPIC-MAS"][0]
                print(
                    f"  [Budget {pct}% ({k_pin} pins)] SPIC-MAS reprog={spic_row['reprogrammed_frac']:.3f}+-{spic_row['reprogrammed_frac_std']:.3f}, "
                    f"lam_min={spic_row['lambda_min']:.4f}+-{spic_row['lambda_min_std']:.4f}",
                    flush=True,
                )

        # 3. Scaling & Hutchinson Resolvent Accuracy Benchmark on Breast_Cancer_Rep1
        if cname == "Breast_Cancer_Rep1":
            # Exact vs Hutchinson on n=600 connected crop
            center = np.median(coords, axis=0)
            dist_c = np.linalg.norm(coords - center[None, :], axis=1)
            crop_idx = np.argsort(dist_c)[:600]
            Wc_lr, _, _ = build_spatial_lr_operator(coords[crop_idx], X[crop_idx], genes, k_neighbors=16, radius_um=50.0)
            for n_pr in [8, 16, 32, 48, 64, 96]:
                for sd in [0, 1, 2]:
                    pins_c, h_info = select_pins_spic_mas(
                        Wc_lr, coords[crop_idx], budget_k=30, n_probes=n_pr, n_rounds=6, exclusion_radius_um=15.0, seed=sd
                    )
                    tr_exact = compute_exact_resolvent_trace(Wc_lr, pins_c, pin_gain=2.5, eta=0.08)
                    tr_est = float(h_info["resolvent_trace"][-1])
                    rel_err = abs(tr_est - tr_exact) / max(1e-8, tr_exact)
                    hutch_rows.append({"n_probes": n_pr, "seed": sd, "tr_exact": tr_exact, "tr_hutch": tr_est, "rel_error": rel_err})

            # Linear GPU scaling curve n in [10k, 25k, 50k, 100k, 167k]
            for n_sub in [10000, 25000, 50000, 100000, len(X)]:
                sub_idx = np.argsort(dist_c)[:n_sub]
                Ws, _, _ = build_spatial_lr_operator(coords[sub_idx], X[sub_idx], genes, k_neighbors=16, radius_um=50.0)
                k_s = max(10, int(0.02 * n_sub))
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                ts = time.perf_counter()
                _, _ = select_pins_spic_mas(Ws, coords[sub_idx], budget_k=k_s, n_probes=48, n_rounds=8)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                el = time.perf_counter() - ts
                vram_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
                scale_rows.append({"n_cells": int(n_sub), "n_edges": int(Ws.nnz), "runtime_s": el, "vram_mb": vram_mb})
                print(f"  [Scaling N={n_sub}] time={el:.2f}s, vram={vram_mb:.1f} MB", flush=True)

        del X, coords, W_lr, W_iso
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Cross-replicate transfer test: Breast_Cancer_Rep1 -> Breast_Cancer_Rep2
    print("\n=== [Paper 4] Cross-Section Policy Transfer: Breast Rep1 -> Rep2 ===", flush=True)
    X1, c1, g1, _ = load_xenium_cohort("Breast_Cancer_Rep1", data_dir)
    r1, rn1, x1 = annotate_tme_agents(X1, g1)
    W1, _, _ = build_spatial_lr_operator(c1, X1, g1)
    X2, c2, g2, _ = load_xenium_cohort("Breast_Cancer_Rep2", data_dir)
    r2, rn2, x2 = annotate_tme_agents(X2, g2)
    W2, _, _ = build_spatial_lr_operator(c2, X2, g2)
    # Also evaluate Rep1->Rep2 spatial dynamics generalization (ridge fit on Rep1 W1@x1 -> predict Rep2 x2)
    from sklearn.linear_model import Ridge
    reg_t = Ridge(alpha=1.0).fit((W1 @ x1).reshape(-1, 1), x1)
    p2_lr = reg_t.predict((W2 @ x2).reshape(-1, 1))
    r2_trans = 1.0 - float(np.sum((x2 - p2_lr) ** 2) / (np.sum((x2 - np.mean(x2)) ** 2) + 1e-12))
    pearson_trans = float(np.corrcoef(x2, p2_lr)[0, 1])
    dyn_val_rows.append({"cohort": "Breast_Rep1_to_Rep2_Transfer", "method": "SPIC_MAS_LR_Transfer", "r2": r2_trans, "pearson_r": pearson_trans, "mse": float(np.mean((x2 - p2_lr) ** 2))})
    print(f"  [Rep1 -> Rep2 Transfer] R2={r2_trans:.4f}, r={pearson_trans:.4f}", flush=True)

    pd.DataFrame(cohort_rows).to_csv(out_dir / "xenium_cohorts_summary.csv", index=False)
    pd.DataFrame(dyn_val_rows).to_csv(out_dir / "spatial_dynamics_validation.csv", index=False)
    pd.DataFrame(pin_rows).to_csv(out_dir / "pinning_budget_benchmark.csv", index=False)
    pd.DataFrame(pin_seed_rows).to_csv(out_dir / "pinning_budget_seeds.csv", index=False)
    pd.DataFrame(niche_rows).to_csv(out_dir / "niche_interface_enrichment.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(out_dir / "hutchinson_scaling.csv", index=False)
    pd.DataFrame(hutch_rows).to_csv(out_dir / "hutchinson_accuracy.csv", index=False)

    env_info = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "environment.json").write_text(json.dumps(env_info, indent=2))
    print(f"\n[P4_SUITE_COMPLETE] Elapsed {env_info['elapsed_sec']}s on {env_info['gpu']}", flush=True)


if __name__ == "__main__":
    main()
