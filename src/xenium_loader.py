"""10x Genomics Xenium spatial transcriptomics loaders for Paper 4 (SPIC-MAS)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


XENIUM_DATASETS: Dict[str, Dict[str, str]] = {
    "Breast_Cancer_Rep1": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz",
    },
    "Breast_Cancer_Rep2": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep2/Xenium_FFPE_Human_Breast_Cancer_Rep2_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep2/Xenium_FFPE_Human_Breast_Cancer_Rep2_cells.csv.gz",
    },
    "Lung_Cancer": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.3.0/Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE/Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.3.0/Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE/Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE_cells.csv.gz",
    },
    "Healthy_Lung": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.3.0/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.3.0/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_cells.csv.gz",
    },
    "Pancreas_Cancer": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.6.0/Xenium_V1_hPancreas_Cancer_Add_on_FFPE/Xenium_V1_hPancreas_Cancer_Add_on_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.6.0/Xenium_V1_hPancreas_Cancer_Add_on_FFPE/Xenium_V1_hPancreas_Cancer_Add_on_FFPE_cells.csv.gz",
    },
    "Skin_Melanoma": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.7.0/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.7.0/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE_cells.csv.gz",
    },
    "Colon_Cancer": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.6.0/Xenium_V1_hColon_Cancer_Add_on_FFPE/Xenium_V1_hColon_Cancer_Add_on_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.6.0/Xenium_V1_hColon_Cancer_Add_on_FFPE/Xenium_V1_hColon_Cancer_Add_on_FFPE_cells.csv.gz",
    },
    "Colorectal_Cancer_v2": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE/Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE/Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE_cells.csv.gz",
    },
    "Ovarian_Cancer": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE/Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE/Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE_cells.csv.gz",
    },
    "Brain_GBM": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Brain_GBM_FFPE/Xenium_V1_Human_Brain_GBM_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Brain_GBM_FFPE/Xenium_V1_Human_Brain_GBM_FFPE_cells.csv.gz",
    },
    "Kidney_Cancer": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.5.0/Xenium_V1_hKidney_cancer_section/Xenium_V1_hKidney_cancer_section_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.5.0/Xenium_V1_hKidney_cancer_section/Xenium_V1_hKidney_cancer_section_cells.csv.gz",
    },
    "Healthy_Colon": {
        "h5": "https://cf.10xgenomics.com/samples/xenium/1.6.0/Xenium_V1_hColon_Non_diseased_Base_FFPE/Xenium_V1_hColon_Non_diseased_Base_FFPE_cell_feature_matrix.h5",
        "cells": "https://cf.10xgenomics.com/samples/xenium/1.6.0/Xenium_V1_hColon_Non_diseased_Base_FFPE/Xenium_V1_hColon_Non_diseased_Base_FFPE_cells.csv.gz",
    },
}


def download_file(url: str, dest: Path, min_bytes: int = 10_000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    subprocess.run(
        [
            "curl", "-fsSL",
            "--connect-timeout", "20",
            "--max-time", "600",
            "--retry", "5",
            "--retry-delay", "3",
            "-o", str(dest), url,
        ],
        check=True,
    )
    if dest.stat().st_size < min_bytes:
        raise RuntimeError(f"Downloaded {dest} too small ({dest.stat().st_size} bytes)")
    return dest


def load_xenium_cohort(
    name: str,
    data_dir: Path,
    min_counts: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[str], pd.DataFrame]:
    """Load 10x Xenium spatial counts (log1p CPM-normalized) and physical (x, y) coordinates in microns."""
    if name not in XENIUM_DATASETS:
        raise KeyError(f"Unknown Xenium dataset: {name}")
    urls = XENIUM_DATASETS[name]
    sub = data_dir / name
    f_h5 = download_file(urls["h5"], sub / "cell_feature_matrix.h5", min_bytes=500_000)
    f_cells = download_file(urls["cells"], sub / "cells.csv.gz", min_bytes=500_000)

    cells_df = pd.read_csv(f_cells, usecols=lambda c: c in ("cell_id", "x_centroid", "y_centroid"))
    with h5py.File(f_h5, "r") as hf:
        grp = hf["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(grp["shape"][:])  # (n_features, n_cells)
        barcodes = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in grp["barcodes"][:]]
        feat_names = [f.decode("utf-8") if isinstance(f, bytes) else str(f) for f in grp["features"]["name"][:]]
        feat_types = [t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in grp["features"]["feature_type"][:]]

    # X_sp is (n_cells, n_features)
    X_csc = sp.csc_matrix((data, indices, indptr), shape=shape, dtype=np.float32)
    X_cells = X_csc.T.tocsr()
    del data, indices, indptr, X_csc

    # Keep only Gene Expression rows (exclude Negative Control Probes / Codewords)
    gene_mask = np.array([ft == "Gene Expression" for ft in feat_types], dtype=bool)
    X_cells = X_cells[:, gene_mask]
    gene_names = [feat_names[i] for i in range(len(feat_names)) if gene_mask[i]]

    # Align barcodes with cells_df cell_id
    cells_df["cell_id_str"] = cells_df["cell_id"].astype(str)
    bc_set = set(barcodes)
    if len(bc_set.intersection(cells_df["cell_id_str"])) >= int(0.9 * len(barcodes)):
        cells_indexed = cells_df.set_index("cell_id_str").reindex(barcodes).reset_index()
    elif len(barcodes) == len(cells_df):
        cells_indexed = cells_df.reset_index(drop=True)
    else:
        n_min = min(len(barcodes), len(cells_df))
        X_cells = X_cells[:n_min]
        cells_indexed = cells_df.iloc[:n_min].reset_index(drop=True)
    del cells_df

    if "x_centroid" not in cells_indexed.columns or "y_centroid" not in cells_indexed.columns:
        raise KeyError(
            f"{name} cells table missing x_centroid/y_centroid columns: {list(cells_indexed.columns[:12])}"
        )

    counts = np.asarray(X_cells.sum(axis=1)).ravel()
    valid = (
        (counts >= min_counts)
        & (~cells_indexed["x_centroid"].isna().to_numpy())
        & (~cells_indexed["y_centroid"].isna().to_numpy())
    )
    X_cells = X_cells[valid]
    cells_indexed = cells_indexed.loc[valid].reset_index(drop=True)
    counts = counts[valid]

    # Normalize to log1p(1000 * count / cell_total) suitable for targeted 300-500 gene Xenium panels
    scale = (1000.0 / np.maximum(counts, 1.0)).astype(np.float32)
    X_norm = sp.diags(scale) @ X_cells
    del X_cells
    X_dense = X_norm.toarray().astype(np.float32, copy=False)
    del X_norm
    np.log1p(X_dense, out=X_dense)

    coords = cells_indexed[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)
    return X_dense, coords, gene_names, cells_indexed
