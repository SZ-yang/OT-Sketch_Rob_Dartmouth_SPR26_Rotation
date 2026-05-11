
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
from scipy import sparse
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
import ot

# =========================================================
# 1. Simulation
# =========================================================

@dataclass
class SimConfig:
    n_timepoints: int = 4
    cells_per_time: int = 8000
    latent_noise: float = 0.06
    random_state: int = 42
    time_windows: Tuple[Tuple[float, float], ...] = (
        (0.05, 0.25),
        (0.25, 0.45),
        (0.45, 0.70),
        (0.70, 1.00),
    )
    n_genes: int = 1000
    gene_noise_sd: float = 0.15
    library_size_mean: float = 8.5
    library_size_sd: float = 0.35
    count_scale: float = 0.02
    gt_tau: float = 0.12

def trunk_curve(s: np.ndarray) -> np.ndarray:
    u = np.clip(s / 0.45, 0.0, 1.0)
    x = -1.0 + 2.0 * u
    y = 0.15 * np.sin(np.pi * u)
    return np.column_stack([x, y])

def branch_a_curve(s: np.ndarray) -> np.ndarray:
    u = np.clip((s - 0.45) / 0.55, 0.0, 1.0)
    x = 1.0 + 1.4 * u
    y = 1.4 * (u ** 0.9) + 0.15 * np.sin(np.pi * u)
    return np.column_stack([x, y])

def branch_b_curve(s: np.ndarray) -> np.ndarray:
    u = np.clip((s - 0.45) / 0.55, 0.0, 1.0)
    x = 1.0 + 1.4 * u
    y = -1.4 * (u ** 0.9) - 0.15 * np.sin(np.pi * u)
    return np.column_stack([x, y])

def latent_centerline(s: np.ndarray, branch: np.ndarray) -> np.ndarray:
    z = np.zeros((len(s), 2), dtype=float)
    z[branch == 0] = trunk_curve(s[branch == 0])
    z[branch == 1] = branch_a_curve(s[branch == 1])
    z[branch == 2] = branch_b_curve(s[branch == 2])
    return z

def sample_cells_for_time(t_idx: int, config: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = config.cells_per_time
    s_low, s_high = config.time_windows[t_idx]
    s = rng.uniform(s_low, s_high, size=n)

    if t_idx < 2:
        branch = np.zeros(n, dtype=int)
        branch_name = np.array(["trunk"] * n, dtype=object)
    else:
        branch = rng.choice([1, 2], size=n, p=[0.5, 0.5])
        branch_name = np.where(branch == 1, "A", "B")

    z_clean = latent_centerline(s, branch)
    z = z_clean + rng.normal(0.0, config.latent_noise, size=z_clean.shape)

    return pd.DataFrame({
        "cell_id": [f"t{t_idx+1}_cell_{i}" for i in range(n)],
        "time_idx": t_idx + 1,
        "time_label": f"t{t_idx+1}",
        "pseudotime": s,
        "branch": branch,
        "branch_name": branch_name,
        "z1_clean": z_clean[:, 0],
        "z2_clean": z_clean[:, 1],
        "z1": z[:, 0],
        "z2": z[:, 1],
    })

def simulate_latent_dataset(config: SimConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_state)
    return pd.concat(
        [sample_cells_for_time(t, config, rng) for t in range(config.n_timepoints)],
        ignore_index=True
    )

def gaussian_bump(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def simulate_expression(cells: pd.DataFrame, config: SimConfig):
    rng = np.random.default_rng(config.random_state + 1)
    n_cells = len(cells)
    n_genes = config.n_genes
    s = cells["pseudotime"].to_numpy()
    branch = cells["branch"].to_numpy()
    branch_a = (branch == 1).astype(float)
    branch_b = (branch == 2).astype(float)
    trunk = (branch == 0).astype(float)

    n_root = int(0.10 * n_genes)
    n_inc = int(0.20 * n_genes)
    n_dec = int(0.20 * n_genes)
    n_a = int(0.15 * n_genes)
    n_b = int(0.15 * n_genes)
    n_trans = int(0.10 * n_genes)
    n_noise = n_genes - (n_root + n_inc + n_dec + n_a + n_b + n_trans)

    gene_types = (
        ["root"] * n_root + ["inc"] * n_inc + ["dec"] * n_dec +
        ["branch_A"] * n_a + ["branch_B"] * n_b + ["transient"] * n_trans +
        ["noise"] * n_noise
    )
    expr_mean = np.zeros((n_cells, n_genes), dtype=float)
    col = 0

    for _ in range(n_root):
        base = rng.uniform(1.5, 2.2)
        amp = rng.uniform(1.0, 2.0)
        expr_mean[:, col] = base + amp * (1.0 - s) * (0.7 + 0.3 * trunk)
        col += 1
    for _ in range(n_inc):
        base = rng.uniform(0.2, 0.8)
        amp = rng.uniform(1.0, 2.0)
        expr_mean[:, col] = base + amp * s
        col += 1
    for _ in range(n_dec):
        base = rng.uniform(0.2, 0.8)
        amp = rng.uniform(1.0, 2.0)
        expr_mean[:, col] = base + amp * (1.0 - s)
        col += 1
    for _ in range(n_a):
        base = rng.uniform(0.1, 0.4)
        amp = rng.uniform(1.5, 2.5)
        act = np.clip((s - 0.45) / 0.55, 0.0, 1.0)
        expr_mean[:, col] = base + amp * act * branch_a
        col += 1
    for _ in range(n_b):
        base = rng.uniform(0.1, 0.4)
        amp = rng.uniform(1.5, 2.5)
        act = np.clip((s - 0.45) / 0.55, 0.0, 1.0)
        expr_mean[:, col] = base + amp * act * branch_b
        col += 1
    for _ in range(n_trans):
        base = rng.uniform(0.1, 0.3)
        amp = rng.uniform(1.5, 2.5)
        mu = rng.uniform(0.42, 0.55)
        sigma = rng.uniform(0.05, 0.10)
        expr_mean[:, col] = base + amp * gaussian_bump(s, mu, sigma)
        col += 1
    for _ in range(n_noise):
        base = rng.uniform(0.3, 1.0)
        expr_mean[:, col] = base
        col += 1

    log_mu = np.log1p(expr_mean)
    log_mu += rng.normal(0.0, config.gene_noise_sd, size=log_mu.shape)
    mu = np.expm1(log_mu).clip(1e-6, None)

    lib = rng.lognormal(mean=config.library_size_mean, sigma=config.library_size_sd, size=n_cells)
    lam = mu * lib[:, None] * config.count_scale
    X = rng.poisson(lam).astype(np.int32)

    gene_meta = pd.DataFrame({"gene": [f"gene_{j}" for j in range(n_genes)], "gene_type": gene_types})
    return X, gene_meta

def expected_next_state(source_df: pd.DataFrame, target_time_idx: int):
    s = source_df["pseudotime"].to_numpy()
    src_time = int(source_df["time_idx"].iloc[0])

    if src_time == 1 and target_time_idx == 2:
        s_next = np.clip(s + 0.20, 0.25, 0.45)
        return latent_centerline(s_next, np.zeros_like(s_next, dtype=int)), None
    if src_time == 2 and target_time_idx == 3:
        s_next = np.clip(s + 0.20, 0.45, 0.70)
        mu_a = latent_centerline(s_next, np.ones_like(s_next, dtype=int))
        mu_b = latent_centerline(s_next, np.full_like(s_next, 2, dtype=int))
        return mu_a, mu_b
    if src_time == 3 and target_time_idx == 4:
        s_next = np.clip(s + 0.25, 0.70, 1.00)
        src_branch = source_df["branch"].to_numpy()
        return latent_centerline(s_next, src_branch), None
    raise ValueError(f"Unsupported transition t{src_time} -> t{target_time_idx}")

def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A2 = np.sum(A * A, axis=1, keepdims=True)
    B2 = np.sum(B * B, axis=1, keepdims=True).T
    return A2 + B2 - 2.0 * A @ B.T

def sinkhorn_balance(K: np.ndarray, a: np.ndarray, b: np.ndarray, n_iter: int = 500, eps: float = 1e-12):
    K = np.maximum(K, eps)
    u = np.ones_like(a)
    v = np.ones_like(b)
    for _ in range(n_iter):
        u = a / np.maximum(K @ v, eps)
        v = b / np.maximum(K.T @ u, eps)
    return (u[:, None] * K) * v[None, :]

def ground_truth_coupling(source_df: pd.DataFrame, target_df: pd.DataFrame, tau: float):
    tgt_xy = target_df[["z1_clean", "z2_clean"]].to_numpy()
    mu_main, mu_alt = expected_next_state(source_df, int(target_df["time_idx"].iloc[0]))
    D_main = pairwise_sq_dists(mu_main, tgt_xy)
    K_main = np.exp(-D_main / (2.0 * tau * tau))
    if mu_alt is not None:
        D_alt = pairwise_sq_dists(mu_alt, tgt_xy)
        K_alt = np.exp(-D_alt / (2.0 * tau * tau))
        K = 0.5 * K_main + 0.5 * K_alt
    else:
        K = K_main

    src_time = int(source_df["time_idx"].iloc[0])
    if src_time == 3:
        src_branch = source_df["branch"].to_numpy()
        tgt_branch = target_df["branch"].to_numpy()
        compat = (src_branch[:, None] == tgt_branch[None, :]).astype(float)
        K *= compat

    a = np.full(len(source_df), 1.0 / len(source_df))
    b = np.full(len(target_df), 1.0 / len(target_df))
    return sinkhorn_balance(K, a, b)

def build_all_ground_truth_couplings(cells: pd.DataFrame, config: SimConfig):
    out = {}
    for t in range(1, config.n_timepoints):
        src = cells[cells["time_idx"] == t].reset_index(drop=True)
        tgt = cells[cells["time_idx"] == t + 1].reset_index(drop=True)
        out[(t, t + 1)] = ground_truth_coupling(src, tgt, tau=config.gt_tau)
    return out

def simulate_balanced_bifurcation(config: SimConfig):
    cells = simulate_latent_dataset(config)
    X_counts, gene_meta = simulate_expression(cells, config)
    P_true = build_all_ground_truth_couplings(cells, config)
    return {"cells": cells, "X_counts": X_counts, "gene_meta": gene_meta, "P_true": P_true}

# =========================================================
# 2. Sketching / OT
# =========================================================

def ensure_dense_float64(X):
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=np.float64)

def barycentric_projection(P, Y):
    row_sums = P.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return (P @ Y) / row_sums

def transport_cost(P, M):
    return float(np.sum(P * M))

def leverage_score_sketch(X, sketch_fraction=0.1, n_svd=20, random_state=0):
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    k = max(2, int(np.ceil(sketch_fraction * n)))
    if k >= n:
        idx = np.arange(n)
        prob = np.ones(n) / n
        lev = np.ones(n)
        return idx, X.copy(), prob, lev

    r = min(n_svd, max(1, d - 1))
    svd = TruncatedSVD(n_components=r, random_state=random_state)
    Z = svd.fit_transform(X)
    s = svd.singular_values_.copy()
    s[s == 0] = 1.0
    U_approx = Z / s
    lev = np.sum(U_approx ** 2, axis=1).astype(np.float64)
    lev = lev + 1e-12
    prob = lev / lev.sum()
    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, size=k, replace=False, p=prob)
    return idx, X[idx], prob, lev

def uniform_sketch(X, sketch_fraction=0.1, random_state=0):
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    k = max(2, int(np.ceil(sketch_fraction * n)))
    if k >= n:
        idx = np.arange(n)
        return idx, X.copy()
    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, size=k, replace=False)
    return idx, X[idx]

def build_soft_assignment(X_full, X_sketch, n_neighbors=10, temperature=None, anchor_full_indices=None):
    X_full = np.asarray(X_full, dtype=np.float64)
    X_sketch = np.asarray(X_sketch, dtype=np.float64)
    n_full = X_full.shape[0]
    k = X_sketch.shape[0]
    if k == n_full and anchor_full_indices is not None and np.array_equal(np.sort(anchor_full_indices), np.arange(n_full)):
        return np.eye(n_full, dtype=np.float64)

    k_nn = min(n_neighbors, k)
    nn = NearestNeighbors(n_neighbors=k_nn)
    nn.fit(X_sketch)
    dists, inds = nn.kneighbors(X_full)

    if temperature is None:
        flat = dists.ravel()
        flat = flat[flat > 0]
        temperature = np.median(flat) if flat.size > 0 else 1.0
        if temperature <= 0:
            temperature = 1.0

    sims = np.exp(-(dists ** 2) / (2 * temperature ** 2)).astype(np.float64)
    sims_sum = sims.sum(axis=1, keepdims=True)
    sims_sum[sims_sum == 0] = 1.0
    sims = sims / sims_sum

    Q = np.zeros((n_full, k), dtype=np.float64)
    row_ids = np.arange(n_full)[:, None]
    Q[row_ids, inds] = sims

    if anchor_full_indices is not None:
        anchor_full_indices = np.asarray(anchor_full_indices, dtype=int)
        Q[anchor_full_indices, :] = 0.0
        sketch_pos = np.arange(len(anchor_full_indices))
        Q[anchor_full_indices, sketch_pos] = 1.0

    row_sum = Q.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return Q / row_sum

def lift_plan_soft(P_sketch, Q_src, Q_tgt, a_full, b_full, a_sk, b_sk):
    E_src = Q_src * (a_full[:, None] / np.maximum(a_sk[None, :], 1e-12))
    E_tgt = Q_tgt * (b_full[:, None] / np.maximum(b_sk[None, :], 1e-12))
    return E_src @ P_sketch @ E_tgt.T

def aggregate_full_plan_to_sketch(P_full, Q_src, Q_tgt):
    return Q_src.T @ P_full @ Q_tgt

def full_ot(X_src, X_tgt, reg=0.01):
    n, m = X_src.shape[0], X_tgt.shape[0]
    a = np.ones(n, dtype=np.float64) / n
    b = np.ones(m, dtype=np.float64) / m
    M = pairwise_distances(X_src, X_tgt, metric="euclidean").astype(np.float64)
    M /= max(M.max(), 1e-12)
    P = ot.sinkhorn(a, b, M, reg=reg)
    return a, b, M, P

def coupling_metrics(P_est, P_ref):
    diff = P_est - P_ref
    fro = np.linalg.norm(diff, ord="fro")
    rel_fro = fro / max(np.linalg.norm(P_ref, ord="fro"), 1e-12)
    l1 = np.sum(np.abs(diff))
    return {"fro": float(fro), "rel_fro": float(rel_fro), "l1": float(l1)}

def run_sketch_pipeline(X_src, X_tgt, P_full, a_full, b_full, M_full, P_true=None,
                        sketch_fraction=0.1, method="leverage", reg=0.01,
                        n_neighbors=10, seed=0):
    if method == "leverage":
        src_idx, X_src_sk, _, _ = leverage_score_sketch(X_src, sketch_fraction, random_state=seed)
        tgt_idx, X_tgt_sk, _, _ = leverage_score_sketch(X_tgt, sketch_fraction, random_state=seed + 1)
    elif method == "random":
        src_idx, X_src_sk = uniform_sketch(X_src, sketch_fraction, random_state=seed)
        tgt_idx, X_tgt_sk = uniform_sketch(X_tgt, sketch_fraction, random_state=seed + 1)
    else:
        raise ValueError("method must be 'leverage' or 'random'")

    Q_src = build_soft_assignment(X_src, X_src_sk, n_neighbors=n_neighbors, anchor_full_indices=src_idx)
    Q_tgt = build_soft_assignment(X_tgt, X_tgt_sk, n_neighbors=n_neighbors, anchor_full_indices=tgt_idx)

    a_sk = Q_src.T @ a_full
    b_sk = Q_tgt.T @ b_full

    M_sk = pairwise_distances(X_src_sk, X_tgt_sk, metric="euclidean").astype(np.float64)
    M_sk /= max(M_sk.max(), 1e-12)
    P_sketch = ot.sinkhorn(a_sk, b_sk, M_sk, reg=reg)

    P_lift = lift_plan_soft(P_sketch, Q_src, Q_tgt, a_full, b_full, a_sk, b_sk)
    Ybar_lift = barycentric_projection(P_lift, X_tgt)
    Ybar_full = barycentric_projection(P_full, X_tgt)

    out = {
        "P_sketch": P_sketch,
        "P_lift": P_lift,
        "Q_src": Q_src,
        "Q_tgt": Q_tgt,
        "a_sk": a_sk,
        "b_sk": b_sk,
        "P_full_sketch": aggregate_full_plan_to_sketch(P_full, Q_src, Q_tgt),
        "bary_diff_vs_full": float(np.mean(np.linalg.norm(Ybar_full - Ybar_lift, axis=1))),
        "cost_lift_on_full_M": transport_cost(P_lift, M_full),
        "cost_full": transport_cost(P_full, M_full),
    }
    out["rel_cost_diff_vs_full"] = abs(out["cost_lift_on_full_M"] - out["cost_full"]) / max(abs(out["cost_full"]), 1e-12)

    full_cmp = coupling_metrics(P_lift, P_full)
    out["fro_vs_full"] = full_cmp["fro"]
    out["rel_fro_vs_full"] = full_cmp["rel_fro"]

    if P_true is not None:
        true_cmp = coupling_metrics(P_lift, P_true)
        out["fro_vs_true"] = true_cmp["fro"]
        out["rel_fro_vs_true"] = true_cmp["rel_fro"]
    return out

def benchmark_methods_on_simulation(config: SimConfig, transition=(2, 3), fractions=(0.01, 0.1, 0.5, 0.7, 1.0),
                                    n_repeats=3, reg=0.01, n_pcs=30, outdir="."):
    sim = simulate_balanced_bifurcation(config)
    cells = sim["cells"]
    X_counts = sim["X_counts"]
    P_true_all = sim["P_true"]

    X_emb = PCA(n_components=n_pcs, random_state=config.random_state).fit_transform(np.log1p(X_counts))
    cell_emb = pd.DataFrame(X_emb, columns=[f"PC{i+1}" for i in range(n_pcs)])
    cell_emb["time_idx"] = cells["time_idx"].to_numpy()

    src_mask = cells["time_idx"].to_numpy() == transition[0]
    tgt_mask = cells["time_idx"].to_numpy() == transition[1]
    X_src = X_emb[src_mask]
    X_tgt = X_emb[tgt_mask]
    P_true = P_true_all[transition]

    a_full, b_full, M_full, P_full = full_ot(X_src, X_tgt, reg=reg)

    rows = []
    for method in ["leverage", "random"]:
        for frac in fractions:
            for rep in range(n_repeats):
                seed = 1000 * rep + int(frac * 1000)
                res = run_sketch_pipeline(
                    X_src, X_tgt, P_full, a_full, b_full, M_full, P_true=P_true,
                    sketch_fraction=frac, method=method, reg=reg, seed=seed
                )
                rows.append({
                    "method": method,
                    "fraction": frac,
                    "repeat": rep,
                    "bary_diff_vs_full": res["bary_diff_vs_full"],
                    "rel_cost_diff_vs_full": res["rel_cost_diff_vs_full"],
                    "rel_fro_vs_full": res["rel_fro_vs_full"],
                    "rel_fro_vs_true": res.get("rel_fro_vs_true", np.nan),
                })

    results = pd.DataFrame(rows)
    summary = results.groupby(["method", "fraction"], as_index=False).agg(
        bary_mean=("bary_diff_vs_full", "mean"),
        bary_std=("bary_diff_vs_full", "std"),
        rel_cost_mean=("rel_cost_diff_vs_full", "mean"),
        rel_cost_std=("rel_cost_diff_vs_full", "std"),
        rel_fro_full_mean=("rel_fro_vs_full", "mean"),
        rel_fro_full_std=("rel_fro_vs_full", "std"),
        rel_fro_true_mean=("rel_fro_vs_true", "mean"),
        rel_fro_true_std=("rel_fro_vs_true", "std"),
    )

    # plots
    plt.figure(figsize=(7, 4))
    for method in ["leverage", "random"]:
        sub = summary[summary["method"] == method].sort_values("fraction")
        plt.errorbar(sub["fraction"], sub["bary_mean"], yerr=sub["bary_std"].fillna(0), marker="o", capsize=4, label=method)
    plt.xscale("log")
    plt.xlabel("Sketch fraction")
    plt.ylabel("Barycentric diff vs full")
    plt.title(f"Simulation benchmark t{transition[0]}→t{transition[1]}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{outdir}/sim_benchmark_barycentric.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    for method in ["leverage", "random"]:
        sub = summary[summary["method"] == method].sort_values("fraction")
        plt.errorbar(sub["fraction"], sub["rel_fro_true_mean"], yerr=sub["rel_fro_true_std"].fillna(0), marker="o", capsize=4, label=method)
    plt.xscale("log")
    plt.xlabel("Sketch fraction")
    plt.ylabel("Relative Frobenius diff vs true")
    plt.title(f"Simulation benchmark vs ground truth t{transition[0]}→t{transition[1]}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{outdir}/sim_benchmark_trueplan.png", dpi=200)
    plt.close()

    # save a representative latent plot
    plt.figure(figsize=(6, 5))
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green", 4: "tab:red"}
    for t in sorted(cells["time_idx"].unique()):
        sub = cells[cells["time_idx"] == t]
        plt.scatter(sub["z1"], sub["z2"], s=4, alpha=0.3, label=f"t{t}", c=colors[t])
    plt.xlabel("z1")
    plt.ylabel("z2")
    plt.title("Simulated latent dataset")
    plt.legend(markerscale=2)
    plt.tight_layout()
    plt.savefig(f"{outdir}/sim_latent.png", dpi=200)
    plt.close()

    results.to_csv(f"{outdir}/sim_benchmark_repeats.csv", index=False)
    summary.to_csv(f"{outdir}/sim_benchmark_summary.csv", index=False)
    return sim, results, summary

if __name__ == "__main__":
    import os
    outdir = "/mnt/data/ot_sim_benchmark"
    os.makedirs(outdir, exist_ok=True)
    cfg = SimConfig(cells_per_time=2000, n_genes=1000, random_state=42)
    sim, results, summary = benchmark_methods_on_simulation(
        cfg,
        transition=(2, 3),
        fractions=(0.01, 0.1, 0.5, 0.7, 1.0),
        n_repeats=3,
        reg=0.01,
        n_pcs=30,
        outdir=outdir
    )
    print(summary)
