"""
Inspect and visualize data decomposition pipeline.

Shows the full journey:
  raw .npy → interaction matrix R → SVD/PCA/NMF → user/item features

Usage:
  python -m bandit_lib.scripts.inspect_decomposition          # default: yelp + svd
  python -m bandit_lib.scripts.inspect_decomposition --dataset movielens --method pca
  python -m bandit_lib.scripts.inspect_decomposition --dim 10 --dim 20 --dim 50  # compare dims
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# ── Ensure bandit_lib is importable ─────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bandit_lib.data.loaders import (
    DataBundle,
    auto_detect_data_dir,
    load_movielens_npy,
    load_yelp_npy,
)
from bandit_lib.data.transforms import decompose_interactions

# ── Plotting ────────────────────────────────────────────────────
try:
    import matplotlib

    matplotlib.use("TkAgg")  # Use interactive backend on Windows
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[warn] matplotlib not found — text-only output")


def header(msg: str):
    print(f"\n{'=' * 60}")
    print(f"  {msg}")
    print(f"{'=' * 60}")


def inspect_raw(bundle: DataBundle):
    """Print raw data statistics."""
    header(f"Raw Data: {bundle.name}")
    print(f"  user_features : {bundle.user_features.shape}  (dtype={bundle.user_features.dtype})")
    print(f"  item_features : {bundle.item_features.shape}  (dtype={bundle.item_features.dtype})")
    print(f"  interactions  : {bundle.interactions.shape}")
    print(f"  n_users       : {bundle.n_users}")
    print(f"  n_items       : {bundle.n_items}")
    print(f"  user_dim      : {bundle.user_dim}")
    print(f"  item_dim      : {bundle.item_dim}")

    inter = bundle.interactions
    ratings = inter[:, 2]
    print("\n  Interactions:")
    print(f"    count       : {len(inter)}")
    print(f"    rating range: [{ratings.min():.3f}, {ratings.max():.3f}]")
    print(f"    rating mean : {ratings.mean():.3f}  std: {ratings.std():.3f}")
    n_u_active = len(np.unique(inter[:, 0].astype(int)))
    n_i_active = len(np.unique(inter[:, 1].astype(int)))
    print(f"    active users: {n_u_active} / {bundle.n_users}")
    print(f"    active items: {n_i_active} / {bundle.n_items}")
    sparsity = 1.0 - len(inter) / (bundle.n_users * bundle.n_items)
    print(f"    sparsity    : {sparsity:.4%}")

    # Precomputed feature norms
    u_norms = np.linalg.norm(bundle.user_features, axis=1)
    i_norms = np.linalg.norm(bundle.item_features, axis=1)
    print("\n  Precomputed feature norms:")
    print(
        f"    user: mean={u_norms.mean():.4f}  std={u_norms.std():.4f}  min={u_norms.min():.4f}  max={u_norms.max():.4f}"
    )
    print(
        f"    item: mean={i_norms.mean():.4f}  std={i_norms.std():.4f}  min={i_norms.min():.4f}  max={i_norms.max():.4f}"
    )


def inspect_interaction_matrix(bundle: DataBundle):
    """Build and inspect the interaction matrix R."""
    header("Interaction Matrix R  (user x item)")
    inter = bundle.interactions
    n_u = int(inter[:, 0].max()) + 1
    n_i = int(inter[:, 1].max()) + 1

    R = np.zeros((n_u, n_i))
    for row in inter:
        R[int(row[0]), int(row[1])] = float(row[2])

    print(f"  R shape       : {R.shape}")
    print(f"  R dtype       : {R.dtype}")
    print(
        f"  non-zero      : {np.count_nonzero(R)} / {R.size}  ({np.count_nonzero(R) / R.size:.4%})"
    )
    print(f"  rank (approx) : ~{np.linalg.matrix_rank(R[:200, :200])} (estimated on 200x200 block)")

    # Full SVD to see singular value spectrum
    print(f"\n  Computing full SVD of R ({R.shape})... ", end="", flush=True)
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    print("done.")
    print(f"  singular values: {len(S)} total")
    print(f"  top-10 singular values: {np.array2string(S[:10], precision=2, separator=', ')}")
    print(f"  S[0]/S[-1] (condition) : {S[0] / max(S[-1], 1e-12):.1f}")

    # Explained variance ratio
    total_var = np.sum(S**2)
    cumvar = np.cumsum(S**2) / total_var
    for k in [5, 10, 20, 50, 100, 200]:
        if k <= len(S):
            print(f"  dim={k:4d}  explained variance: {cumvar[k - 1]:.4%}")

    return R, U, S, Vt


def inspect_decomposed(bundle_raw: DataBundle, method: str, target_dim: int):
    """Apply decomposition and inspect results."""
    header(f"Decomposition: method={method}, dim={target_dim}")

    bundle_dec = decompose_interactions(bundle_raw, method=method, target_dim=target_dim, seed=42)

    uf = bundle_dec.user_features
    itf = bundle_dec.item_features
    print(f"  user_features : {uf.shape}")
    print(f"  item_features : {itf.shape}")

    u_norms = np.linalg.norm(uf, axis=1)
    i_norms = np.linalg.norm(itf, axis=1)
    print("\n  After L2-norm (should be ~1.0):")
    print(f"    user norms: mean={u_norms.mean():.4f}  std={u_norms.std():.6f}")
    print(f"    item norms: mean={i_norms.mean():.4f}  std={i_norms.std():.6f}")

    # Reconstruction quality: R_hat = user_feats @ item_feats.T
    # Compare with original interaction values
    inter = bundle_raw.interactions
    R_hat = uf @ itf.T

    observed_true = []
    observed_pred = []
    for row in inter:
        u, i, r = int(row[0]), int(row[1]), float(row[2])
        if u < uf.shape[0] and i < itf.shape[0]:
            observed_true.append(r)
            observed_pred.append(R_hat[u, i])
    observed_true = np.array(observed_true)
    observed_pred = np.array(observed_pred)

    if len(observed_true) > 0:
        corr = np.corrcoef(observed_true, observed_pred)[0, 1]
        rmse = np.sqrt(np.mean((observed_true - observed_pred) ** 2))
        print("\n  Reconstruction quality (on observed interactions):")
        print(f"    correlation : {corr:.4f}")
        print(f"    RMSE        : {rmse:.4f}")
        print(f"    true  range : [{observed_true.min():.3f}, {observed_true.max():.3f}]")
        print(f"    pred  range : [{observed_pred.min():.3f}, {observed_pred.max():.3f}]")

    # Compare with precomputed features
    pre_u = bundle_raw.user_features
    pre_i = bundle_raw.item_features
    if pre_u.shape[1] == uf.shape[1]:
        # Same dim — compare dot-product predictions
        R_pre = pre_u @ pre_i.T
        pre_pred = []
        for row in inter:
            u, i = int(row[0]), int(row[1])
            if u < pre_u.shape[0] and i < pre_i.shape[0]:
                pre_pred.append(R_pre[u, i])
        pre_pred = np.array(pre_pred[: len(observed_true)])
        if len(pre_pred) > 0:
            corr_pre = np.corrcoef(observed_true[: len(pre_pred)], pre_pred)[0, 1]
            rmse_pre = np.sqrt(np.mean((observed_true[: len(pre_pred)] - pre_pred) ** 2))
            print("\n  Precomputed features comparison (same dim):")
            print(f"    correlation : {corr_pre:.4f}")
            print(f"    RMSE        : {rmse_pre:.4f}")

    return bundle_dec, observed_true, observed_pred


def plot_all(bundle_raw: DataBundle, R, U, S, Vt, decomposed_results: list, method: str):
    """Generate comprehensive plots."""
    if not HAS_MPL:
        print("\n[skip] Plotting requires matplotlib. Install: pip install matplotlib")
        return

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(
        f"Data Decomposition Inspection — {bundle_raw.name.upper()} ({method.upper()})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # ── 1. Singular value spectrum ───────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogy(S[:200], "b-", linewidth=1.5)
    ax1.set_xlabel("Index k")
    ax1.set_ylabel("Singular value σ_k")
    ax1.set_title("Singular Value Spectrum")
    ax1.grid(True, alpha=0.3)

    # ── 2. Cumulative explained variance ─────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    cumvar = np.cumsum(S**2) / np.sum(S**2)
    ax2.plot(cumvar[:200], "r-", linewidth=1.5)
    for k in [10, 20, 50]:
        if k < len(cumvar):
            ax2.axhline(cumvar[k - 1], color="gray", linestyle="--", alpha=0.5)
            ax2.axvline(k, color="gray", linestyle="--", alpha=0.5)
            ax2.annotate(
                f"k={k}: {cumvar[k - 1]:.1%}",
                (k, cumvar[k - 1]),
                textcoords="offset points",
                xytext=(10, -10),
                fontsize=8,
            )
    ax2.set_xlabel("Number of components k")
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_title("Explained Variance Ratio")
    ax2.grid(True, alpha=0.3)

    # ── 3. Interaction matrix heatmap (subsampled) ───────
    ax3 = fig.add_subplot(gs[0, 2])
    n_show = min(100, R.shape[0], R.shape[1])
    im = ax3.imshow(R[:n_show, :n_show], aspect="auto", cmap="viridis", interpolation="nearest")
    plt.colorbar(im, ax=ax3, fraction=0.046)
    ax3.set_xlabel("Items")
    ax3.set_ylabel("Users")
    ax3.set_title(f"R[:{n_show}, :{n_show}] (interaction matrix)")

    # ── 4. Rating distribution ───────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    ratings = bundle_raw.interactions[:, 2]
    ax4.hist(ratings, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    ax4.axvline(ratings.mean(), color="red", linestyle="--", label=f"mean={ratings.mean():.2f}")
    ax4.set_xlabel("Rating")
    ax4.set_ylabel("Count")
    ax4.set_title("Rating Distribution")
    ax4.legend()

    # ── 5–6. Decomposed features (2D projection) ────────
    for idx, (dim_val, bundle_dec, obs_true, obs_pred) in enumerate(decomposed_results[:2]):
        ax = fig.add_subplot(gs[1, 1 + idx])
        uf = bundle_dec.user_features
        itf = bundle_dec.item_features
        # Project to 2D via first 2 components
        ax.scatter(uf[:, 0], uf[:, 1], s=8, alpha=0.6, c="dodgerblue", label="users")
        ax.scatter(itf[:200, 0], itf[:200, 1], s=4, alpha=0.3, c="tomato", label="items (200)")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_title(f"Features (dim={dim_val}): users & items")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    # ── 7. Reconstruction scatter ────────────────────────
    if decomposed_results:
        dim_val, _, obs_true, obs_pred = decomposed_results[0]
        ax7 = fig.add_subplot(gs[2, 0])
        # Subsample for speed
        n_pts = min(5000, len(obs_true))
        idx_sub = np.random.choice(len(obs_true), n_pts, replace=False)
        ax7.scatter(obs_true[idx_sub], obs_pred[idx_sub], s=2, alpha=0.3, c="purple")
        lim = [min(obs_true.min(), obs_pred.min()), max(obs_true.max(), obs_pred.max())]
        ax7.plot(lim, lim, "r--", linewidth=1, label="y=x")
        corr = np.corrcoef(obs_true, obs_pred)[0, 1]
        ax7.set_xlabel("True rating")
        ax7.set_ylabel("Predicted (θ·x)")
        ax7.set_title(f"Reconstruction (dim={dim_val}, corr={corr:.3f})")
        ax7.legend(fontsize=8)
        ax7.grid(True, alpha=0.2)

    # ── 8. Reconstruction quality vs dim ─────────────────
    if len(decomposed_results) > 1:
        ax8 = fig.add_subplot(gs[2, 1])
        dims = [r[0] for r in decomposed_results]
        corrs = [np.corrcoef(r[2], r[3])[0, 1] for r in decomposed_results]
        rmses = [np.sqrt(np.mean((r[2] - r[3]) ** 2)) for r in decomposed_results]
        ax8.plot(dims, corrs, "bo-", linewidth=2, markersize=6, label="Correlation")
        ax8.set_xlabel("Latent Dimension k")
        ax8.set_ylabel("Correlation", color="b")
        ax8.tick_params(axis="y", labelcolor="b")
        ax8_r = ax8.twinx()
        ax8_r.plot(dims, rmses, "rs--", linewidth=2, markersize=6, label="RMSE")
        ax8_r.set_ylabel("RMSE", color="r")
        ax8_r.tick_params(axis="y", labelcolor="r")
        ax8.set_title("Reconstruction Quality vs Dim")
        ax8.grid(True, alpha=0.2)

    # ── 9. User feature norm distribution ────────────────
    ax9 = fig.add_subplot(gs[2, 2])
    pre_norms = np.linalg.norm(bundle_raw.user_features, axis=1)
    ax9.hist(
        pre_norms, bins=40, alpha=0.6, color="steelblue", label="precomputed", edgecolor="white"
    )
    if decomposed_results:
        dec_norms = np.linalg.norm(decomposed_results[0][1].user_features, axis=1)
        ax9.hist(
            dec_norms,
            bins=40,
            alpha=0.6,
            color="tomato",
            label=f"decomposed (dim={decomposed_results[0][0]})",
            edgecolor="white",
        )
    ax9.set_xlabel("L2 Norm")
    ax9.set_ylabel("Count")
    ax9.set_title("User Feature Norms")
    ax9.legend(fontsize=8)

    plt.savefig(
        str(Path(__file__).parent.parent / "decomposition_inspection.png"),
        dpi=150,
        bbox_inches="tight",
    )
    print("\n  Plot saved to: bandit_lib/decomposition_inspection.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Inspect data decomposition pipeline")
    parser.add_argument("--dataset", choices=["yelp", "movielens"], default="yelp")
    parser.add_argument(
        "--method", choices=["svd", "pca", "nmf", "random_projection"], default="svd"
    )
    parser.add_argument(
        "--dim",
        type=int,
        nargs="+",
        default=[10, 20, 50],
        help="Target dimensions to compare (can specify multiple)",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    # Find data
    data_dir = args.data_dir or auto_detect_data_dir()
    if not data_dir:
        print("ERROR: Cannot find LOCB data directory.")
        print("  Provide --data-dir or ensure a LOCB data directory exists.")
        sys.exit(1)

    print(f"Data directory: {data_dir}")

    # Load raw data
    loader = load_yelp_npy if args.dataset == "yelp" else load_movielens_npy
    bundle_raw = loader(data_dir=data_dir)

    # 1. Raw data inspection
    inspect_raw(bundle_raw)

    # 2. Interaction matrix inspection + full SVD
    R, U, S, Vt = inspect_interaction_matrix(bundle_raw)

    # 3. Decomposition at different dimensions
    decomposed_results = []
    for dim in args.dim:
        bundle_dec, obs_true, obs_pred = inspect_decomposed(bundle_raw, args.method, dim)
        decomposed_results.append((dim, bundle_dec, obs_true, obs_pred))

    # 4. Compare methods at fixed dim
    if len(args.dim) == 1:
        header("Method Comparison (all methods at dim=20)")
        for m in ["svd", "pca", "nmf", "random_projection"]:
            b = decompose_interactions(bundle_raw, method=m, target_dim=20, seed=42)
            R_hat = b.user_features @ b.item_features.T
            inter = bundle_raw.interactions
            true_vals, pred_vals = [], []
            for row in inter:
                u, i, r = int(row[0]), int(row[1]), float(row[2])
                if u < b.user_features.shape[0] and i < b.item_features.shape[0]:
                    true_vals.append(r)
                    pred_vals.append(R_hat[u, i])
            true_vals, pred_vals = np.array(true_vals), np.array(pred_vals)
            corr = np.corrcoef(true_vals, pred_vals)[0, 1]
            rmse = np.sqrt(np.mean((true_vals - pred_vals) ** 2))
            print(f"  {m:20s}  corr={corr:.4f}  RMSE={rmse:.4f}")

    # 5. Plot
    if not args.no_plot:
        plot_all(bundle_raw, R, U, S, Vt, decomposed_results, args.method)


if __name__ == "__main__":
    main()
