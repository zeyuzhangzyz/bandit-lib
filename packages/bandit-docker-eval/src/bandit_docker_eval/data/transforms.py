"""
Data transforms applied within the pipeline.

All transforms operate on a DataBundle and return a new DataBundle.

Feature construction methods grounded in the bandit/RecSys literature:
- **SVD / PCA / NMF**:  LOCB (Ban & He, WWW 2021), EE-Net (Ban, ICLR 2022)
- **ALS**:              Kawale et al. NeurIPS 2015 (Thompson + MF)
- **Content-hybrid**:   LinUCB hybrid (Li et al. WWW 2010)
- **Train-aware split**: avoids information leakage (see ``decompose_interactions``)
"""

from typing import Optional, Tuple

import numpy as np

from .loaders import DataBundle


def svd_reduce(bundle: DataBundle, target_dim: int = 20, seed: Optional[int] = None) -> DataBundle:
    """Reduce user and item features to ``target_dim`` via truncated SVD."""
    rng = np.random.RandomState(seed)

    def _reduce(X: np.ndarray) -> np.ndarray:
        if X.shape[1] <= target_dim:
            # Pad with small noise to reach target_dim
            pad = rng.randn(X.shape[0], target_dim - X.shape[1]) * 1e-4
            return np.hstack([X, pad])
        # Truncated SVD
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        return U[:, :target_dim] * S[:target_dim]

    return DataBundle(
        user_features=_reduce(bundle.user_features),
        item_features=_reduce(bundle.item_features),
        interactions=bundle.interactions,
        name=bundle.name,
        meta={**bundle.meta, "svd_dim": target_dim},
    )


def normalize_features(bundle: DataBundle) -> DataBundle:
    """L2-normalize user and item features to unit sphere."""

    def _norm(X):
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms

    return DataBundle(
        user_features=_norm(bundle.user_features),
        item_features=_norm(bundle.item_features),
        interactions=bundle.interactions,
        name=bundle.name,
        meta=bundle.meta,
    )


def binarize_rewards(bundle: DataBundle, threshold: float = 4.0) -> DataBundle:
    """Convert ratings to binary: 1 if >= threshold, 0 otherwise."""
    new_inter = bundle.interactions.copy()
    new_inter[:, 2] = (new_inter[:, 2] >= threshold).astype(float)
    return DataBundle(
        user_features=bundle.user_features,
        item_features=bundle.item_features,
        interactions=new_inter,
        name=bundle.name,
        meta={**bundle.meta, "binarize_threshold": threshold},
    )


def pca_reduce(
    bundle: DataBundle, target_dim: int = 20, whiten: bool = False, seed: Optional[int] = None
) -> DataBundle:
    """Reduce user and item features via PCA (centered SVD, optional whitening)."""
    rng = np.random.RandomState(seed)

    def _reduce(X: np.ndarray) -> np.ndarray:
        if X.shape[1] <= target_dim:
            pad = rng.randn(X.shape[0], target_dim - X.shape[1]) * 1e-4
            return np.hstack([X, pad])
        centered = X - np.mean(X, axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        projected = U[:, :target_dim] * S[:target_dim]
        if whiten:
            projected /= np.maximum(S[:target_dim], 1e-8)
        return projected

    return DataBundle(
        user_features=_reduce(bundle.user_features),
        item_features=_reduce(bundle.item_features),
        interactions=bundle.interactions,
        name=bundle.name,
        meta={**bundle.meta, "pca_dim": target_dim, "pca_whiten": whiten},
    )


def nmf_reduce(
    bundle: DataBundle, target_dim: int = 20, max_iter: int = 200, seed: Optional[int] = None
) -> DataBundle:
    """Reduce item features via Non-negative Matrix Factorization.

    User features are reduced via truncated SVD since they may contain
    negative values.  Item features are shifted to be non-negative before
    NMF, producing a parts-based representation.
    """
    rng = np.random.RandomState(seed)

    def _nmf(X: np.ndarray) -> np.ndarray:
        if X.shape[1] <= target_dim:
            pad = rng.randn(X.shape[0], target_dim - X.shape[1]) * 1e-4
            return np.hstack([X, pad])
        # Shift to non-negative
        X_nn = X - np.min(X) + 1e-8
        n, m = X_nn.shape
        W = np.abs(rng.randn(n, target_dim)) + 0.1
        H = np.abs(rng.randn(target_dim, m)) + 0.1
        for _ in range(max_iter):
            # Multiplicative update rules (Lee & Seung 2001)
            numerator_H = W.T @ X_nn
            denominator_H = W.T @ W @ H + 1e-10
            H *= numerator_H / denominator_H
            numerator_W = X_nn @ H.T
            denominator_W = W @ H @ H.T + 1e-10
            W *= numerator_W / denominator_W
        return W

    def _svd_fallback(X: np.ndarray) -> np.ndarray:
        if X.shape[1] <= target_dim:
            pad = rng.randn(X.shape[0], target_dim - X.shape[1]) * 1e-4
            return np.hstack([X, pad])
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        return U[:, :target_dim] * S[:target_dim]

    return DataBundle(
        user_features=_svd_fallback(bundle.user_features),
        item_features=_nmf(bundle.item_features),
        interactions=bundle.interactions,
        name=bundle.name,
        meta={**bundle.meta, "nmf_dim": target_dim, "nmf_max_iter": max_iter},
    )


def random_projection(
    bundle: DataBundle, target_dim: int = 20, seed: Optional[int] = None
) -> DataBundle:
    """Reduce features via Gaussian random projection (Johnson-Lindenstrauss)."""
    rng = np.random.RandomState(seed)

    def _project(X: np.ndarray) -> np.ndarray:
        if X.shape[1] <= target_dim:
            pad = rng.randn(X.shape[0], target_dim - X.shape[1]) * 1e-4
            return np.hstack([X, pad])
        R = rng.randn(X.shape[1], target_dim) / np.sqrt(target_dim)
        return X @ R

    return DataBundle(
        user_features=_project(bundle.user_features),
        item_features=_project(bundle.item_features),
        interactions=bundle.interactions,
        name=bundle.name,
        meta={**bundle.meta, "random_proj_dim": target_dim},
    )


def subsample_users(
    bundle: DataBundle, n_users: int = 50, seed: Optional[int] = None
) -> DataBundle:
    """Keep only the top ``n_users`` by interaction count (KMeans-style pool)."""
    user_ids = bundle.interactions[:, 0].astype(int)
    unique, counts = np.unique(user_ids, return_counts=True)

    # Sort by count descending, pick top n
    top_idx = np.argsort(-counts)[:n_users]
    keep_users = set(unique[top_idx].tolist())

    # Filter interactions
    mask = np.array([int(r) in keep_users for r in bundle.interactions[:, 0]])
    new_inter = bundle.interactions[mask].copy()

    # Remap user IDs
    old_to_new = {old: new for new, old in enumerate(sorted(keep_users))}
    for r in range(len(new_inter)):
        new_inter[r, 0] = old_to_new[int(new_inter[r, 0])]

    kept = sorted(keep_users)
    # Index user features by original user IDs.  If any kept ID exceeds
    # the feature array length, fall back to fancy-indexing only the IDs
    # that are in range, then pad with zeros for the rest.
    n_feat = len(bundle.user_features)
    valid_kept = [uid for uid in kept if uid < n_feat]
    if len(valid_kept) == len(kept):
        user_feats = bundle.user_features[kept]
    else:
        dim = bundle.user_features.shape[1]
        user_feats = np.zeros((len(kept), dim), dtype=bundle.user_features.dtype)
        for i, uid in enumerate(kept):
            if uid < n_feat:
                user_feats[i] = bundle.user_features[uid]
    return DataBundle(
        user_features=user_feats,
        item_features=bundle.item_features,
        interactions=new_inter,
        name=bundle.name,
        meta={**bundle.meta, "subsampled_users": n_users},
    )


def decompose_interactions(
    bundle: DataBundle, method: str = "svd", target_dim: int = 20, seed: Optional[int] = None
) -> DataBundle:
    """Re-derive user and item features from the interaction matrix.

    Builds a sparse user-item matrix from ``bundle.interactions`` and applies
    the chosen decomposition to produce new user/item feature vectors.

    Parameters
    ----------
    method : str
        One of ``"svd"``, ``"pca"``, ``"nmf"``, ``"random_projection"``.
    target_dim : int
        Number of latent dimensions.
    """
    rng = np.random.RandomState(seed)
    interactions = bundle.interactions
    n_users = int(interactions[:, 0].max()) + 1
    n_items = int(interactions[:, 1].max()) + 1

    # Build dense user-item matrix
    R = np.zeros((n_users, n_items))
    for row in interactions:
        u, i, r = int(row[0]), int(row[1]), float(row[2])
        R[u, i] = r

    dim = min(target_dim, n_users - 1, n_items - 1)

    if method == "nmf":
        R_nn = R - R.min() + 1e-8
        W = np.abs(rng.randn(n_users, dim)) + 0.1
        H = np.abs(rng.randn(dim, n_items)) + 0.1
        for _ in range(200):
            H *= (W.T @ R_nn) / (W.T @ W @ H + 1e-10)
            W *= (R_nn @ H.T) / (W @ H @ H.T + 1e-10)
        user_feats = W
        item_feats = H.T
    elif method == "pca":
        R_centered = R - np.mean(R, axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(R_centered, full_matrices=False)
        user_feats = U[:, :dim] * S[:dim]
        item_feats = Vt[:dim, :].T * S[:dim]
    elif method == "random_projection":
        proj = rng.randn(n_items, dim) / np.sqrt(dim)
        user_feats = R @ proj
        item_feats = R.T @ (R @ proj)
        # Re-derive via pseudo-inverse style
        U_proj, S_proj, Vt_proj = np.linalg.svd(item_feats, full_matrices=False)
        item_feats = U_proj[:, :dim]
    else:  # svd (default)
        U, S, Vt = np.linalg.svd(R, full_matrices=False)
        user_feats = U[:, :dim] * S[:dim]
        item_feats = Vt[:dim, :].T * S[:dim]

    # L2-normalize
    def _norm(X):
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms

    user_feats = _norm(user_feats)
    item_feats = _norm(item_feats)

    return DataBundle(
        user_features=user_feats,
        item_features=item_feats,
        interactions=interactions,
        name=bundle.name,
        meta={**bundle.meta, "decompose_method": method, "decompose_dim": dim},
    )


# ============================================================================
# Train-aware decomposition (no information leakage)
#
# Reference: The standard LOCB/EE-Net pipeline does SVD on the full
# interaction matrix, which leaks test information into features.
# This function splits interactions by ratio or timestamp before
# decomposing, ensuring features only encode training-set patterns.
# ============================================================================


def decompose_train_test(
    bundle: DataBundle,
    method: str = "svd",
    target_dim: int = 20,
    train_ratio: float = 0.8,
    binarize_threshold: Optional[float] = None,
    seed: Optional[int] = None,
) -> DataBundle:
    """Decompose interactions with a proper train/test split.

    Unlike ``decompose_interactions`` which uses the full matrix,
    this function:
    1. Splits interactions into train/test by ``train_ratio``
    2. Builds R only from training interactions
    3. Derives user/item features from SVD(R_train)
    4. Stores the split in ``meta["train_mask"]`` for downstream use

    The resulting user and item features live in the **same latent space**
    (both come from the same SVD), so ``item^T user`` is a valid
    preference estimate.

    Parameters
    ----------
    method : str
        ``"svd"`` (default) or ``"als"``.
    target_dim : int
        Latent dimension (number of SVD components to keep).
    train_ratio : float
        Fraction of interactions used for feature extraction.
    binarize_threshold : float or None
        If set, ratings >= threshold -> +1, < threshold -> -1.
    """
    rng = np.random.RandomState(seed)
    interactions = bundle.interactions
    n_total = interactions.shape[0]

    # --- Train / test split ---
    perm = rng.permutation(n_total)
    n_train = int(n_total * train_ratio)
    train_idx = perm[:n_train]
    train_mask = np.zeros(n_total, dtype=bool)
    train_mask[train_idx] = True

    train_inter = interactions[train_idx]

    n_users = int(interactions[:, 0].max()) + 1
    n_items = int(interactions[:, 1].max()) + 1

    # --- Build R_train ---
    R = np.zeros((n_users, n_items))
    for row in train_inter:
        u, i, r = int(row[0]), int(row[1]), float(row[2])
        if binarize_threshold is not None:
            r = 1.0 if r >= binarize_threshold else -1.0
        R[u, i] = r

    dim = min(target_dim, n_users - 1, n_items - 1)

    # --- Decompose ---
    if method == "als":
        user_feats, item_feats = _als_decompose(R, dim, rng)
    else:  # svd (default)
        U, S, Vt = np.linalg.svd(R, full_matrices=False)
        user_feats = U[:, :dim] * S[:dim]
        item_feats = Vt[:dim, :].T * S[:dim]

    # --- L2-normalize ---
    user_feats = _l2_normalize(user_feats)
    item_feats = _l2_normalize(item_feats)

    return DataBundle(
        user_features=user_feats,
        item_features=item_feats,
        interactions=interactions,
        name=bundle.name,
        meta={
            **bundle.meta,
            "decompose_method": method,
            "decompose_dim": dim,
            "train_ratio": train_ratio,
            "train_mask": train_mask,
            "binarize_threshold": binarize_threshold,
        },
    )


# ============================================================================
# ALS (Alternating Least Squares) decomposition
#
# Reference: Kawale et al., "Efficient Thompson Sampling for Online
# Matrix-Factorization Recommendation", NeurIPS 2015.
# Unlike SVD which treats missing entries as 0, ALS only fits on
# observed entries — more appropriate for sparse implicit feedback.
# ============================================================================


def _als_decompose(
    R: np.ndarray,
    dim: int,
    rng: np.random.RandomState,
    n_iter: int = 15,
    reg: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Alternating Least Squares on observed entries of R.

    Returns (user_features, item_features) both of shape (n, dim).
    """
    n_users, n_items = R.shape

    # Initialize
    U = rng.randn(n_users, dim) * 0.01
    V = rng.randn(n_items, dim) * 0.01

    # Observed mask
    observed = R != 0

    for _ in range(n_iter):
        # Fix V, solve for U: for each user u,
        # U[u] = (V_obs^T V_obs + reg*I)^{-1} V_obs^T r_obs
        for u in range(n_users):
            mask = observed[u]
            if not mask.any():
                continue
            V_obs = V[mask]
            r_obs = R[u, mask]
            A = V_obs.T @ V_obs + reg * np.eye(dim)
            b = V_obs.T @ r_obs
            U[u] = np.linalg.solve(A, b)

        # Fix U, solve for V
        for i in range(n_items):
            mask = observed[:, i]
            if not mask.any():
                continue
            U_obs = U[mask]
            r_obs = R[mask, i]
            A = U_obs.T @ U_obs + reg * np.eye(dim)
            b = U_obs.T @ r_obs
            V[i] = np.linalg.solve(A, b)

    return U, V


# ============================================================================
# Content-hybrid features
#
# Reference: Li et al. (WWW 2010) LinUCB hybrid model — combines
# collaborative (SVD) and content-based features.
# ============================================================================


def content_hybrid(
    bundle: DataBundle,
    svd_dim: int = 10,
    seed: Optional[int] = None,
) -> DataBundle:
    """Create hybrid features: concat(SVD_embedding, original_feature).

    If the original features already have useful structure (e.g., genre
    one-hot from ``load_movielens_csv``), this preserves it while adding
    collaborative signal from the interaction matrix.
    """
    interactions = bundle.interactions

    if interactions is None or interactions.shape[0] == 0:
        return bundle  # no interactions → can't do collaborative

    n_users = int(interactions[:, 0].max()) + 1
    n_items = int(interactions[:, 1].max()) + 1

    R = np.zeros((n_users, n_items))
    for row in interactions:
        R[int(row[0]), int(row[1])] = float(row[2])

    dim = min(svd_dim, n_users - 1, n_items - 1)
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    svd_user = _l2_normalize(U[:, :dim] * S[:dim])
    svd_item = _l2_normalize(Vt[:dim, :].T * S[:dim])

    # Concat: [SVD_embed | original_feature]
    orig_user = bundle.user_features
    orig_item = bundle.item_features

    # Align dimensions if n_users/n_items differ
    if svd_user.shape[0] < orig_user.shape[0]:
        pad = np.zeros((orig_user.shape[0] - svd_user.shape[0], dim))
        svd_user = np.vstack([svd_user, pad])
    if svd_item.shape[0] < orig_item.shape[0]:
        pad = np.zeros((orig_item.shape[0] - svd_item.shape[0], dim))
        svd_item = np.vstack([svd_item, pad])

    hybrid_user = np.hstack([svd_user[: orig_user.shape[0]], orig_user])
    hybrid_item = np.hstack([svd_item[: orig_item.shape[0]], orig_item])

    return DataBundle(
        user_features=_l2_normalize(hybrid_user),
        item_features=_l2_normalize(hybrid_item),
        interactions=interactions,
        name=bundle.name,
        meta={**bundle.meta, "hybrid_svd_dim": dim},
    )


# ============================================================================
# Shared helpers
# ============================================================================


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms
