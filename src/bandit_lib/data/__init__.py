"""Data loading, transforms, and pipeline."""

from .bandit_datasets import (
    BANDIT_DATASET_TABLE,
    DATASET_META,
    CIFAR10_3DBandit,
    CIFAR10Bandit,
    MNIST2DBandit,
    MNISTBandit,
    MovieLensBandit,
    NotMNIST2DBandit,
    NotMNISTBandit,
    YelpBandit,
    create_bandit_dataset,
)
from .block_fit_diagnostics import (
    RecommendationBlockSplit,
    evaluate_block_embedding_mlp,
    evaluate_block_masked_mf,
    make_block_model_selection_split,
    plot_block_fit,
)
from .fit_diagnostics import (
    RecommendationFitSweep,
    evaluate_small_mlp,
    make_model_selection_split,
    plot_fit_sweep,
    sweep_svd_dimensions,
)
from .loaders import (
    LOADER_TABLE,
    DataBundle,
    load_amazon_reviews_2023,
    load_kuairec,
    load_lastfm_2k,
)
from .pipeline import TRANSFORM_TABLE, DataPipeline, summarize_bundle
from .recommendation import (
    PreparedRecommendationData,
    RecommendationFactorization,
    factorize_recommendation_interactions,
    prepare_recommendation_data,
)
from .snapshots import (
    DEFAULT_USER_TIERS,
    fetch_snapshot,
    load_snapshot_manifest,
    materialize_user_sample,
    normalize_user_tiers,
    package_snapshot,
    select_snapshot_entry,
    write_preprocessed_snapshot,
    write_snapshot_manifest,
)
from .storage import DEFAULT_STORAGE_ROOT, ProjectDataStore
