# Real-data pipeline: from raw files to bandit environments

The repository contains code only. It does not redistribute raw or processed
datasets. Every real-data environment is rebuilt from the official files with the
three steps below.

## 1. Download the raw files

```bash
uv sync --extra data
uv run python scripts/download_raw_datasets.py --raw-root data/raw \
  --datasets movielens lastfm amazon kuairec yelp --amazon-category All_Beauty
```

| Dataset | Official source | Terms | Raw file used | Automatic download |
|---|---|---|---|---|
| MovieLens 32M | [GroupLens](https://grouplens.org/datasets/movielens/32m/) | [GroupLens license](https://files.grouplens.org/datasets/movielens/ml-32m-README.html): research use, no commercial use; redistribution only under the same conditions | `ml-32m/ratings.csv` | yes |
| Last.fm (HetRec 2011) | [GroupLens HetRec 2011](https://grouplens.org/datasets/hetrec-2011/) | non-commercial use (`readme.txt` in the archive); cite the HetRec 2011 workshop | `lastfm/user_artists.dat` | yes |
| Amazon Reviews 2023 | [McAuley Lab](https://amazon-reviews-2023.github.io/) | see the dataset page; cite Hou et al. (2024) | `amazon_reviews_2023/<Category>.jsonl.gz` | yes, one category per call |
| KuaiRec | [KuaiRec](https://github.com/chongminggao/KuaiRec) | CC BY-SA 4.0, cite Gao et al. (CIKM 2022) | `KuaiRec.zip` or `KuaiRec/data/{small,big}_matrix.csv` | tried; manual fallback if Zenodo refuses |
| Yelp Open Dataset | [Yelp](https://business.yelp.com/data/resources/open-dataset/) | Yelp dataset terms of use (accept on the website) | `yelp/yelp_academic_dataset_review.json` | no, manual |

Read each dataset's terms before use. The script prints the link for each one.

## 2. Build processed snapshots

```bash
uv run python scripts/prepare_recommendation_snapshots.py \
  --raw-root data/raw \
  --output data/processed/snapshots-v1 \
  --datasets movielens lastfm kuairec \
  --user-tiers 1000 10000
```

What the builder does, in order:

1. **Parse** the raw file in chunks (CSV) or streams (JSON lines), so the large
   MovieLens and Yelp files are never loaded at once.
2. **k-core filter** on the whole source (`--k-core`, default 5), repeated until
   every remaining user and item has at least k interactions.
3. **Map rewards** to `[0, 1]`:
   - MovieLens, Yelp, Amazon: continuous `(rating - r_min) / (5 - r_min)` with
     `r_min` = 0.5 for MovieLens and 1 otherwise, or binary
     `rating >= --positive-rating-threshold` (default 4).
   - Last.fm: continuous `log(1 + plays)` min-max scaled to `[0, 1]`; binary marks
     every observed user-artist pair as 1.
   - KuaiRec: continuous `clip(watch_ratio / --watch-ratio-cap, 0, 1)` (cap 2);
     binary `watch_ratio > --binary-watch-ratio-threshold` (default 2).
4. **Select users**: each tier keeps the most active users (ties broken by id),
   so tiers are nested: the 1k users are a subset of the 10k users.
5. **Split per user**: the last 20% of each user's events, by timestamp, form the
   evaluation split; datasets without timestamps use a seeded random 20%
   (`--train-ratio`, `--seed`). A user with one event keeps it in training.
6. **Fit features on the training split only**: randomized SVD of the sparse
   user-item matrix gives user and item factors of dimension `--dim` (default 20).
   Evaluation rows never enter the fit.
7. **Write** each snapshot as columnar arrays (`uint32` user and item ids,
   `float32` rewards, factors, train mask) with a `meta.json` that records every
   parameter, plus a ZIP and a `manifest.json` with SHA-256 checksums.

Interactions stay sparse, so a 100k-user snapshot is a table of observed
interactions, not a dense matrix.

## 3. Validate and use

```bash
uv run python scripts/validate_recommendation_snapshots.py \
  --root data/processed/snapshots-v1 --output data/processed/snapshots-v1/validation.json
```

The validator recomputes every checksum, checks every ZIP, and loads every
snapshot. An extracted snapshot directory is loaded with
`bandit_lib.data.loaders.load_preprocessed` and passed to the `real_data`
environment (see the README).

To share processed snapshots with collaborators, host the ZIPs yourself where the
dataset terms allow it, pass `--archive-base-url` to the builder, and let others
fetch them with `scripts/fetch_recommendation_snapshot.py --manifest <url>`.

## Direct loaders

For small experiments the loaders read the raw files directly and run the
k-core filter, split and factor fit in memory:

```python
from bandit_lib.data import load_kuairec, load_lastfm_2k

lastfm = load_lastfm_2k("data/raw", dim=20, k_core=5, feedback_type="continuous")
kuairec = load_kuairec("data/raw", matrix="small", feedback_type="continuous")
```

## Representation diagnostics

`scripts/analyze_recommendation_fit.py` checks how well the chosen factor
dimension predicts held-out feedback (validation rows are carved from the
training split only). The factor dimension is an environment choice; changing it
changes the task as well as the measured performance.

## Run wrappers

`scripts/runs/` holds shell wrappers for the long jobs above. Each one records
the git commit, command, input and output paths next to its log. Paths default
to `data/raw`, `data/snapshots` and `outputs/fit` inside the repository and can
be overridden by environment variables (for example `RAW_DATA_ROOT`,
`SNAPSHOT_OUTPUT_ROOT`, `FIT_SNAPSHOT`):

| Script | Job |
|---|---|
| `prepare_recommendation_snapshots.sh` | build the 1k/10k/100k-user snapshots |
| `validate_recommendation_snapshots.sh` | recompute hashes and load every snapshot |
| `recommendation_fit_sweep.sh` | SVD / embedding-MLP representation sweep (CPU) |
| `recommendation_block_fit_gpu.sh` | A/B/C/D cold-start fit sweep (one CUDA device) |
| `recommendation_residual_neumf_gpu.sh` | bias-dot against residual NeuMF (CUDA) |
| `setup_cuda_torch.sh` | create the separate `.venv-cuda` with a CUDA PyTorch wheel |
