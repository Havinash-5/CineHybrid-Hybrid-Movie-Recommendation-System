# CineHybrid — Hybrid Movie Recommendation System

A reproducible Python movie recommendation project with independently implemented algorithms, a saved-model CLI, controlled cold-start experiments, and measured results.

**Stack:** Python · NumPy · Pandas · SciPy · PyTorch · Matplotlib · pytest

Implements popularity, genre content filtering, user-CF, item-CF, explicit matrix factorization, neural collaborative filtering, and a calibrated weighted hybrid. Includes a separately tuned hybrid without the neural component.

## Start here

If you already completed setup and training, use the saved local model with the commands below. A fresh checkout needs the Fresh setup steps first; the dataset, virtual environment and model are excluded from Git.

```bash
source .venv/bin/activate
cinehybrid recommend --user 1 --k 10
cinehybrid recommend --new-user --genres Action Comedy --k 10
cinehybrid recommend --new-user --rating 1:5 --rating 260:4.5 --k 5 --json
pytest -q
```

Movie IDs are original MovieLens IDs; for example, `1` is *Toy Story (1995)*. A new user without preferences receives popularity recommendations. An unknown numeric user ID also takes the cold-start fallback. If a known ID belongs to a deliberately withheld training user, the interface reports the cold-start strategy explicitly.

## Fresh setup

Use Python 3.10 or newer. These commands target Linux/macOS; on Windows activate with `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

cinehybrid download
cinehybrid train --config configs/default.json --output artifacts/default
pytest -q
```

CPU PyTorch avoids unnecessary GPU dependencies. `requirements.txt` pins the direct dependencies used for the published run; `pyproject.toml` also declares compatible ranges for installing the package. Exact environment versions are recorded with the results. Training is intentionally CPU based; timing varies by hardware.

Dataset downloads use verified HTTPS. If your network uses a custom CA, configure a trusted certificate bundle through `SSL_CERT_FILE`; do not disable TLS verification. An existing official ZIP can be supplied with `cinehybrid download --archive /path/to/ml-latest-small.zip`.

## Dataset

[MovieLens Latest Small, GroupLens](https://grouplens.org/datasets/movielens/latest/), generated September 26, 2018:

- 100,836 ratings, 610 users, 9,742 movies, 3,683 tag applications.
- Rating matrix density: 1.697%; 34 movies have no listed genre.
- Genres and training ratings drive features; tags are inspected but excluded from modeling to avoid future-tag leakage.
- Original CSVs, upstream README/license, archive and SHA-256 manifest live in `data/raw/` and are excluded from Git.

The verified archive SHA-256 is `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436`. The latest-small URL can change; preserve the archive and manifest when reproducing this exact run. Acknowledge Harper & Konstan (2015), [*The MovieLens Datasets: History and Context*](https://doi.org/10.1145/2827872). Dataset usage terms remain in its bundled README.

## Project layout

```text
.
├── README.md
├── .gitignore                 # exclude local data, models, environments and caches
├── pyproject.toml              # installable package and CLI entry point
├── requirements.txt           # tested direct dependency versions
├── configs/default.json       # splits, seeds, grids and training parameters
├── src/cinehybrid/
│   ├── data.py                # validated loading, download, IDs and splits
│   ├── models.py              # all core recommendation implementations
│   ├── metrics.py             # top-K, Precision, Recall and NDCG
│   ├── evaluation.py          # candidates, cohorts and weight selection
│   ├── pipeline.py            # experiment runner and artifact generation
│   └── cli.py                 # download / train / recommend
├── tests/                     # metrics, leakage, ranking and fallback checks
├── scripts/snapshot_results.py
├── docs/TECHNICAL_REPORT.md   # methods, protocol, analysis and limitations
├── reports/baseline/          # small, reviewable measured results and plots
├── data/raw/.gitkeep          # dataset destination; download during setup
└── artifacts/.gitkeep         # run destination; generated during training
```

## Training and evaluation

```bash
cinehybrid train
python scripts/snapshot_results.py
```

The default protocol is chronological **within each user**, with 70% training, 15% validation and 15% test before entity exclusions. Timestamp ties remain together. Ten percent of users and ten percent of movies are withheld completely from training. Ten percent of remaining training users have histories capped at five ratings. Full-catalogue evaluation uses identical candidates across models. Relevant means rating ≥ 4; macro ranking averages exclude users with no relevant cohort item and report their count.

Hyperparameters, epochs and hybrid weights use validation only. Test interactions never train a model. Per-user chronology allows another user's training ratings to occur later in calendar time; it is not a strict shared-time launch estimate. `split_strategy: "global"` supports that alternative, but the initial diagnostic found very few returning users and no sparse-cohort users. The published tables all use the default per-user protocol.

All run artifacts are written to the requested output directory: exact split interactions and entity IDs, dataset manifest/summary, configuration, runtime versions, hyperparameter and blend searches, Precision/Recall/NDCG at 5/10/20, MAE/RMSE where scores predict stars, coverage, popularity exposure, fit times, score-call latency, learning curves, failure examples and `model.pkl`.

The saved artifact includes all fitted models and shared preprocessing; recommendation commands do not retrain. Only load pickle files you generated or trust. The artifact contains source data for serving-time exclusion. Serving excludes every known rating in that dataset; offline evaluation instead excludes ratings known at each user's chronological cutoff. Held-out preferences do not enter the trained user profiles.

## Configuration and generated files

Run commands from the repository root. Edit a copy of `configs/default.json` for additional experiments:

| Setting | Meaning |
| --- | --- |
| `seed`, `torch_threads` | Random seed and PyTorch CPU thread count |
| `split_strategy` | `per_user` chronology or shared `global` timestamp cutoffs |
| `train_fraction`, `validation_fraction` | Timestamp quantiles; both positive and their sum below one |
| `cold_user_fraction`, `cold_item_fraction` | Fractions of all mapped entities withheld from training |
| `sparse_user_fraction`, `sparse_history` | Fraction of training users whose history is capped, and the cap; zero fraction disables capping |
| `relevance_threshold`, `ks` | Evaluation relevance and cutoffs; keep K=10 for the generated summary and failure analysis |
| `cf_trials` | Paired neighborhood-size/shrinkage configurations, selected by validation RMSE |
| `mf_trials` | Paired factor-count, learning-rate, regularization and epoch configurations |
| `neural` | Embedding width, hidden widths, learning rate, weight decay, epochs and batch size |
| `hybrid_weight_step` | Weight-grid spacing that divides one; selection always uses validation NDCG@10 |

Entity fractions lie in [0, 1] and cohort sizes round down. Keep enough users/items for nonempty training and warm validation; `sparse_history` must be a positive integer. `relevance_threshold` changes evaluation relevance; the popularity baseline still counts training ratings of at least four and content profiles still weight `max(rating-3, 0)`.

The `train_interactions.csv`, `validation_interactions.csv` and `test_interactions.csv` files record exact partitions after training exclusions/caps; deliberately withheld early rows and discarded sparse history are absent from the training export. `split.json` records cutoffs and cohort IDs. `dataset_manifest.json` records source fingerprints, while `environment.json` and `selected_models.json` record versions, chosen settings and measured runtimes. The learning-curve, trial, aggregate, per-user and failure files are generated by `pipeline.py`; `results.md` describes their measurement boundaries. A single score call per user supplies latency estimates, with zero-weight latent components skipped.

`scripts/snapshot_results.py` copies JSON, CSV, Markdown and PNG results to the requested report directory, excluding exact interaction CSVs and the model binary. It overwrites matching files; use a different `--destination` for experiments. The `demo_*.json` files are CLI captures and must be refreshed separately when publishing a new baseline. `tests/conftest.py` supplies the shared tiny dataset; the other test files check data/splits, ranking metrics and model/serving behavior.

## Results

See [complete measured results](reports/baseline/results.md), [technical report](docs/TECHNICAL_REPORT.md), [ranking CSV](reports/baseline/ranking_metrics.csv), and [rating CSV](reports/baseline/rating_metrics.csv).

<!-- measured-summary -->
Measured on 539 warm test users (514 with at least one relevant item), 53 sparse users, 60 withheld new users, and 358 users with withheld-movie test interactions. These cohorts overlap. Full catalogue: 9,742 movies.

| Model | Warm NDCG@10 | Coverage@10 |
| --- | ---: | ---: |
| popularity | 0.0648 | 0.89% |
| content | 0.0114 | 11.62% |
| user_cf | 0.0056 | 5.93% |
| item_cf | 0.0048 | 13.65% |
| mf | 0.0099 | 2.59% |
| neural | 0.0083 | 0.36% |
| hybrid | 0.0114 | 11.62% |
| hybrid_without_neural | 0.0114 | 11.62% |

MF achieved warm-test RMSE **0.9070 stars** on 10,837 observed ratings; neural CF achieved **0.9118**. Popularity had the highest warm- and sparse-user NDCG@10 and tied for best in the no-preferences new-user cohort. The hybrid had zero unseen-movie NDCG@10. Validation chose hybrid weights `[1.0, 0.0, 0.0]` (content, MF, neural), so the selected hybrid and its ablation reduce to content ranking. This run demonstrates **no hybrid ranking improvement**. Content covered more of the catalogue, with weaker relevance accuracy. The code supports all three components; the saved checkpoint preserves the validation-selected result.

The complete run took approximately **77.7 seconds** on this workspace CPU configuration. Fifteen automated tests pass. See the results/environment files for the exact protocol and timing limits.
<!-- /measured-summary -->

![Ranking comparison](reports/baseline/model_comparison.png)

Scores from content, popularity and hybrid are ranking scores, not predicted stars. MAE/RMSE are reported only for the four explicit-rating models. Timing is a local CPU measurement of full-catalogue scoring, excluding model load, I/O and sorting; hybrid tuning time excludes component fitting. Read these measurements alongside the recorded environment and cohort sizes.

## CLI examples

```bash
# Select any trained model
cinehybrid recommend --user 1 --model mf --k 5
cinehybrid recommend --user 1 --model item_cf --k 10

# New user, no preferences
cinehybrid recommend --new-user --k 10

# Onboarding: quote any multiword genre name
cinehybrid recommend --new-user --genres Adventure Sci-Fi --k 5
cinehybrid recommend --new-user --rating 1:5 --rating 296:4 --k 5 --json

# Separate experiment output or artifact
cinehybrid train --config configs/default.json --output artifacts/my-run
cinehybrid recommend --artifact artifacts/my-run/model.pkl --user 1 --k 10
```

Model names: `popularity`, `content`, `user_cf`, `item_cf`, `mf`, `neural`, `hybrid`, `hybrid_without_neural`. K must be 1–100; if fewer eligible movies exist, the CLI returns that smaller count. Each result includes rank, original movie ID, title, genres, score and the model used. JSON also records the requested model and actual fallback strategy.

## Tests and limitations

```bash
pytest -q
```

Tests cover consistent MF cold-user predictions, disabled sparse-history simulation, independently hand-computed ranking metrics, ties, no-relevance users, exclusion of already rated items, genre/initial-rating onboarding, absent neighbors, missing metadata, cold latent-factor fallback, deterministic learning, per-user/global chronology, entity exclusions, sparse caps and candidate-mask calibration.

This is an offline portfolio project on historical 2018 data. The rating objective does not directly optimize ranking; genre features are coarse; exposure and popularity bias remain. Cold-start simulations do not measure real onboarding impact. Results use one seed and one chronological split and do not establish significance, production scale or business impact. The hybrid may underperform simpler methods; conclusions follow the tables.

