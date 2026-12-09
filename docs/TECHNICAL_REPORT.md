# CineHybrid technical report

## Problem and scope

Return the top K movies a user has not rated, with titles, scores and model names. Compare independently implemented recommendation methods on exactly the same candidates and user cohorts. Support new users with genre preferences or initial ratings, and movies represented only by metadata. The eight project stages cover data preparation, baseline/content models, neighborhood filtering, factorization, neural filtering, hybrid/cold start, evaluation and a reproducible CLI.

The executable interface is a CLI. CPU training is intentional: the entire experiment is practical on an ordinary development machine. The implementation has no recommender-library dependency and does not use scikit-learn to implement its algorithms.

## Dataset and exploration

MovieLens Latest Small, generated September 26, 2018, contains 100,836 ratings, 610 users, 9,742 movies and 3,683 tag applications. The downloader preserves the upstream README and license and writes SHA-256 fingerprints for both the archive and extracted files. See [dataset manifest](../reports/baseline/dataset_manifest.json) and [analysis](../reports/baseline/dataset_summary.json).

The loader rejects duplicate user/movie pairs, duplicate movie IDs, missing interaction fields, out-of-range ratings, negative timestamps and references to absent movie metadata. Movie metadata are sorted by original IDs, then mapped to contiguous indices. All raw user and movie IDs remain available for CLI output. Sparse CSR matrices store observations, and an independent binary mask prevents a zero residual from becoming a missing observation.

Rating distributions, interaction density, popularity quantiles and missing metadata counts are exported, rather than inferred from a sampled subset. The following plot shows the observed rating distribution and the training popularity tail:

![Dataset analysis](../reports/baseline/dataset_analysis.png)

Tags are loaded and described but **never used in model features**. Genres are the content source. This avoids future tag leakage and user-generated text noise; title and tag feature experiments are outside this implementation. `(no genres listed)` and missing genres produce a zero feature row, and content scores fall back to popularity when no user profile can be constructed. No additional metadata service is used.

## Experimental protocol and leakage controls

1. Sort each user's interactions by timestamp and split at that user's 70th and 85th percentile timestamps. Equal timestamps always stay on one side of a boundary. These are per-user cutoffs: a user's held-out interactions cannot enter training, but another user's training history can occur later in calendar time. This evaluates historical preference completion, rather than a single calendar-time launch. Set `split_strategy` to `global` for strict shared calendar cutoffs.
2. Before training, select 10% of all user IDs and 10% of all movie IDs with seed 42. Exclude **all** of their ratings from training, even ratings before the training cutoff. All catalogue movie genres remain available, simulating metadata present at item launch. This is a transductive catalogue assumption: release-time availability is not reconstructed.
3. Select 10% of the users present in training and keep at most their last five training ratings. Cohort sizes are rounded down; `sparse_user_fraction=0` selects no users and leaves histories uncapped. This controlled cohort supplies sparse histories. Every model receives the exact same remaining training rows.
4. Fit all models on training only. Select neighborhood settings, MF hyperparameters and neural checkpoints by validation RMSE, then blend weights by validation NDCG@10. Never fit on test ratings or retrain on validation for the published experiment.
5. For validation, filter the user's ratings at or before the training cutoff. For test, filter ratings at or before the validation cutoff. Filtering uses known history, including rows omitted in the sparse simulation; those omitted rows cannot affect fitting. Withheld new users are treated as new arrivals and supply no historical preferences. Their previously withheld interactions are deliberately unavailable to the system.
6. Rank the **entire metadata catalogue**, including movies absent from training. No negative sampling is used in evaluation. Each model sees exactly the same candidate masks and relevant items for a given cohort/user. A single frozen model is used through test; there are no online updates during the test interval.

The main warm cohort contains test rows whose user and item both occur in training. Sparse is the subset for the capped-history users. New-user rows belong to withheld users and training-known movies. Unseen-movie rows belong to training-known users and withheld movies. Relevant items are counted within each cohort: e.g. unseen-movie recall asks whether withheld movies are retrieved while competing against the full catalogue. Warm and sparse cohorts overlap and must not be added together. Naturally absent entities outside the deliberately withheld sets are not included in the controlled cold cohorts.

An initial global-time diagnostic left only eight returning test users and no users in the randomly selected sparse cohort because MovieLens activity clusters in short sessions. The published main experiment therefore uses within-user chronology. Cohort sizes, relevant-user counts and original split rows are saved explicitly. These are chronological per-user partitions, not shuffled ratings or a strict prospective calendar-time benchmark. [Split details](../reports/baseline/split.json) record per-user cutoffs and original entity IDs; the global quantile dates are informational when `strategy` is `per_user`. The global mode is retained for reproducibility, but its diagnostic results are not mixed into the main tables.

## Model formulations

### Popularity

For movie i, `score(i) = log(1 + number of training ratings >= 4)`. Unrated movies get zero. Ties use ascending mapped movie ID. The baseline is non-personalized and its scores are not predicted stars.

### Content

Let `X[i,g]` be binary genre membership multiplied by `idf(g) = 1 + log((1 + number of movies)/(1 + movies with genre g))`. Normalize each movie row to unit length. The user profile is the normalized sum of these vectors weighted by `max(rating - 3, 0)` over training ratings. Score with cosine similarity against each movie. A `1e-9 * popularity` term breaks practically exact content ties. Disliked genres are not subtracted; explicit dislikes can yield no positive profile, in which case popularity is used. Initial ratings and optional genre preferences construct the same kind of profile for onboarding.

Static genre IDF uses the full available metadata catalogue, including held-out items. It contains no rating statistics. Different weights and title/tag text are not fitted to test.

### User and item neighborhood models

Subtract each user's training mean from each observed rating. Compute cosine similarity on the residual vectors, between users or movies. Multiply pairwise similarities by `overlap/(overlap + shrinkage)` and require at least two shared observations. Keep only the largest positive similarities for each target. This reduces unreliable sparse-overlap matches and avoids storing dense item similarities.

User-CF predicts the user's mean plus the similarity-weighted neighbors' residual ratings for an item. Item-CF predicts the user's mean plus the similarity-weighted residual ratings of their known items. Denominators sum similarities only over observed ratings. Empty denominators fall back to `user_mean + shrunk_item_mean - global_mean`, clipped to [0.5, 5]. Item means use 10 global-mean pseudo-observations. Absent users use the global mean as their user mean.

Search neighborhood sizes 20, 40 and 60 and shrinkage settings 10 and 30 as three paired configurations in `configs/default.json`. Cosine and mean centering are fixed choices; the project does not claim to compare every correlation or grid combination.

### Matrix factorization

`r_hat(u,i) = mu + b_u + b_i + p_u · q_i`.

For observed training pairs, use the objective `sum_(u,i) [0.5*(r_hat-r)^2 + 0.5*lambda*(||p_u||^2+||q_i||^2+b_u^2+b_i^2)]`. Regularization contributions occur per observation. Train this observed-rating squared error with L2 penalties on user/item factors and biases. Missing entries do not appear in the objective. The NumPy optimizer shuffles examples, forms batches of at most 256, accumulates gradients with `np.add.at`, and divides each entity's accumulated gradient by its within-batch occurrence count. This is stochastic mini-batch gradient descent with diagonal count preconditioning; repeated IDs receive correctly accumulated gradients. Factor gradients use copies from before the update. The intercept is the fixed training mean.

Compare latent dimensions 16, 32 and 48 with paired learning-rate/regularization settings. Select the parameter trial and epoch with the best validation RMSE. Predictions are clipped to the rating range; checkpoint curves report clipped root MSE, rather than the regularized objective. Unknown entities never use their randomly initialized factors. Both rating prediction and ranking use the same bias fallback: `mu+b_i` for an unknown user and known item, `mu+b_u` for a known user and unknown item, and `mu` if both are unknown. The absent entity contributes neither a factor nor a bias; outputs are clipped to [0.5, 5]. The CLI separately routes cold arrivals to content/popularity.

### Neural collaborative filtering

Architecture: user embedding (32), movie embedding (32), concatenation (64), Dense(64) + ReLU + Dropout(0.1), Dense(32) + ReLU + Dropout(0.1), Dense(1). The bounded output `0.5 + 4.5*sigmoid(z)` predicts rating stars.

Use explicit-rating MSE, Adam with learning rate 0.002, weight decay 0.0001, batch size 2,048 and 25 epochs. The best validation-RMSE checkpoint is restored. Missing ratings are unobserved: there is **no negative sampling** and no claim that missing entries are dislikes. The network learns nonlinear interactions, but observed-rating MSE is only a proxy for ranking quality. Rating supervision makes MF/neural MAE and RMSE directly comparable.

For an unknown user or item, replace the neural output with the common shrunk-mean fallback; random absent-entity embeddings cannot determine rankings. CPU thread count is fixed at two. NumPy, Python and PyTorch seeds are fixed, deterministic PyTorch operations are enabled, and runtime versions are exported.

![MF learning curve](../reports/baseline/mf_learning_curve.png)

![Neural learning curve](../reports/baseline/neural_learning_curve.png)

### Hybrid and switching

Calibrate content, MF and neural score vectors using within-user, within-eligible-candidate empirical percentiles (average ranks for ties, constants = 0.5). Blend the three percentile scores with nonnegative weights summing to one. Select weights on a 0.25 grid using macro validation NDCG@10. Weight selection uses neither test relevance nor test ranks. This is a manually weighted hybrid, not an additional learned ranker.

For histories with c ratings, set `t = min(c/(sparse_history+1), 1)` (denominator 6 in the default configuration) and use weights `t*w + (1-t)*[1,0,0]`, promoting metadata for sparse users. This switching rule is fixed in advance. For an item absent from training, use its content percentile directly. For a wholly unknown user, use content given onboarding preferences, otherwise popularity. Candidates come from the full catalogue; there is no approximate retrieval stage.

The `hybrid_without_neural` ablation sets the neural weight to zero and retunes the other two weights on validation using the same rules. If validation selects a zero neural weight for the full hybrid, the ablation can legitimately be identical. The system does not force a component to help just to obtain a favorable comparison.

## Evaluation and results

Relevance means a rating of at least 4 stars, a conventional strong positive preference on this 0.5–5 scale. Report binary Precision, Recall and NDCG at K = 5, 10, 20. Precision divides by the requested K even when fewer candidates are available; recall divides by all relevant cohort items; IDCG is the ideal binary ranking at that K. Metrics are macro-averaged across users with at least one relevant cohort test item. Users without relevant items are excluded from those averages and counted separately. Coverage includes the recommendations for every cohort user, even those with no relevant item.

MAE and RMSE are computed over observed cohort ratings only, for user-CF, item-CF, MF and neural models. They are omitted for content, popularity and hybrid percentile scores. Ranking scores from different standalone models are not comparable star ratings.

[Complete measured tables](../reports/baseline/results.md) include every model, K and cohort, rating errors, catalogue coverage and runtime. [Per-user metrics](../reports/baseline/per_user_metrics.csv) allow independent inspection. Selected-model fit time and all hyperparameter trial fit times are separated; hybrid fit time means blend tuning and excludes already trained components. Reported latency measures a single full-catalogue score call per evaluated user, including active hybrid component scoring, excluding sorting, disk I/O and model loading. It is a local development measurement, not service throughput or a repeated load-test percentile.

![Model comparison](../reports/baseline/model_comparison.png)

The measured conclusion is generated from actual values at the end of the results document. The warm validation set contains 11,039 observed ratings after known-entity filtering. One seed and one chronological split do not establish significance or universal superiority.

### Measured baseline summary

These tables summarize the regenerated default run; ranking columns use K=10 and coverage is a fraction of the 9,742-movie catalogue. All models use the same candidates within each user/cohort.

| model | precision | recall | ndcg | catalogue_coverage |
| --- | --- | --- | --- | --- |
| popularity | 0.0428 | 0.0536 | 0.0648 | 0.0089 |
| content | 0.0086 | 0.0098 | 0.0114 | 0.1162 |
| user_cf | 0.0045 | 0.0073 | 0.0056 | 0.0593 |
| item_cf | 0.0033 | 0.0060 | 0.0048 | 0.1365 |
| mf | 0.0086 | 0.0079 | 0.0099 | 0.0259 |
| neural | 0.0076 | 0.0109 | 0.0083 | 0.0036 |
| hybrid | 0.0086 | 0.0098 | 0.0114 | 0.1162 |
| hybrid_without_neural | 0.0086 | 0.0098 | 0.0114 | 0.1162 |

Warm observed-rating errors (10,837 ratings):

| model | mae | rmse |
| --- | --- | --- |
| user_cf | 0.7343 | 0.9641 |
| item_cf | 0.7247 | 0.9632 |
| mf | 0.6961 | 0.9070 |
| neural | 0.6988 | 0.9118 |

Selected hybrid by cohort:

| cohort | users | ranking_users | precision | recall | ndcg |
| --- | --- | --- | --- | --- | --- |
| warm | 539 | 514 | 0.0086 | 0.0098 | 0.0114 |
| sparse | 53 | 53 | 0.0132 | 0.0121 | 0.0213 |
| new_users | 60 | 55 | 0.0218 | 0.0315 | 0.0286 |
| unseen_movies | 358 | 263 | 0.0000 | 0.0000 | 0.0000 |

Validation selected hybrid weights `[1.0, 0.0, 0.0]` and ablation weights `[1.0, 0.0, 0.0]` (content, MF, neural). The selected hybrid therefore reduces to content and supplies no measured warm ranking improvement. Popularity has the highest warm and sparse NDCG@10 and ties the hybrid for no-preferences new users. Hybrid unseen-movie NDCG@10 is zero; the metadata fallback is implemented, but this run does not demonstrate useful cold-item retrieval. Content/hybrid coverage is higher than popularity, at lower warm relevance accuracy.

For standalone MF, cold-user ranking now uses the same learned-bias fallback as its rating predictions. Its new-user RMSE is 0.8539. That is a model-level offline comparison; the CLI explicitly routes cold arrivals to content or popularity. The regenerated run took 77.7 seconds on the recorded environment. Timing varies by machine and load.

## Failure analysis and popularity bias

`failure_cases.csv` records the five lowest hybrid NDCG@10 users per cohort, with both original user IDs and mapped indices. `failure_examples.json` includes their recommended and relevant movie titles. `per_user_metrics.csv` records all user/model/K metrics, making missed relevant items reproducible. The CLI can demonstrate recommendations for these user IDs, but its output is not an exact replay of an offline failure: serving filters all known dataset ratings and routes cold users to content/popularity. Reproduce an offline failure using the saved split, `candidate_mask`, the model score and `top_k`.

Popularity bias is quantified through `mean_recommended_train_count` and catalogue coverage in the ranking CSV. Compare these alongside NDCG: accurate popular-item recommendations may cover little of the catalogue; genre similarity can expand coverage but repeatedly promote semantically similar long-tail items without enough evidence. Within-content ties can produce generic franchise-heavy results. The item cold-start switch can overpromote an unseen genre match because percentile scores have no absolute confidence estimate. Compare unseen-movie metrics before claiming a cold-start benefit.

The new-user experiment measures the no-preferences fallback. Genre/initial-rating onboarding is demonstrated interactively but has no claimed offline metric improvement; deriving onboarding tastes from test positives would leak labels. Controlled sparse histories and randomly withheld catalogue items are simulations, not user acquisition studies. Static genres and stale 2018 activity limit recommendations for current tastes. There are no demographics, exposure logs, causal relevance labels, online A/B measurements, production scaling claims or externally enriched metadata.

## Reproducibility and deliverable map

Use the commands in the root README. Configuration, dataset fingerprint, runtime versions, original entity cohorts, exact partitions, all grid results, learning curves and the saved model are exported together. Load only trusted local pickle artifacts. Tests independently check hand-computed ranking values, empty-truth averaging, ties, rated-item exclusion, preference onboarding, absent neighbors/metadata, cold latent factors, chronology, entity exclusion, sparse caps, a zero sparse fraction, consistent MF cold-user fallback and seeded learning.

| Project stage | Implementation / evidence |
| --- | --- |
| 1. Data and EDA | `data.py`, dataset summary, split CSVs/JSON, dataset plot |
| 2. Popularity and content | `Popularity`, `Content` in `models.py` |
| 3. User and item CF | `Neighborhood`, validation hyperparameter trials |
| 4. Factorization | `MatrixFactorization`, trials and learning curves |
| 5. Neural model | `RatingMLP`, `NeuralCF`, rating comparisons |
| 6. Hybrid / cold start | `Hybrid`, weight search, four cohort result tables |
| 7. Evaluation | `metrics.py`, `evaluation.py`, per-user and aggregate results |
| 8. App / reproducibility | CLI, configuration, tests, saved artifact and this report |

## References

F. Maxwell Harper and Joseph A. Konstan (2015). *The MovieLens Datasets: History and Context*. ACM TiiS 5(4). DOI: https://doi.org/10.1145/2827872.

Xiangnan He et al. (2017). *Neural Collaborative Filtering*. https://arxiv.org/abs/1708.05031. This project's explicit-rating MLP is inspired by the embedding/MLP formulation; it does not reproduce the paper's implicit-loss experiments or implement optional NeuMF.

MovieLens download and license: https://grouplens.org/datasets/movielens/latest/ and the retained `data/raw/ml-latest-small/README.txt`. Source code and dataset terms are separate; the upstream dataset is not committed to version control.
