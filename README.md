# Stochastic Heuristic Embedding (SHE)

SHE learns a parametric embedding (an MLP encoder) by matching **standardized geometric statistics of random point sets** between the input space and the latent space. Each step:
1. Draw B random sets of N training points.
2. Compute a heuristic for every set in both spaces (e.g. MST length, greedy-path length, log simplex volume).
3. Z-score each vector of B values within the batch.
4. Minimize the squared difference.

## Install

```bash
pip install -e .              # the `she` library: numpy + torch only
pip install -e .[bench,dev]   # plus the benchmark (official baselines, configs, tests)
```

For exact versions, install `requirements-lock.txt` plus a PyTorch build for your CUDA.

## Use

```python
from she import SHE

model = SHE(heuristic="mst_length", set_size=5, sets_per_batch=16, latent_dim=8, seed=0)
Z_train = model.fit_transform(X_train)   # X: (n, d) standardized features
Z_test = model.transform(X_test)         # parametric: new points need no refit
model.history_                           # loss and gradient norm during training
```

| Heuristic | Value per set | Valid set sizes |
|---|---|---|
| `pairwise` | distance between the two points (**Pairwise SHE**) | N = 2 |
| `greedy_path` | greedy nearest-neighbor path length (order chosen in the input space) | N ≥ 3 |
| `mst_length` | total length of the input-space MST's edges | N ≥ 3 |
| `distance_to_centroid` | sum of distances to the set centroid | N ≥ 3 |
| `cosine_coherence` | norm of the mean unit vector from the centroid | N ≥ 3 (it is 0 at N = 2) |
| `log_volume` | log volume of the (N−1)-simplex | 3 ≤ N ≤ U + 1 |

Invalid combinations raise `InvalidConfiguration` instead of training on noise. `epochs=0` returns the untrained encoder, which is useful as a control.

**Options:**
- `sampling="uniform"` (default) uses the benchmark random-key sampler. It generates a key for every training row in each set.
- `sampling="uniform_sparse"` uses partial Fisher-Yates sampling with O(B N^2) work and O(B N) storage. It samples the same distribution but changes the seeded draws. The paper reports the original sampler.
- `"knn_walk"` and `"knn_tree"` grow each set along the training kNN graph (`knn` neighbors), as a random walk or a random tree. This is **local SHE**.
- `lr_schedule="cosine"` anneals the learning rate to 0 over training.

## Benchmark

`she_bench` runs the paper's experiments from YAML configs (`configs/`). Each config expands into a fixed list of jobs, one per (dataset, seed, method, setting, latent dimension). Every job:
1. splits the data 50/50 with stratification;
2. standardizes it with training statistics;
3. fits the method on the training half;
4. trains classifiers on the training embedding and scores them on the test embedding;
5. saves one JSON file with metrics, timings, quality measures and provenance (git commit, packages, hardware).

```bash
she-bench count   configs/smoke.yaml                 # jobs and progress
she-bench run     configs/smoke.yaml --jobs 0 1 2    # finished jobs are skipped
she-bench collect configs/smoke.yaml                 # -> <results>/smoke/results.csv
```

```python
from she_bench.selection import select   # nested, leave-one-dataset-out, median (and oracle) selection
# Compare pooling source seed/dimension ranks with giving each source dataset equal weight.
# select(df, which=("lodo", "lodo_equal"))
```

**Methods:**
- **Controls:** `raw`, `pca`, `random_projection`, `untrained`.
- **Official packages:** `phate`, `umap`, `parametric_umap` (TensorFlow), `tsne` (openTSNE), `trimap` (new points by kNN interpolation).
- **Authors' code:** `topoae` (vendored in `src/she_bench/_vendor/topoae`).
- **Our implementations,** with the same encoder as SHE:
  - `autoencoder`, `vae`
  - `ptsne`: parametric t-SNE (van der Maaten 2009)
  - `scarf`
  - `pmds`: parametric metric MDS
  - `hpmds`: hyperbolic parametric MDS

Classifiers are tuned on small grids by cross-validation on the training embedding only (`tune_classifiers`). 2-D embeddings are saved for figures (`save_embeddings_dims`). Quality measures include Kruskal stress-1 with optimal scaling.

**Data:** `SHE_DATA_ROOT` points to a folder of `<dataset>/X.csv` and `y.csv`. The ten paper datasets are checked against their verified shapes and class counts (`src/she_bench/data.py`). Results go to `SHE_RESULTS_ROOT` (default `results_bench/`).

**Synthetic data and input variants:** a dataset name can also be synthetic or a rescaled variant.
- **Synthetic:** `syn_<manifold>_n<N>_eta<noise>_pad<P>` or `..._rot<D>` (randomly rotated into D dimensions, distances unchanged), with manifolds `swiss_roll`, `swiss_roll_hole`, `s_curve`, `sphere`, `flat_torus`, `rings` and `hyper_d<d>_D<D>` (`src/she_bench/synthetic.py`). These add ground-truth measures: latent recovery R², trustworthiness against the clean manifold, and geodesic correlation.
- **Rescaled:** `<dataset>@x<c>` or `<dataset>@aniso<seed>`, with `standardize: false`, for the scale-invariance experiment.

| Config | Purpose | Jobs |
|---|---|---|
| `smoke` | pipeline check | 44 |
| `pilot_controls` | SHE vs untrained encoder, random projection, PCA, P-MDS (3 datasets); training budget and LR schedule | 4,312 |
| `revision` | main benchmark: 10 datasets, all methods, tuning grids, nested selection | 62,007 scheduled, 61,934 collected |
| `synthetic` | 9 synthetic manifolds, ground-truth geometry | 6,135 |
| `scale_invariance` | global and per-feature input rescaling without standardization | 2,450 scheduled, 2,420 collected |
| `capacity` | encoder width and depth; training budget | 1,860 |
| `timing` | runtimes: warm-up, median of 3, one node type | 428 scheduled, 422 collected |
| `timing_matched` | runtimes at matched training budgets | 308 |
| `revision_classes`, `synthetic_classes` | one heuristic per class, paired with `revision` and `synthetic` | |
| `ablation_sampling` | SHE with uniform vs local (kNN walk / tree) sets | 5,115 |
| `local_smoke` | local SHE vs uniform SHE vs controls (one GPU) | 390 |

**Clusters:** jobs are independent, so any scheduler can run them: `she-bench run <config> --chunk-file <file> --task <i>` runs one line of a chunk file (for example one SLURM array task), and `she-bench collect` gathers the JSON files into one CSV.

**Paper tables and numbers:** `python scripts/make_paper_assets.py --results <results root> --out <folder>` regenerates the benchmark tables, figures and macro values using the collected results and original data. Include capacity_selected (480 fits) and timing_selected (66 fits) for the selected setting. The archived main run lacks 73 Isomap fits. The raw-feature reference is outside the embedding ranks.

**Diagnostics:** Run python scripts/b2_diagnostic.py for the gradient comparison at B = 2, 4 and 16 with N = 3. It checks the correlation identity on every batch. The separate scripts/n2_diagnostic.py experiment studies two-point coherence at B = 16. Neither diagnostic changes the benchmark grid.

## Repository

| Path | Contents |
|---|---|
| `src/she/` | the SHE library |
| `src/she_bench/` | benchmark: data, methods, evaluation, selection, job runner, CLI |
| `configs/` | experiments (above) |
| `scripts/` | paper tables, figures and numbers from collected results |
| `tests/` | `pytest` |

## License

MIT (see `LICENSE`). The vendored TopoAE code in `src/she_bench/_vendor/topoae` keeps its own license.
