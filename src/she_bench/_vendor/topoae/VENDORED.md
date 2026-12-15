# Vendored: Topological Autoencoders (Moor, Horn, Rieck & Borgwardt, ICML 2020)

- **Source:** https://github.com/BorgwardtLab/topological-autoencoders, commit in `UPSTREAM_COMMIT`. Downloaded on 2026-11-09.
- **License:** BSD 3-Clause (`LICENSE`).

## Files copied
- `src/topology.py` → `topology.py`
- `src/models/base.py` → `base.py`
- `src/models/approx_based.py` → `approx_based.py`

## Changes (each marked `VENDORED PATCH` in the code)
1. **Imports:** made relative. The import of `src.models.submodules` was removed; those are the image autoencoders, which we don't use.
2. **Autoencoder:** `TopologicallyRegularizedAutoencoder(autoencoder_model=...)` takes an autoencoder *instance* instead of the name of a class in `submodules`. Our instance is an MLP autoencoder with the same encoder as SHE (`she_bench.methods.topoae`). It implements upstream's `AutoencoderModel` interface: `encode`, `decode`, and `forward` returning `(reconstruction_loss, components)`.
3. **Output:** a print statement was silenced.

Nothing else was changed: the topological loss, the persistence pairing and the latent normalisation are upstream's code. Settings follow the authors' experiment configs: `toposig_kwargs={'match_edges': 'symmetric'}`, and `lam` tuned over a log-uniform range of [0.01, 3].
