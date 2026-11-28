# Anonymous personalized vector-search experiments

This branch contains the experiment implementation, selected numerical matrices, and recorded results. The code compares query-adjusted refinement, eigenvalue clipping, and spectral interval filtering.

## Repository layout

- [`implementation/code/shared/README.md`](implementation/code/shared/README.md) describes the matrix manifest, linked matrix records, cached query embeddings, and the location reserved for a local index.
- [`implementation/code/matrix_analysis/README.md`](implementation/code/matrix_analysis/README.md) describes preparation and auditing of the learned matrices.
- [`implementation/code/query_adjusted_top_k/README.md`](implementation/code/query_adjusted_top_k/README.md), [`eigenvalue_clipping/README.md`](implementation/code/eigenvalue_clipping/README.md), and [`spectral_interval_filtering/README.md`](implementation/code/spectral_interval_filtering/README.md) describe the experiment notebooks, analysis notebooks, and cluster runners for each method.
- [`implementation/code/paper_validation/README.md`](implementation/code/paper_validation/README.md) describes the calculations used to check reported paper results.
- [`results/readme.md`](results/readme.md) describes the result folders for these experiments. Each experiment has its own `Mock`, `HPC_*`, `analysis`, or `audit` folders where applicable. The `run_*` folders hold individual cluster outputs; their existing run notes were left as they were.

Start with the README in the relevant experiment folder for its inputs, outputs, and run instructions.

To request the Profimedia FAISS index and aligned image-ID file (`21000000_ids.npy`), email [xsikyna@fi.muni.cz](mailto:xsikyna@fi.muni.cz). These large inputs are not included in this repository.

Local paths and account names are represented by consistent placeholders: `/path/to/anonymous_vector_search` for the checkout, `/path/to/experiment_data` for source vectors and environments, `/path/to/laion_source` and `/path/to/laion_work` for LAION inputs and persistent artifacts, and `ANON_USER@LOGIN_HOST` for cluster access. Set the corresponding environment variables for your installation before running the cluster scripts.

For the cluster runners, set `ANON_CONDA_ENV` to the experiment environment and, if needed, `ANON_SHELL_INIT` to the shell initialization file. Set `ANON_CLIP_SOURCE` to a checkout of the published CLIP service when generating query embeddings. The example paths in the scripts are placeholders.

The raw session identifiers and timestamps in feedback records were replaced consistently while preserving event order. Saved notebook outputs and generated figures were omitted; run the notebooks to regenerate them. Theoretical resources, manuscript drafts, copied prior-paper sources, and scheduler logs were omitted.

For public release, transfer only this branch to a neutral repository. Do not distribute the local `.git` metadata or publish through the original repository's remote.
