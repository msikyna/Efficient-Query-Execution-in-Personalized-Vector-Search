# Shared experiment inputs

- [`matrices/`](matrices/README.md) holds the learned matrix collection and the selected query–C catalog.
- [`query_embeddings/`](query_embeddings/README.md) holds the cached CLIP text embeddings used by the experiments.
- [`index/`](index/README.md) is the local destination for the Profimedia FAISS index and aligned ID mapping. The large index files are not included in Git.

Experiment-specific code and instructions are in the sibling folders under [`code/`](../README.md).
