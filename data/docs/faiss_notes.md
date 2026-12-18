# FAISS indexing notes

This project indexes documents with FAISS IndexFlatIP over L2-normalized
vectors, which is equivalent to cosine similarity. The index is exact: every
query vector is compared with every stored chunk. That is acceptable because
the bundled corpus is small.

The default embedding path does not call a paid API. Chunks are vectorized with
TF-IDF, then reduced with TruncatedSVD. Vectors are L2-normalized before they
are added to the FAISS index.

If `sentence-transformers` is installed and `DOC_EMBEDDINGS=sentence-transformers`,
the same FAISS index can be rebuilt with MiniLM-style dense vectors. Tests and
the default Docker image stay on the TF-IDF path so they run offline.
