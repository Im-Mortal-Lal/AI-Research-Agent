# Local embeddings

Offline retrieval defaults to TF-IDF vectors reduced with TruncatedSVD using
random_state=0. The same corpus and the same query always produce the same
ranking, which keeps unit tests stable.

The vector width after SVD is 64 when the corpus is large enough. Very small
corpora fall back to the raw TF-IDF width. All vectors are L2-normalized
before FAISS indexing.

Paid embedding APIs are not required. The retriever can be rebuilt at process
start from the markdown files in `data/docs/`.
