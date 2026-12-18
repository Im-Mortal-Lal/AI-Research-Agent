# Retrieval-augmented generation in this project

The research agent answers some questions from a small local corpus instead of
the public web. Documents live under `data/docs/` and are split into overlapping
passages before they are indexed.

The sample corpus uses a default chunk size of 480 characters with 80 characters
of overlap. Each retrieved passage keeps its source filename so the final answer
can cite where a claim came from.

Retrieval is a tool, not a hidden preprocessor. The model decides when to call
`doc_search`. If the first query returns nothing useful, the reflect step can
ask the model to try a narrower query.
