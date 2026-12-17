
## rank documents with sparse TF-IDF cosine search

Weights are (1 + ln count) times (1 + ln((N + 1)/(document frequency + 1))). Unit normalization turns cosine into a dot product over matching postings. This lexical baseline cannot match synonyms without shared terms. The three-query demo averages reciprocal ranks, counting misses as zero.

Run with Python 3.10+ from the repository root.

~~~sh
python -c "from retrieval import demo; print(demo())"
python -m unittest
~~~
