# Word2Vec vs GloVe

Comparing a Word2Vec Skip-gram model trained from scratch on a small corpus with pretrained GloVe vectors: nearest neighbours, semantic similarity, PCA and t-SNE projections, and a downstream document-classification task. Course assignment (NLP).

## Results

Downstream classification - each document is the mean of its word vectors, classified with Logistic Regression on an 80/20 stratified split (`random_state=42`):

| Embedding | Test accuracy |
| --- | --- |
| Word2Vec Skip-gram (trained here) | 0.9685 |
| GloVe wiki-gigaword-100 (pretrained) | 0.9685 |

Both reach 96.85%, so on this task the small in-domain model matches the pretrained one.

Cosine similarity for word pairs - GloVe is consistently higher and closer to human judgement:

| Pair | Word2Vec | GloVe |
| --- | --- | --- |
| government / politics | 0.3721 | 0.5487 |
| football / sport | 0.4058 | 0.6096 |
| technology / computer | 0.3467 | 0.7642 |
| music / film | 0.1950 | 0.6436 |
| business / market | 0.4166 | 0.7482 |

Nearest neighbours show the same pattern. For "football", Word2Vec gives `league, ibrox, decides, punish, sega`, while GloVe gives `soccer, basketball, league, rugby`. The in-domain model learned the corpus's news vocabulary; the pretrained one learned broader semantics.

## Data

2,225 documents with a binary label, loaded from `df_file.csv` (not included in this repository - the notebook reads it from `Downloads/Compressed/df_file.csv`). The corpus vocabulary after preprocessing is 17,664 words for Word2Vec; GloVe covers 400,000.

## Steps

1. Load the documents and inspect the text/label columns.
2. Preprocess: lowercase, strip punctuation, numbers and special characters, remove stop words, lemmatise with WordNet; keep the cleaned text and word counts.
3. Train Word2Vec Skip-gram: `vector_size=100`, `window=5`, `min_count=2`, `sg=1`, `epochs=10`.
4. Load pretrained GloVe (`glove-wiki-gigaword-100` via gensim).
5. Inspect nearest neighbours for topic words (government, football, technology, music).
6. Compare both models side by side on the same words.
7. Project both embedding spaces to 2D with PCA and t-SNE.
8. Score semantic similarity on chosen word pairs with cosine similarity.
9. Downstream evaluation: average the word vectors per document, train Logistic Regression on both representations, compare accuracy.

## Run it

```
pip install -r requirements.txt
jupyter notebook word2vec_vs_glove.ipynb
```

The first run downloads the GloVe vectors (about 128 MB) through gensim.

## Files

- `word2vec_vs_glove.ipynb` - the whole comparison, from preprocessing to the classification result.
