# Hands-OnNLP
Natural language processing projects, from classical techniques to transformer models.

- `imdb-bert-ml.py` — IMDB sentiment with BERT features and a classical ML classifier
- `imdb-bert-dl.py` — IMDB sentiment with BERT and a deep learning head

## Libraries/
Library tutorials. Each notebook runs top to bottom, ends sections with asserts, and needs **no downloads** (spaCy uses a blank pipeline plus rules; NLTK sticks to features that ship with the package). Optional cells at the end use downloadable models and skip cleanly if absent.

- `01-spaCy-Fundamentals.ipynb`: tokens and sentences, token flags, `Matcher`, `entity_ruler`, custom pipeline components, `nlp.pipe`. `pip install spacy`
- `02-NLTK-Fundamentals.ipynb`: tokenizers, stemmers, `FreqDist` and n-grams, edit distance, Naive Bayes, a CFG chart parser (shows the PP-attachment ambiguity). `pip install nltk`
