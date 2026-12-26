# Document similarity on Reuters

Python program that takes a text and finds the most similar articles in the Reuters corpus of NLTK. It compares TF-IDF vectors with the cosine similarity.

Natural Language Processing project, Master's in Artificial Intelligence, University of Verona, 2025-26.

## How it works

1. It loads the 10,788 articles of the corpus and turns them into TF-IDF vectors, over a vocabulary of 30,916 terms. Stop words are kept, as the assignment asked.
2. It reads a text, typed or from a file, and a percentile between 0 and 100.
3. It returns the articles whose similarity reaches that percentile, from the closest to the farthest.

The percentile sets how many articles come back:

| Percentile | Articles returned for `tests/test_sample.txt` |
|---|---|
| 0 | 10,788 |
| 70 | 3,237 |
| 90 | 1,079 |
| 100 | 1 |

The closest article is `training/144`, with a similarity of 0.3205. There is no measure of how relevant the results are: the corpus has no queries with known answers.

## Run

Tested with Python 3.12. The corpus is downloaded at the first run.

```bash
pip install -r requirements.txt
python src/main.py
```

## Tests

```bash
python -m unittest tests.test_document_matcher -v
python tests/test_integration.py
```

Three unit tests run on four short documents. The nine integration tests run on the whole corpus.

## Structure

| Path | Content |
|---|---|
| `src/corpus_loader.py` | Download and reading of the corpus |
| `src/document_matcher.py` | TF-IDF, cosine similarity, percentile |
| `src/main.py` | Command line program |
| `tests/` | Unit and integration tests |
| `docs/` | Explanation of the algorithm and test results |

## Licence

MIT, see [LICENSE](LICENSE). The Reuters corpus has its own terms and is not in this repository.

## Author

Jacopo Parretti
