# NumCompute-Stream

A streaming, decision-tree machine-learning framework built on top of the
NumCompute group package, using only **Python, NumPy and matplotlib**.

Data arrives in chunks. Every component — statistics, preprocessing, metrics,
pipeline and model — updates incrementally through `.partial_fit()` or
`.update()`. The model is a decision tree written from scratch that uses
**buffered retraining**: chunks are collected in a buffer, and once it holds
`buffer_size` samples the tree is retrained on them and the buffer is cleared.

> Assignment 2.2 (individual) — Shashank Rai. This branch extends the group's
> `numcompute/` package (unchanged, see the `main` branch) with a new
> `numcompute_stream/` package.

## Installation

```sh
git clone https://github.com/shashankRai-aiml/NumCompute-Stream.git
cd NumCompute-Stream
git checkout individual/shashank
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest tests/test_stream_*.py   # 88 streaming tests
```

## Quick start

```python
from numcompute_stream.io import iter_chunks, load_csv, read_header
from numcompute_stream.metrics import StreamingF1
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import SimpleImputer, StandardScaler
from numcompute_stream.stream import StreamTrainer
from numcompute_stream.tree import DecisionTreeClassifier

path = "data/adelaide_weather_stream.csv"
header = read_header(path)
cols = ["MinTemp", "MaxTemp", "Rainfall", "Humidity3pm", "Pressure3pm", "Temp3pm"]
X = load_csv(path, skip_header=1, usecols=[header.index(c) for c in cols])
y = (load_csv(path, skip_header=1, usecols=header.index("RainTomorrow"), dtype=str).ravel()
     == "Yes").astype(int)

pipe = Pipeline([
    ("impute", SimpleImputer()),
    ("scale", StandardScaler()),
    ("tree", DecisionTreeClassifier(max_depth=5, buffer_size=500)),
])
trainer = StreamTrainer(pipe, metrics={"f1": StreamingF1()})
trainer.run(iter_chunks(X, y, chunk_size=50))   # test-then-train on every chunk

print(trainer.log_[-1]["accuracy"])   # cumulative accuracy, about 0.82
```

The full walkthrough with plots is in `demo/stream_demo.ipynb`.

## Modules

| Module | Main API | Streaming method |
| --- | --- | --- |
| `io` | `load_csv`, `load_csv_chunks`, `read_header`, `iter_chunks(X, y, chunk_size)` | reads or slices data chunk by chunk |
| `stats` | `StreamingStats(window, bins, hist_range)`: `mean_`, `var_`, `min_`, `max_`, `quantile(q)`, `histogram(feature)` | `update_stats(X_chunk)` (parallel Welford merge) |
| `preprocessing` | `StandardScaler`, `MinMaxScaler`, `SimpleImputer`, `OneHotEncoder` | `partial_fit(X_chunk)` |
| `metrics` | `StreamingAccuracy`, `StreamingPrecision`, `StreamingRecall`, `StreamingF1`, `StreamingConfusionMatrix`, `StreamingAUC` (all accept `window=` for rolling metrics) | `update(y_true, y_pred)`, `result()`, `reset()` |
| `tree` | `DecisionTreeClassifier(max_depth, min_samples_split, max_features, criterion, buffer_size, splitter)`: `fit`, `predict`, `predict_proba`, `flush` | `partial_fit(X_chunk, y_chunk)` (buffered retraining) |
| `pipeline` | `Pipeline(steps)` | `partial_fit(X_chunk, y_chunk)` through every step |
| `stream` | `StreamTrainer(model, metrics)`: `run(stream)`, `fit_chunk`, `score_chunk`, `history(key)`, `log_` | test-then-train with per-chunk logs |
| `visualise` | `plot_metric_over_time`, `compare_models`, `plot_predictions_vs_ground_truth` (all accept `ax`, `save_path`, `show`) | — |

Each streaming class extends its NumCompute version, so `fit`, `transform`
and `predict` behave exactly as in the group package.

## Design notes

- **Buffered retraining.** `partial_fit` appends the chunk to a buffer; when the
  buffer holds at least `buffer_size` samples the tree is retrained on the
  buffer and the buffer is cleared. Until then `predict` uses the last tree, and
  before the first retrain it raises `NotFittedError`.
- **Vectorised split search.** All candidate features are sorted at once, class
  counts left of every cut come from one cumulative sum, and the Gini or entropy
  of every (cut, feature) pair is computed in one array operation. A pure-Python
  `splitter="loop"` gives the same tree and is used for benchmarking.
- **Ties and stability.** Cuts are only placed between different values, so
  tied values stay together; thresholds are midpoints computed without overflow;
  ties between equally good splits go to the lowest feature index.
- **Streaming statistics.** Means and variances are merged per chunk with the
  parallel form of Welford's algorithm, so they equal the full-data values
  without storing the data. Quantiles and windowed histograms use a sliding
  window of recent rows.
- **Missing values.** Statistics and scalers ignore NaNs; the imputer updates its
  fill values per chunk; the tree fills NaNs with the training column mean.
- **Rolling metrics.** Metrics are computed from a running confusion matrix;
  `window=k` keeps only the last k chunks.

## Tests

The 88 streaming tests live in `tests/` next to the group's tests, in files
named `test_stream_*.py` (the group's tests still pass):

| File | Tests | Focus |
| --- | --- | --- |
| `test_stream_stats.py` | 19 | chunked vs full-data mean/variance, NaN columns, zero variance, 1e9 offset, windows, histograms |
| `test_stream_preprocessing.py` | 19 | streamed vs batch scalers, NaN and constant chunks, imputer updates, new categories |
| `test_stream_metrics.py` | 14 | streamed vs batch metrics, new labels, rolling windows, AUC, zero division |
| `test_stream_tree.py` | 21 | loop = vectorised split, ties, constant features, depth limits, NaN, 1e308 values, buffering and retrain counts |
| `test_stream_trainer.py` | 8 | pipeline `partial_fit`, NaN chunks, StreamTrainer logs, CSV chunks |
| `test_stream_visualise.py` | 6 | plots, saving, labels, invalid inputs |
| `test_stream_package.py` | 1 | package import |

```sh
python -m pytest tests/test_stream_*.py                                      # streaming tests only
python -m pytest tests/test_stream_*.py --doctest-modules numcompute_stream  # plus docstring examples
python -m pytest                                                             # everything
```
```

## Benchmarks

```sh
python benchmark/run_stream_benchmarks.py
```

Writes `benchmark/stream_results.md` and `.csv`. Results on my machine:

## (a) Loop vs vectorised

| Operation | n | Loop (s) | Vectorised (s) | Speed-up | Same result |
| --- | --- | --- | --- | --- | --- |
| tree fit (best split) | 250 | 0.0348 | 0.0039 | 8.8x | True |
| tree fit (best split) | 500 | 0.0643 | 0.0081 | 7.9x | True |
| tree fit (best split) | 1,000 | 0.1036 | 0.0133 | 7.8x | True |
| running mean/variance | 10,000 | 0.0168 | 0.0022 | 7.5x | True |
| running mean/variance | 100,000 | 0.1791 | 0.0208 | 8.6x | True |

## (b) buffer_size on the Adelaide stream (3,090 days, chunks of 50, max_depth=5)

| buffer_size | Prequential accuracy | Retrains | Total retrain (s) | Mean retrain (s) | Peak memory (KiB) |
| --- | --- | --- | --- | --- | --- |
| 100 | 0.760 | 30 | 0.058 | 0.0019 | 9.4 |
| 250 | 0.815 | 12 | 0.048 | 0.0040 | 20.5 |
| 500 | 0.824 | 6 | 0.043 | 0.0071 | 44.2 |
| 1000 | 0.847 | 3 | 0.053 | 0.0177 | 91.6 |

## Data

`data/adelaide_weather_stream.csv`: 3,090 days of Adelaide weather
(July 2008 – June 2017) in date order, with missing cells and a yes/no target
(`RainTomorrow`). Rebuild it from the original file with:

```sh
python data/make_adelaide_stream.py path/to/weatherAUS.csv
```

**Source and credit.** Daily weather observations © Commonwealth of Australia,
Bureau of Meteorology (https://www.bom.gov.au/climate/data), taken from the
Kaggle "Rain in Australia" (`weatherAUS.csv`) dataset, originally from the R
`rattle` package. The Bureau allows use of this data provided it is
acknowledged as the source.

## Acknowledgements

Built on the NumCompute package by Shashank Rai, Rugved Wankhade and Rejith Jacob (Assignment 2.1).

AI Declaration: Claude was used to understand the concepts used in the Assignment and also to brainstorm and review parts of the code and documentation;