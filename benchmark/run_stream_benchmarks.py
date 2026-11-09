"""Streaming benchmarks for NumCompute-Stream.

(a) Loop vs vectorised implementations:
    - best-split search inside DecisionTreeClassifier.fit (splitter="loop" vs "vectorised")
    - running mean/variance: per-row Python Welford vs chunk-wise vectorised merge
(b) buffer_size: prequential (test-then-train) accuracy, number of retrains and
    retraining time on the Adelaide weather stream.

Run from the repository root:
    python benchmark/run_stream_benchmarks.py
Writes benchmark/stream_results.csv and benchmark/stream_results.md.
"""

import csv
import time
from pathlib import Path

import numpy as np

from numcompute.benchmarking import environment_info
from numcompute_stream.io import iter_chunks, load_csv, read_header
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import SimpleImputer
from numcompute_stream.stats import StreamingStats
from numcompute_stream.stream import StreamTrainer
from numcompute_stream.tree import DecisionTreeClassifier

SEED = 42
REPEATS = 3
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "adelaide_weather_stream.csv"
NUM_COLS = ["MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "Humidity9am", "Humidity3pm",
            "Pressure9am", "Pressure3pm", "Temp9am", "Temp3pm"]


def load_stream():
    header = read_header(DATA)
    X = load_csv(DATA, skip_header=1, usecols=[header.index(c) for c in NUM_COLS])
    rain_today = load_csv(DATA, skip_header=1, usecols=header.index("RainToday"), dtype=str)
    X = np.column_stack([X, np.where(rain_today.ravel() == "Yes", 1.0,
                                     np.where(rain_today.ravel() == "No", 0.0, np.nan))])
    y = (load_csv(DATA, skip_header=1, usecols=header.index("RainTomorrow"),
                  dtype=str).ravel() == "Yes").astype(int)
    return X, y


def best_time(fn):
    """Best wall-clock time of REPEATS runs (least affected by other processes)."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def welford_loop(X):
    """Per-row Welford update in plain Python (the loop baseline)."""
    n, d = X.shape
    count, mean, m2 = [0] * d, [0.0] * d, [0.0] * d
    for row in X.tolist():
        for j, v in enumerate(row):
            count[j] += 1
            delta = v - mean[j]
            mean[j] += delta / count[j]
            m2[j] += delta * (v - mean[j])
    return [m / c for m, c in zip(m2, count)]


def welford_vectorised(X, chunk=1000):
    s = StreamingStats(window=1)
    for c in iter_chunks(X, chunk_size=chunk):
        s.update_stats(c)
    return s.var_


def loop_vs_vectorised(X, y):
    rows = []
    X_filled = SimpleImputer().fit_transform(X)
    for n in (250, 500, 1000):
        Xs, ys = X_filled[:n], y[:n]
        fast = best_time(lambda: DecisionTreeClassifier(max_depth=5).fit(Xs, ys))
        slow = best_time(lambda: DecisionTreeClassifier(max_depth=5, splitter="loop").fit(Xs, ys))
        same = np.array_equal(DecisionTreeClassifier(max_depth=5).fit(Xs, ys).feature_,
                              DecisionTreeClassifier(max_depth=5, splitter="loop")
                              .fit(Xs, ys).feature_)
        rows.append(("tree fit (best split)", n, slow, fast, same))
    rng = np.random.default_rng(SEED)
    for n in (10_000, 100_000):
        Z = rng.normal(size=(n, 5))
        slow = best_time(lambda: welford_loop(Z))
        fast = best_time(lambda: welford_vectorised(Z))
        same = np.allclose(welford_loop(Z), welford_vectorised(Z))
        rows.append(("running mean/variance", n, slow, fast, same))
    return rows


def buffer_sizes(X, y, sizes=(100, 250, 500, 1000), chunk_size=50):
    rows = []
    for size in sizes:
        model = Pipeline([("impute", SimpleImputer()),
                          ("tree", DecisionTreeClassifier(max_depth=5, buffer_size=size))])
        trainer = StreamTrainer(model).run(iter_chunks(X, y, chunk_size))
        retrain = trainer.history("retrain_seconds")
        n_retrains = int(sum(r["retrained"] for r in trainer.log_))
        rows.append((size, trainer.log_[-1]["accuracy"], n_retrains, retrain.sum(),
                     retrain.sum() / max(n_retrains, 1),
                     int(trainer.history("memory_bytes").max())))
    return rows


def main():
    X, y = load_stream()
    env = environment_info()
    speed = loop_vs_vectorised(X, y)
    buffers = buffer_sizes(X, y)

    with open(ROOT / "benchmark" / "stream_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "name", "n_or_buffer", "loop_s", "vectorised_s", "speedup",
                    "same_result", "accuracy", "retrains", "retrain_total_s",
                    "retrain_mean_s", "peak_memory_bytes"])
        for name, n, slow, fast, same in speed:
            w.writerow(["a", name, n, f"{slow:.6f}", f"{fast:.6f}", f"{slow / fast:.1f}",
                        same, "", "", "", "", ""])
        for size, acc, k, total, mean, mem in buffers:
            w.writerow(["b", "buffer_size", size, "", "", "", "", f"{acc:.4f}", k,
                        f"{total:.4f}", f"{mean:.4f}", mem])

    lines = ["# NumCompute-Stream benchmarks", "",
             f"Environment: Python {env['python']}, NumPy {env['numpy']}, {env['os']}, "
             f"{env['machine']}, {env['cpu_count']} CPUs. Seed {SEED}; best of {REPEATS} runs.",
             "", "## (a) Loop vs vectorised", "",
             "| Operation | n | Loop (s) | Vectorised (s) | Speed-up | Same result |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {name} | {n:,} | {slow:.4f} | {fast:.4f} | {slow / fast:.1f}x | {same} |"
              for name, n, slow, fast, same in speed]
    lines += ["", "## (b) buffer_size on the Adelaide stream "
              f"({len(y):,} days, chunks of 50, max_depth=5)", "",
              "| buffer_size | Prequential accuracy | Retrains | Total retrain (s) "
              "| Mean retrain (s) | Peak memory (KiB) |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {size} | {acc:.3f} | {k} | {total:.3f} | {mean:.4f} | {mem / 1024:.1f} |"
              for size, acc, k, total, mean, mem in buffers]
    text = "\n".join(lines) + "\n"
    (ROOT / "benchmark" / "stream_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()