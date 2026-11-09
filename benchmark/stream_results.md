# NumCompute-Stream benchmarks

Environment: Python 3.11.7, NumPy 2.4.6, Darwin 27.0.0, arm64, 8 CPUs. Seed 42; best of 3 runs.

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
