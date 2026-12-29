# Sampler performance

AMD Ryzen 9 8945HS · Python 3.14.10 · NumPy 2.5.5 · Numba 0.68.1 · R 4.6.2 · rstanarm 2.32.2

## Warm benchmarks · median ms per sweep · 5 runs · no swaps

| Workload | [Python](results/python/20261228T180546.463546Z/) | [Numba](results/numba/20261228T175759.269765Z/) | Numba speedup over Python | [C](results/C/20261229T045200.927450Z/) | C vs Numba | C vs Python | [R](results/r/20261228T175703.597404Z/) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ONS default | 7,132.66 | 163.37 | 43.7× | 94.68 | 1.73× | 75.3× | — |
| ONS batch scoring | 6,652.10 | 118.43 | 56.2× | 79.66 | 1.49× | 83.5× | — |
| ONS custom updates | 3,013.46 | 72.34 | 41.7× | 40.44 | 1.79× | 74.5× | — |
| ONS batch scoring + custom updates | 2,497.52 | 28.07 | 89.0× | 26.61 | 1.05× | 93.8× | 752.80 |
| Synthetic | 0.348 | 0.252 | 1.38× | 0.00457 | 55.10× | 76.1× | — |

Stage 6 measures the C sampler (`6e15129`) with the same Numba callbacks as Stage 4. Speedups use unrounded medians. All five workloads matched the Stage 4 Numba inputs, seeds and recovery metrics.

The small synthetic workload showed the largest reduction in sampler overhead. With both ONS callbacks enabled, link sampling still took 95% of the C profile, and its time barely changed from Stage 4.

## ONS profiles · seconds per call · 1 chain × 10 sweeps

| Workload | Profile | Total | Initialization | Links | Parameters | Name fit within parameters | Other |
|---|---|---:|---:|---:|---:|---:|---:|
| ONS default | [Python](results/python/20261228T175858.244123Z/profile-ons-default.json) | 71.1561 | 0.0005 | 28.6946 | 42.4609 | 1.0201 | 0.0002 |
| ONS default | [Numba](results/numba/20261228T175836.339978Z/profile-ons-default.json) | 1.6613 | 0.0005 | 0.7128 | 0.9478 | 0.0228 | 0.0002 |
| ONS default | [C](results/C/20261229T045233.762958Z/profile-ons-default.json) | 0.9161 | 0.0006 | 0.3851 | 0.5303 | 0.0129 | 0.0001 |
| ONS batch scoring | [Python](results/python/20261228T175858.244123Z/profile-ons-batch-scoring.json) | 66.5197 | 0.0005 | 23.9840 | 42.5351 | 1.0179 | 0.0002 |
| ONS batch scoring | [Numba](results/numba/20261228T175836.339978Z/profile-ons-batch-scoring.json) | 1.1854 | 0.0004 | 0.2543 | 0.9306 | 0.0229 | 0.0001 |
| ONS batch scoring | [C](results/C/20261229T045233.762958Z/profile-ons-batch-scoring.json) | 0.7892 | 0.0006 | 0.2510 | 0.5375 | 0.0131 | 0.0001 |
| ONS custom updates | [Python](results/python/20261228T175858.244123Z/profile-ons-custom-updates.json) | 29.7582 | 0.0005 | 28.8219 | 0.9357 | 0.8719 | 0.0001 |
| ONS custom updates | [Numba](results/numba/20261228T175836.339978Z/profile-ons-custom-updates.json) | 0.7313 | 0.0005 | 0.7082 | 0.0225 | 0.0207 | 0.0002 |
| ONS custom updates | [C](results/C/20261229T045233.762958Z/profile-ons-custom-updates.json) | 0.4102 | 0.0006 | 0.3973 | 0.0121 | 0.0117 | 0.0001 |
| ONS batch scoring + custom updates | [Python](results/python/20261228T175858.244123Z/profile-ons-batch-scoring-custom-updates.json) | 25.0436 | 0.0005 | 24.0994 | 0.9436 | 0.8795 | 0.0001 |
| ONS batch scoring + custom updates | [Numba](results/numba/20261228T175836.339978Z/profile-ons-batch-scoring-custom-updates.json) | 0.2788 | 0.0004 | 0.2579 | 0.0204 | 0.0197 | 0.0001 |
| ONS batch scoring + custom updates | [C](results/C/20261229T045233.762958Z/profile-ons-batch-scoring-custom-updates.json) | 0.2667 | 0.0006 | 0.2542 | 0.0117 | 0.0115 | 0.0001 |
| ONS batch scoring + custom updates | [R](results/r/20261228T175646.398989Z/profile-ons-batch-scoring-custom-updates.json) | 7.619 | 0.000 | 2.318 | 5.301 | 4.902 | 0.000 |

## Synthetic profiles · seconds per call · 2 chains × 500 sweeps

| Profile | Total | Initialization | Links | Parameters | Other |
|---|---:|---:|---:|---:|---:|
| [Python](results/python/20261228T175858.244123Z/profile-synthetic.json) | 0.3503 | 0.0002 | 0.2810 | 0.0677 | 0.0014 |
| [Numba](results/numba/20261228T175836.339978Z/profile-synthetic.json) | 0.2546 | 0.0003 | 0.2116 | 0.0413 | 0.0013 |
| [C](results/C/20261229T045233.762958Z/profile-synthetic.json) | 0.0048 | 0.0003 | 0.0039 | 0.0005 | 0.0001 |
