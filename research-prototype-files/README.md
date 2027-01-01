Dev note: This README is AI-generated and unreviewed

# R record linkage prototype

[checkAlgoMult.r](checkAlgoMult.r) links establishments using institution names,
total employment and employment across 50 states. The names come from
[Gov Orgs ONS.csv](Gov%20Orgs%20ONS.csv). The scripts simulate employment,
reporting errors and links. The [data test](../tests/unit/test_company_data.py)
checks that the [examples copy](../examples/Gov%20Orgs%20ONS.csv) matches this CSV byte for byte.

## Compare Python with the saved R runs

Each run has 200 known links and 40 hidden links. Both runs use the same
sampler. They differ in how the simulation introduces errors into names.

| Saved run | Simulation | Hidden links recovered by R |
| --- | --- | ---: |
| [010](checkAlgoMult_runs/run_010/summary.txt) | [Corrected generator](checkAlgoMult.r). Two true partners ranked outside the top five by name. | 39/40 |
| [011](checkAlgoMult_runs/run_011/summary.txt) | [Original generator](checkAlgoMult_origdata.r). All true partners ranked first by name. | 39/40 |

The [reference tests](../tests/README.md#r-reference-comparisons) read the
observations from `raw.rds` and compare Python's predictions with the true
partners and R results in `per_row.csv`. Run the tests from the repository
root with bblink installed and base R's `Rscript` on your path.

```sh
.venv/bin/python -m unittest tests.reference.test_check_algo_mult -v
```

## Profile the sampler

The [profiling adapter](../profiling/check_algo_mult.R) reads sections of
`checkAlgoMult.r` by matching specific lines. It runs them on the
[prepared ONS example](../examples/data/gov_orgs_ons.csv), skipping simulation
and plotting. Run this from the repository root with `rstanarm` and `jsonlite` installed.

```sh
.venv/bin/python -m profiling.benchmark r --profile
```

If you edit the sampler, check the adapter and the
[profiling instructions](../profiling/README.md#measure-checkalgomultr).

## Run a new simulation

The standalone scripts use `stringdist`, `levitate`, `stringr`, `rstanarm` and
`betareg`. Start in the repository root and switch to this folder so R can
find the CSV.

```sh
cd research-prototype-files
Rscript --vanilla checkAlgoMult.r
```

Both multi-signal scripts create a new numbered folder under
`checkAlgoMult_runs/`. [checkAlgo.r](checkAlgo.r) is the earlier baseline
with one employment count per record. It writes to `checkAlgo_runs/`.
Git ignores new runs, logs and standalone plots. Keep runs 010 and 011
intact so the tests always compare against the same data.

The [original snapshot](https://github.com/Fariznt/bblink/tree/cbb29955fe66788011263ddedc9c959c435136e8/research-prototype-files)
includes earlier experiments, logs, plots and the ONS workbook.
