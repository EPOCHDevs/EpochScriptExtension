# EpochScriptExtension

The statistical models behind EpochScript transforms, computed by established Python libraries.

Epoch's engine knows nothing about the models. It reads their metadata, asks whether options are
acceptable, and asks for a result. [docs/contract.md](docs/contract.md) describes those three calls.

| Transform | Library |
|---|---|
| `adf` | statsmodels `adfuller` |
| `kpss` | statsmodels `kpss` |
| `engle_granger` | statsmodels `coint` |
| `johansen` | statsmodels `coint_johansen` |
| `linear_fit`, `multi_linear_fit`, `beta` | statsmodels `OLS` on each window |
| `linreg`, `linregslope`, `linregintercept`, `tsf` | statsmodels `MultivariateLS`, many windows at once |
| `cs_linear_fit`, `cs_multi_linear_fit`, `cs_beta` | statsmodels `OLS` across the assets at each time |
| `ols_fit`, `ols_infer` | statsmodels `OLS`, and its saved line |
| `cs_factor_analysis` | SciPy `pearsonr`, `spearmanr`, `kendalltau` |
| `garch_fit`, `rolling_garch` | arch `GARCH` |
| `rolling_gjr_garch`, `rolling_egarch` | arch `GARCH` with asymmetry, and `EGARCH` |
| `garch_infer`, `garch_forecast`, `garch_forecast_from_fit` | A saved `garch_fit`, continued with SciPy `lfilter` |
| `arima_fit`, `rolling_arima` | statsmodels `SARIMAX` |
| `arima_infer`, `arima_forecast`, `arima_forecast_from_fit` | A saved `arima_fit`, continued with statsmodels' own Kalman filter |
| `rolling_var` | statsmodels `VAR` |
| `kalman_filter` | statsmodels `UnobservedComponents` |
| `kmeans`, `kmeans_full_sample` | scikit-learn `KMeans` |
| `hmm`, `hmm_smooth`, `hmm_full_sample`, `hmm_fit`, `hmm_infer`, `hmm_forecast`, `hmm_predictive_score` | hmmlearn `GaussianHMM` |
| `dbscan`, `dbscan_full_sample` | scikit-learn `DBSCAN` |
| `pca`, `pca_full_sample` | scikit-learn `PCA` |
| `min_variance`, `min_semivariance`, `min_cvar`, `max_sharpe`, `max_diversification` | cvxpy, solved by Clarabel |
| `risk_parity`, `risk_budgeting`, `hrp`, `herc`, `max_growth` | Riskfolio-Lib |
| `black_litterman` | PyPortfolioOpt `BlackLittermanModel`, then cvxpy |
| `ml_zscore`, `ml_zscore_full_sample` | scikit-learn `StandardScaler` |
| `ml_minmax`, `ml_minmax_full_sample` | scikit-learn `MinMaxScaler` |
| `ml_robust`, `ml_robust_full_sample` | scikit-learn `RobustScaler` |

## Install and run

Linux only, with Python 3.11 or later.

```bash
python -m pip install .
```

The portfolio allocators need more libraries. They are an optional extra, and a server without them serves
every other transform:

```bash
uv pip install --override portfolio-overrides.txt '.[portfolio]'
```

The override leaves out one package that Riskfolio-Lib lists but never uses, because of that package's
licence. [`portfolio-overrides.txt`](portfolio-overrides.txt) says more. pip has no such option, so this
step needs [uv](https://docs.astral.sh/uv/).

```bash
mkdir -p /var/tmp/epochscript-extension
epochscript-extension serve --socket /tmp/models.sock --exchange-dir /var/tmp/epochscript-extension
```

Tables pass through files in the exchange directory, so it belongs on local scratch disk.

* `--threads` sets the compute threads for each worker (default 1).
* `--study-groups DIR` counts each worker's memory and processor time against the study that called
  it. `DIR` holds one control group for each study. A worker joins its caller's group before it
  computes, and a caller outside every group cannot execute.

One process loads the libraries once, then forks a worker for each connection. A worker ends when
its caller closes the connection or dies, and when the server dies.

## Add a model

1. Put the transform's metadata file under `src/epochscript_extension/metadata/`. For a transform that
   moves from the engine, copy the engine's file unchanged.
2. Add a module under `src/epochscript_extension/models/` with one `Model` subclass whose `id` is the
   transform's id. `execute` calls the library and returns the declared outputs. `check` refuses
   options the metadata's own types and limits cannot rule out.
3. A transform that saves a model returns a `Fit`, whose `state` is plain JSON values. One that uses a
   saved model finds that state in `inputs.saved`. `modelArtifact` in the metadata says which it is, and
   its `implementationId` and `payloadFormat` must name this package's implementation, not the engine's.

4. For a transform the engine was not built with, write a text that says when and how to use it, as
   `src/epochscript_extension/skills/<package>/<section>.md`. An agent that writes studies reads it. The
   files that are there show the format: what it is for and how to use it go between `<text>` and `</text>`,
   each tag on its own line, and the example comes after. The example must be a complete script. An agent
   reads the tagged part and the metadata's descriptions, so leave out what those already say. The tagged
   part opens with its goal on one line of at most 90 characters, then a blank line: the agent's list of
   texts shows that line beside the text's name, and its `Tags`, each at most 40 characters.

Nothing needs registering. The server refuses to start when a model has no metadata or the reverse.
An engine that was not built with the transform learns it when it starts:
[How an engine learns a new transform](docs/contract.md#how-an-engine-learns-a-new-transform) says how, and
which `package` and `select` names it accepts.

[CONTRIBUTING.md](CONTRIBUTING.md) says what a pull request needs.

## Serve your own models

A company can keep its models in a package of its own, without changing this repository. The package has the
same folders, `metadata/`, `models/` and, if you want, `skills/`. Its `__init__.py` has two settings:

```python
PREFIX = "acme_"  # every transform id starts with it
VERSION = "1.0.0"  # reported next to the versions of the libraries
```

Its `pyproject.toml` names it as a package with models, and includes the files that are not Python:

```toml
[project.entry-points."epochscript_extension.models"]
acme = "acme_models"

[tool.setuptools.package-data]
acme_models = ["metadata/**/*.json", "skills/**/*.md"]
```

Install it in the same environment. Every server started from there then serves its models next to the built-in
ones, and `epochscript-extension metadata` lists them. The server refuses to start when an id lacks the prefix,
or when any other package has an id with that prefix.

## Tests

```bash
uv pip install --override portfolio-overrides.txt --editable '.[test,portfolio]'
python -m pytest
```

The control group tests need systemd, and are skipped when pytest runs outside a user session.
`systemd-run --user --scope python -m pytest` starts it inside one.

The tests cover this package's own code: options, windows, missing rows, output names and types, and
how workers end. They do not recheck a library's numbers. That is the library maintainers' job.

## Licence

[Apache License 2.0](LICENSE)
