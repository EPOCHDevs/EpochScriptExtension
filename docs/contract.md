# The contract between the engine and the model server

Contract version **1**. The number is `CONTRACT_VERSION` in `src/epochscript_extension/_version.py`, and
`GET /v1/metadata` reports it. It is also in the path of every call, so an engine that speaks another
version gets `not_found`. Raise it for any change an existing engine would misread.

Whoever starts the server checks its version and transforms with `GET /v1/metadata`. The engine does
not contact the server until a study uses one of its transforms.

## Transport

HTTP/1.1 with JSON bodies, over a Unix domain socket on the same machine. The socket belongs to the
server's user and has mode 0600. Tables never travel over the socket: they are Arrow IPC files in
the **exchange directory**, a folder both sides can reach, and a request carries their paths.

One connection is one worker process. A caller may send many requests on a connection, one after
another. Calls that should run at the same time need a connection each.

## Calls

### `GET /v1/metadata`

```json
{
  "contract": 1,
  "versions": {"epochscript-extension": "0.1.0", "python": "3.11.15", "statsmodels": "0.15.0"},
  "transforms": [{"id": "adf", "...": "the transform's metadata file, unchanged"}],
  "skills": [{"package": "cointegration_tests", "id": "kpss_with_adf", "transforms": ["adf", "kpss"],
              "tags": ["KPSS", "trend stationarity"], "text": "<text>\nConfirm stationarity with KPSS and ADF together ..."}]
}
```

`versions` names every library that can change a result, and every other installed package that has models.

`skills` are texts that tell an agent when and how to use a transform. They come from the files
`skills/<package>/<id>.md`, and `package` is the name of the folder an engine keeps its own texts in.

A transform whose libraries are not installed is not in the list, and calling it is `unknown_transform`.

#### How an engine learns a new transform

The engine was built with its own copy of the metadata of the transforms it knew then. It can learn any
other transform when it starts, from this answer saved to a file:

* `EPOCH_MODEL_METADATA` is the path of the file, and `EPOCH_MODEL_METADATA_SHA256` the SHA-256 of its bytes.
  Set both or neither. An engine that finds another hash, or another contract version, does not start.
* For an id the engine was built with, it keeps its own copy and ignores the one in the file.
* An id that another engine transform already uses stops the start.
* The engine reads the rest with its own rules, and one transform it cannot read stops the start. `package`
  must be a package name the engine has, and `select` one of its option lists. The files in
  `src/epochscript_extension/metadata/` show names that work. A new package name or option list needs a
  change in the engine first.
* A transform with a `window_type` option of the list `WindowType` also says what `Full` gives, in
  `windowPresentation`: `FullScalar` (one value), `RowPreserving` (one value on every row) or
  `FullUnsupported` (the transform refuses it). The engine does not start without it.

* The engine adds each entry of `skills` to its own texts for that package. The package must be one it has
  texts for, the id must be new there, and each transform must be one it knows. Otherwise it does not write
  the reference files an agent reads.

`epochscript-extension metadata` prints the same answer without a server.

Save a new file after every change of this package or its libraries. The file names their versions, so its
hash changes with them.

### `POST /v1/check`

Asks whether a transform accepts these options. The compiler calls it, so an author sees the
refusal before anything runs. It reads no data.

```json
{"transform": "adf", "options": {"window": 100, "min_periods": 0, "adf_lag": 1,
 "significance": 0.05, "deterministic": "c", "window_type": "Rolling"}}
```

The answer is `{"accepted": true}`, or the error `options_refused`.

The caller sends **every** option the metadata declares, defaults included. A missing or an unknown
option is `bad_request`: it means the two sides hold different metadata, and the server does not
guess. Whole numbers may be sent as `100` or `100.0`. A `Duration` is `{"rows": 21}` or
`{"nanoseconds": 604800000000000}`. A `List` is a JSON array of numbers or of text, as its `elementType`
says.

`PortfolioMandate`, `PortfolioMoments` and `PortfolioRiskParameters` are JSON objects, with the fields that
`src/epochscript_extension/portfolio_options.py` lists. A field that is absent or null has its default.
An unknown field is `bad_request`, except `_type` and `_kind`, which are the engine's own.

### `POST /v1/execute`

```json
{
  "transform": "adf",
  "options": {"...": "as for check"},
  "inputs": {"SLOT": ["SLOT"]},
  "input_path": "/exchange/7f3a/input.arrow",
  "output_path": "/exchange/7f3a/output.arrow"
}
```

* `inputs` maps each input slot to its columns in the input file, in the order the author wrote
  them. A slot that takes several values has several columns, or one tuple column.
* `times` names the input column with the time of each row. The caller sends it when a `Duration`
  option is a length of time. The rows are in time order and no two have the same time.
* `assets` and `tuple_fields` come with a transform that gets [all assets at once](#all-assets-at-once).
* Both paths are absolute and inside the exchange directory. The caller chooses them, creates the
  folder, and deletes both files afterwards.

```json
{"rows": "input", "num_rows": 1000, "warnings": [], "model_seconds": 0.21}
```

`rows` says whose rows the output has:

| `rows` | Meaning | What the engine attaches |
|---|---|---|
| `input` | One output row for each input row, in the same order | The input's own index |
| `last` | The last `num_rows` input rows. A model that trains on the first rows has no output for them | The same rows of the input's own index |
| `scalar` | Exactly one row with no position in time | A one-row range |

The server never returns an index and never invents one.

`warnings` are sentences for the author. The study goes on.

## Exchange files

* Arrow IPC **file** format. The server memory-maps the input, so the caller must not change it
  during the call.
* The output has the metadata's outputs, by output id, in declared order. A missing value is null,
  never NaN.

| Metadata type | Arrow type |
|---|---|
| `Decimal`, `Number` | `float64` |
| `Integer` | `int64` |
| `Boolean` | `bool` |
| `String` | `utf8` |
| `Timestamp` | `timestamp[ns, UTC]` |
| `NumericTuple` | `struct` of `float64` fields. They are `$0`, `$1`, and so on, unless the metadata says how an option names them |

A transform whose metadata declares any other output type cannot be served by version 1.

### All assets at once

A transform whose metadata has `isCrossSectional` gets every asset in one call. Each input column is
then a `fixed_size_list` of `float64`: one list for each row, one place in it for each asset. An asset
without a value is a null inside the list. The list itself is never null. A slot that takes several
values, or a tuple, has one such column for each.

The request has two more fields:

```json
{"assets": ["AAPL", "MSFT"], "tuple_fields": {"covariance": ["AAPL", "MSFT"]}}
```

* `assets` names the assets, in the order they have in every column.
* `tuple_fields` names the places of each slot that gets a tuple, in the order of the slot's columns. It
  is left out when no slot does. Every asset's tuple has the same places.

An output with a value for each asset comes back the same way, in the same order. If it is a
`NumericTuple`, each place in the list is a struct. Any other output has one value for each row, as above.

## Saved models

A transform whose metadata has `modelArtifact.produces` fits a model and saves it. One with
`modelArtifact.consumes` uses a saved model, usually in a later study. Both use `execute`, with one
more path in the request.

| Metadata | The request also has | The server |
|---|---|---|
| `produces` | `model_output_path` | Writes the model file there. It writes no output table |
| `consumes` | `model_input_path`, `held_out` | Reads the model file, then answers like any other transform |

Sending either path to a transform that does not declare it is `bad_request`, and so is leaving it
out. The rules for `input_path` apply to both. `held_out` is `true` when every input row is after the
last row the model was fitted on.

A fit on a target, whose metadata has `supervisedTargetInput`, gets only rows where the target and
every predictor have a value. The engine picks them and keeps a record of them, so it does not send
the input that `supervisedCoordinateInput` names.

The answer to a fit has no `rows`:

```json
{
  "model": {
    "implementation_id": "statsmodels.arima",
    "implementation_schema": 1,
    "payload_format": "statsmodels.arima.json.v1",
    "method": "innovations maximum likelihood",
    "restarts": 0
  },
  "model_seconds": 0.21
}
```

The first three come from the transform's metadata. The engine refuses a fit whose three values
differ from the ones the study was compiled with. `method` and `restarts` are for the model's record.

* **The file** is JSON: its format, the version of every library that made it, and the fitted
  state. Reading one never runs code. Numbers keep every digit.
* **The engine** stores the file unread, with the facts of the study that made it: the options, the
  input columns, the training period and the owner. It gives a consumer the same bytes, after checking
  that they have not changed. The declared output of a fit, `fit_digest`, is the engine's hash of all
  that, so the server never returns it.
* **Compiler-owned inputs**, such as `__model_artifact`, are not sent. A transform with no other
  input gets an empty `inputs` and a file without columns.
* **Another format** is `model_refused`. A model saved by another implementation has to be fitted
  again.
* **Change `payloadFormat`** in the metadata whenever a new version of the package could misread an
  older file.

## Errors

```json
{"error": {"code": "options_refused", "message": "adf: window must be at least 20, got 10"}}
```

| Status | `code` | Meaning | Who sees it |
|---|---|---|---|
| 400 | `bad_request` | The request breaks this contract | A bug in the engine |
| 404 | `not_found` | No such call | A bug in the engine |
| 404 | `unknown_transform` | This server does not serve that transform | A deployment mistake |
| 422 | `options_refused` | The options cannot be used. The message is written for the author | The author |
| 422 | `model_refused` | The saved model was made by another implementation | The author |
| 500 | `execution_failed` | The model failed, or broke its declared outputs | The study fails with the message |

A connection that closes without an answer means the worker was killed, for example for using too
much memory. The caller reports the study as failed. It does not retry.

## Cancelling

The caller cancels by closing the connection. The server then kills the worker, even in the middle
of a calculation. The same happens when the caller dies for any reason, because the kernel closes
its socket. If the server dies, the kernel kills its workers.

The caller must not delete the exchange folder before it has closed the connection.

## Memory

Started with `--study-groups`, the server moves each worker into its caller's control group, so model
work counts against the study's own limit. When the group runs out of memory, the kernel ends a
process in it: the study, or its worker, which the caller sees as a connection closed without an
answer. A caller outside every study's group gets `execution_failed` from `execute`. The other two
calls answer it.

## Not covered by version 1

* Progress messages during a long call.
