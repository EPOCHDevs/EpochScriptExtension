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
  "transforms": [{"id": "adf", "...": "the transform's metadata file, unchanged"}]
}
```

`versions` names every library that can change a result.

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
guess. Whole numbers may be sent as `100` or `100.0`.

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
  them. A slot that takes several values has several columns.
* Both paths are absolute and inside the exchange directory. The caller chooses them, creates the
  folder, and deletes both files afterwards.

```json
{"rows": "input", "num_rows": 1000, "model_seconds": 0.21}
```

`rows` says whose rows the output has:

| `rows` | Meaning | What the engine attaches |
|---|---|---|
| `input` | One output row for each input row, in the same order | The input's own index |
| `scalar` | Exactly one row with no position in time | A one-row range |

The server never returns an index and never invents one.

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

A transform whose metadata declares any other output type cannot be served by version 1.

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

* Saved models.
* Cross-sectional transforms. Their table layout is not decided yet.
* Progress messages during a long call.
