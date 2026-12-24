"""How tuple columns, columns of all assets and the time of each row travel in the exchange files."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from client import execute_request, read_table, write_table

from epochscript_extension.errors import BadRequest
from epochscript_extension.registry import Registry
from epochscript_extension.service import Service

WINDOW = 20
ROWS = 32
OPTIONS = {
    "window_size": WINDOW, "refit_every": {"rows": 5}, "window_type": "Rolling",
    "min_training_samples": 20, "predict_step": {"rows": 1}, "num_clusters": 2, "max_iterations": 50,
}  # fmt: skip
NUMBERS = np.random.default_rng(3).standard_normal((2, ROWS))
DAYS = pa.array(
    np.datetime64("2024-01-01", "ns") + np.arange(ROWS) * np.timedelta64(1, "D"),
    pa.timestamp("ns", tz="UTC"),
)


def kmeans(folder, columns, slots, **changes):
    write_table(folder / "input.arrow", columns)
    options = OPTIONS | changes.pop("options", {})
    request = execute_request("kmeans", folder, options) | {"inputs": {"SLOT": slots}} | changes
    reply = Service(Registry(), folder).execute(request)
    return reply, read_table(folder / "output.arrow")


def two_columns(second=NUMBERS[1]):
    return {"SLOT_0": pa.array(NUMBERS[0]), "SLOT_1": pa.array(second)}


def test_a_tuple_output_is_one_column_of_places(tmp_path):
    second = NUMBERS[1].copy()
    second[WINDOW + 3] = np.nan
    reply, table = kmeans(tmp_path, two_columns(second), ["SLOT_0", "SLOT_1"])
    assert (reply["rows"], table.num_rows) == ("last", ROWS - WINDOW)
    distances = table.column("cluster_dists")
    assert distances.type == pa.struct([("$0", pa.float64()), ("$1", pa.float64())])
    assert table.column("cluster_label").type == pa.int64()

    # The row without a usable input is missing as a whole, in both columns.
    for name in table.column_names:
        missing = table.column(name).is_null().to_pylist()
        assert missing == [row == 3 for row in range(ROWS - WINDOW)]
    for label, places in zip(table.column("cluster_label").to_pylist(), distances.to_pylist()):
        assert label is None or places[f"${label}"] == min(places.values())


def test_a_tuple_input_is_the_same_as_its_columns(tmp_path):
    pair = pa.StructArray.from_arrays([pa.array(row) for row in NUMBERS], ["$0", "$1"])
    _, from_tuple = kmeans(tmp_path, {"SLOT": pair}, ["SLOT"])
    _, from_columns = kmeans(tmp_path, two_columns(), ["SLOT_0", "SLOT_1"])
    assert from_tuple.equals(from_columns)


def test_a_length_of_time_reads_the_named_column(tmp_path):
    week = {"predict_step": {"nanoseconds": 7 * 86_400 * 10**9}}
    columns = two_columns() | {"when": DAYS}
    _, table = kmeans(tmp_path, columns, ["SLOT_0", "SLOT_1"], times="when", options=week)
    shown = table.column("cluster_label").is_valid().to_pylist()
    assert shown == [row % 7 == 0 for row in range(ROWS - WINDOW)]


@pytest.mark.parametrize("times", ["absent", "SLOT_0", 5])
def test_times_must_name_a_column_of_timestamps(tmp_path, times):
    with pytest.raises(BadRequest, match="'times' must name a column of timestamps"):
        kmeans(tmp_path, two_columns(), ["SLOT_0", "SLOT_1"], times=times)


def residuals(folder, y, assets=("A", "B", "C", "D")):
    x = pa.FixedSizeListArray.from_arrays(NUMBERS[0], 4)
    write_table(folder / "input.arrow", {"x": x, "y": y})
    request = execute_request("cs_linear_fit", folder, {"min_obs": 3}) | {"inputs": {"x": ["x"], "y": ["y"]}}
    request["assets"] = list(assets)
    reply = Service(Registry(), folder).execute(request)
    return reply, read_table(folder / "output.arrow")


def test_all_assets_are_one_list_in_each_row(tmp_path):
    y = pa.FixedSizeListArray.from_arrays(pa.array([None, *NUMBERS[1][1:]], pa.float64()), 4)
    reply, table = residuals(tmp_path, y)
    assert (reply["rows"], table.num_rows) == ("input", ROWS // 4)
    assert table.column("slope").type == pa.float64()
    assert table.column("residual").type == pa.list_(pa.float64(), 4)
    # Only the asset without a value has no residual, and the row's other assets keep their places.
    missing = [value is None for row in table.column("residual").to_pylist() for value in row]
    assert missing == [True] + [False] * (ROWS - 1)
    slope, intercept = (np.array(table.column(name))[:, None] for name in ("slope", "intercept"))
    expected = np.array(y.to_pylist(), float) - intercept - slope * NUMBERS[0].reshape(-1, 4)
    np.testing.assert_allclose(np.array(table.column("residual").to_pylist(), float), expected)


def test_a_row_without_a_list_is_refused(tmp_path):
    lists = pa.array([None] + [[1.0, 2.0, 3.0, 4.0]] * (ROWS // 4 - 1), pa.list_(pa.float64(), 4))
    with pytest.raises(BadRequest, match="must have a list in every row"):
        residuals(tmp_path, lists)


def test_every_asset_has_a_name(tmp_path):
    y = pa.FixedSizeListArray.from_arrays(NUMBERS[1], 4)
    with pytest.raises(BadRequest, match="names 3 assets, but the file has"):
        residuals(tmp_path, y, assets=("A", "B", "C"))


def posterior_covariance(folder, **options):
    entry = Registry().get("black_litterman")
    returns = pa.FixedSizeListArray.from_arrays(NUMBERS.reshape(-1) / 100, 2)
    write_table(folder / "input.arrow", {"returns": returns})
    defaults = {o["id"]: o.get("default", {}) for o in entry.metadata["options"]}
    request = execute_request("black_litterman", folder, defaults | {"lookback": 20} | options)
    request |= {"inputs": {"returns": ["returns"]}, "assets": ["A", "B"]}
    Service(Registry(), folder).execute(request)
    return read_table(folder / "output.arrow").column("posterior_covariance")


def test_a_tuple_for_each_asset_has_the_names_the_model_gives_it(tmp_path):
    column = posterior_covariance(
        tmp_path, emit_posterior_covariance=True, posterior_covariance_assets=["B", "A", "later"]
    )
    places = pa.struct([(name, pa.float64()) for name in ("B", "A", "later")])
    assert column.type == pa.list_(places, 2)
    assert column[19].as_py() == [None, None]
    first, second = column[20].as_py()
    assert first["B"] == pytest.approx(second["A"])  # a covariance is the same both ways
    assert first["later"] is None


def test_a_tuple_without_places_is_an_empty_tuple(tmp_path):
    column = posterior_covariance(tmp_path)
    assert (column.type, len(column)) == (pa.list_(pa.struct([]), 2), ROWS)
