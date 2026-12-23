"""Options the author can get wrong are refused with a message that names the option."""

import numpy as np
import pytest
from client import ADF_DEFAULTS

from epochscript_extension.errors import BadRequest, OptionsRefused
from epochscript_extension.options import normalise
from epochscript_extension.registry import Registry


def check(**changes):
    entry = Registry().get("adf")
    entry.model.check(normalise(entry.metadata, ADF_DEFAULTS | changes))


def test_the_defaults_are_accepted():
    check()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"window": 10}, "window must be at least 20"),
        ({"window": 50.5}, "window must be a whole number"),
        ({"adf_lag": 21}, "adf_lag must be at most 20"),
        ({"significance": 0.025}, "significance must be 0.01, 0.05 or 0.10"),
        ({"min_periods": 30, "window_type": "Expanding"}, "only with window_type=Rolling"),
        ({"min_periods": 101}, "must not be larger than window"),
        ({"deterministic": "ctt"}, "deterministic must be one of"),
    ],
)
def test_unusable_options_are_refused(changes, message):
    with pytest.raises(OptionsRefused, match=message):
        check(**changes)


def test_a_whole_number_sent_as_a_decimal_is_a_whole_number():
    """The engine holds every number as a double."""
    metadata = Registry().get("adf").metadata
    window = normalise(metadata, ADF_DEFAULTS | {"window": 60.0})["window"]
    assert (window, type(window)) == (60, int)


@pytest.mark.parametrize("changes", [{"window": "60"}, {"window": True}, {"deterministic": 1}])
def test_a_wrong_type_is_the_engines_mistake(changes):
    with pytest.raises(BadRequest):
        check(**changes)


def every(value):
    metadata = {"id": "model", "options": [{"id": "refit_every", "type": "Duration"}]}
    return normalise(metadata, {"refit_every": value})["refit_every"]


def test_a_duration_is_a_number_of_rows_or_a_length_of_time():
    rows = every({"rows": 21.0})
    assert (rows, type(rows)) == (21, int)
    assert every({"nanoseconds": 604_800_000_000_000}) == np.timedelta64(7, "D")


@pytest.mark.parametrize("value", [{"rows": 0}, {"nanoseconds": -1}])
def test_a_duration_must_be_more_than_zero(value):
    with pytest.raises(OptionsRefused, match="refit_every must be more than zero"):
        every(value)


@pytest.mark.parametrize(
    "value", [21, "1W", {}, {"days": 1}, {"rows": 1.5}, {"rows": True}, {"rows": 1, "nanoseconds": 1}]
)
def test_a_duration_in_another_form_is_the_engines_mistake(value):
    with pytest.raises(BadRequest, match="refit_every"):
        every(value)
