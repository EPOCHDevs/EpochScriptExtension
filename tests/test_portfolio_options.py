"""Lists and portfolio objects, as the engine sends them."""

import math

import pytest

from epochscript_extension.errors import BadRequest, OptionsRefused
from epochscript_extension.options import normalise
from epochscript_extension.portfolio_options import Bound, Exposure, PortfolioMandate, PortfolioRiskParameters


def read(kind, value, **option):
    metadata = {"id": "model", "options": [{"id": "it", "type": kind} | option]}
    return normalise(metadata, {"it": value})["it"]


def test_what_is_left_out_or_null_keeps_its_default():
    assert read("PortfolioMandate", {"exposures": None}) == PortfolioMandate()
    assert PortfolioMandate().default_bounds == Bound(0, 1)
    assert read("PortfolioRiskParameters", {"alpha": 0.1, "a_sim": 50.0}) == PortfolioRiskParameters(0.1, a_sim=50)


def test_a_side_that_is_left_out_is_open():
    sent = {
        "_type": "PortfolioMandate",
        "asset_bounds": {"A": {"upper": 0.2}},
        "exposures": [{"coefficients": {"A": 1, "B": -1}, "lower": 0, "name": "pair", "_kind": "x"}],
    }
    mandate = read("PortfolioMandate", sent)
    assert mandate.asset_bounds == {"A": Bound(-math.inf, 0.2)}
    assert mandate.exposures == (Exposure({"A": 1, "B": -1}, 0, math.inf, "pair"),)


def test_a_list_is_numbers_or_names():
    assert read("List", [1, 2.5], elementType="Numeric") == (1, 2.5)
    assert read("List", ["A", "B"], elementType="String") == ("A", "B")


@pytest.mark.parametrize(
    ("kind", "value", "message"),
    [
        ("PortfolioMandate", {"bounds": {}}, r"it has unknown fields: \['bounds'\]"),
        ("PortfolioMandate", {"exposures": [{"lower": "0"}]}, r"it.exposures\[0\].lower must be a number"),
        ("PortfolioMandate", {"asset_bounds": []}, "it.asset_bounds must be an object"),
        ("PortfolioMoments", {"covariance": {"A": {"B": None}}}, "it.covariance.A.B must be a number"),
        ("PortfolioMoments", {"covariance_assets": "AB"}, "it.covariance_assets must be a list"),
        ("List", [1.0, "2"], r"it\[1\] must be a number"),
    ],
)
def test_another_form_is_the_engines_mistake(kind, value, message):
    with pytest.raises(BadRequest, match=message):
        read(kind, value, elementType="Numeric")


@pytest.mark.parametrize(
    ("value", "message"), [({"p_em": 2.5}, "p_em must be a whole number"), ({"rf": math.inf}, "rf must be a finite")]
)
def test_a_number_the_model_cannot_use_is_refused(value, message):
    with pytest.raises(OptionsRefused, match=message):
        read("PortfolioRiskParameters", value)
