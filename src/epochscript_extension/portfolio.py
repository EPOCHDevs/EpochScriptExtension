"""Decide a portfolio's weights again and again, each time from the returns before the decision."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
from riskfolio import ParamsEstimation

from .errors import ExecutionFailed, OptionsRefused
from .model import Inputs, Options, Outputs, Rows
from .portfolio_options import PortfolioMandate
from .windows import too_little_history

DENOISED = ("fixed", "spectral", "shrink")

# Option -> the value that changes nothing, and the estimators that use it.
COVARIANCE_OPTIONS = {
    "covariance_decay": (0.94, ("ewma1", "ewma2")),
    "covariance_shrinkage": (0.1, ("shrunk", "shrink")),
    "covariance_bandwidth": (0.01, DENOISED),
    "covariance_detone": (False, DENOISED),
    "covariance_market_components": (1, DENOISED),
    "covariance_gerber_threshold": (0.5, ("gerber1", "gerber2")),
}


@dataclasses.dataclass(frozen=True)
class Decision:
    row: int  # the input row it is made on. The returns it looks at are all before this row
    held: np.ndarray  # the input rows that have its weights
    assets: np.ndarray  # the places of the assets with a return on every row of the window
    returns: np.ndarray  # their returns over the window


def check_rebalancing(transform: str, options: Options) -> None:
    if options["window_type"] not in ("Rolling", "Expanding"):
        raise OptionsRefused(
            f"{transform}: window_type must be Rolling or Expanding, got '{options['window_type']}'"
        )


def observed(returns: np.ndarray) -> np.ndarray:
    """The rows on which any asset has a return. No window counts the others."""
    return np.flatnonzero(~np.isnan(returns).all(axis=1))


def decisions(returns: np.ndarray, options: Options) -> Iterator[Decision]:
    """Every `step_size` rows, once there are `lookback` rows to look at."""
    kept = observed(returns)
    rows, width = returns[kept], options["lookback"]
    before = np.vstack([np.zeros(rows.shape[1], int), np.cumsum(~np.isnan(rows), axis=0)])
    for start in range(width, len(rows), options["step_size"]):
        first = start - width if options["window_type"] == "Rolling" else 0
        assets = np.flatnonzero(before[start] - before[first] == start - first)
        if len(assets):
            held = kept[start : start + options["step_size"]]
            yield Decision(kept[start], held, assets, rows[first:start][:, assets])


Allocation = Mapping[str, np.ndarray]


def allocate(
    transform: str,
    returns: np.ndarray,
    options: Options,
    decide: Callable[[Decision], Allocation | None],
    outputs: Sequence[str] = ("weight",),
) -> Outputs:
    """Hold what `decide` returns until the next decision. None leaves these rows without a value.

    `decide` returns a value for each asset of the decision. Any other asset has a weight of zero, and
    no value in the other outputs.
    """
    if np.isinf(returns).any():
        raise ExecutionFailed(f"{transform}: a return is infinite")
    columns = {name: np.full(returns.shape, np.nan) for name in outputs}
    count = rough = 0
    for decision in decisions(returns, options):
        # One of the libraries prints remarks. They would fill the server's log on every rebalance.
        with warnings.catch_warnings(record=True) as raised, contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("always")
            allocation = decide(decision)
        count += 1
        rough += any("may be inaccurate" in str(each.message) for each in raised)
        if allocation is None:
            continue
        if not np.isfinite(allocation["weight"]).all():
            raise ExecutionFailed(f"{transform}: these returns do not determine the weights")
        columns["weight"][decision.held] = 0.0
        for name, values in allocation.items():
            columns[name][np.ix_(decision.held, decision.assets)] = values
    if returns.shape[1] == 1 and _anything_goes(options):
        columns["weight"][:] = 1.0  # a lone asset needs no estimate, so it has its weight from the start
    rows = len(observed(returns))
    notes = [] if rows > options["lookback"] else [too_little_history(rows, options["lookback"])]
    if rough:
        notes.append(f"on {rough} of {count} rebalances the solver stopped short of its usual accuracy")
    return Outputs(Rows.INPUT, columns, notes)


def check_moves(transform: str, variances: np.ndarray, decision: Decision, assets: Sequence[str]) -> None:
    """Refuse an asset without risk, for a method that shares out risk or compares assets by it."""
    still = np.flatnonzero(~(variances > 1e-16 * variances.max()))  # rounding leaves less than that
    if len(still):
        raise ExecutionFailed(
            f"{transform}: the return of '{assets[decision.assets[still[0]]]}' never changes over a window, so "
            "it has no risk to compare. Leave this asset out"
        )


def check_cap(transform: str, count: int, cap: float) -> None:
    if cap * count < 1:
        raise ExecutionFailed(f"{transform}: no portfolio of {count} assets meets max_weight={cap}")


def _anything_goes(options: Options) -> bool:
    return (
        options["max_weight"] == 1
        and options.get("mandate", PortfolioMandate()) == PortfolioMandate()
        and options.get("objective", "MinimumRisk") == "MinimumRisk"
    )


# What the weights may be


@dataclasses.dataclass(frozen=True)
class Limits:
    lower: np.ndarray  # for each asset
    upper: np.ndarray
    total: float
    loadings: np.ndarray  # a row for each exposure, a column for each asset
    least: np.ndarray  # for each exposure
    most: np.ndarray

    def fit(self, weights: np.ndarray) -> np.ndarray:
        """Without the last digits by which a solver may leave an asset's range."""
        return np.clip(weights, self.lower, self.upper)


def check_mandate(transform: str, options: Options) -> None:
    mandate = options["mandate"]
    if mandate != PortfolioMandate() and options["max_weight"] != 1:
        raise OptionsRefused(f"{transform}: use mandate or max_weight, not both")
    ranges = {"default_bounds": mandate.default_bounds}
    ranges |= {f"asset_bounds.{name}": bound for name, bound in mandate.asset_bounds.items()}
    ranges |= {f"exposures[{place}]": exposure for place, exposure in enumerate(mandate.exposures)}
    for name, limits in ranges.items():
        if limits.lower > limits.upper:
            raise OptionsRefused(f"{transform}: mandate.{name} has a lower side above its upper side")


def check_full_investment(transform: str, options: Options) -> None:
    if options["mandate"].net_investment != 1:
        raise OptionsRefused(f"{transform}: mandate.net_investment must be 1 for this method")


class Mandate:
    """The limits of the whole portfolio, by asset name, and those of the assets in one decision."""

    def __init__(self, transform: str, options: Options, assets: Sequence[str]) -> None:
        mandate = options.get("mandate", PortfolioMandate())
        named = {name for exposure in mandate.exposures for name in exposure.coefficients}
        _known(transform, "mandate", named | mandate.asset_bounds.keys(), assets)
        bounds = [mandate.asset_bounds.get(name, mandate.default_bounds) for name in assets]
        loadings = [[each.coefficients.get(name, 0.0) for name in assets] for each in mandate.exposures]
        self._transform, self._assets = transform, assets
        self._whole = Limits(
            lower=np.array([bound.lower for bound in bounds]),
            upper=np.minimum([bound.upper for bound in bounds], _cap(options)),
            total=mandate.net_investment,
            loadings=np.array(loadings).reshape(-1, len(assets)),
            least=np.array([each.lower for each in mandate.exposures]),
            most=np.array([each.upper for each in mandate.exposures]),
        )

    def of(self, decision: Decision) -> Limits:
        whole, there = self._whole, decision.assets
        required = (whole.lower > 0) | (whole.upper < 0)
        required[there] = False
        if required.any():
            raise ExecutionFailed(
                f"{self._transform}: '{self._assets[np.argmax(required)]}' lacks the history to be held, "
                "but its limits do not allow a weight of zero"
            )
        return dataclasses.replace(
            whole, lower=whole.lower[there], upper=whole.upper[there], loadings=whole.loadings[:, there]
        )


def _cap(options: Options) -> float:
    return options["max_weight"] if options["max_weight"] < 1 else np.inf


def _known(transform: str, option: str, names: Iterable[str], assets: Sequence[str]) -> None:
    unknown = sorted(set(names) - set(assets))
    if unknown:
        raise ExecutionFailed(f"{transform}: {option} names assets that are not in the portfolio: {unknown}")


# What the author expects of the assets


def check_moments(transform: str, options: Options, uses: Sequence[str], option: str = "moments") -> None:
    """`uses` says which estimates the method needs: the expected returns, the covariance, or both."""
    moments = options[option]
    for name in ("expected_returns", "covariance"):
        if getattr(moments, name) and name not in uses:
            raise OptionsRefused(f"{transform}: {option}.{name} has no effect on this method")
    assets = moments.covariance_assets
    if assets and "covariance" not in uses:
        raise OptionsRefused(f"{transform}: {option}.covariance_assets has no effect on this method")
    if len(set(assets)) < len(assets):
        raise OptionsRefused(f"{transform}: {option}.covariance_assets repeats a name")


def check_covariance(transform: str, options: Options) -> None:
    method = options["covariance_method"]
    for name, (neutral, methods) in COVARIANCE_OPTIONS.items():
        if options[name] != neutral and method not in methods:
            raise OptionsRefused(f"{transform}: {name} needs covariance_method to be one of {list(methods)}")
    if method != "hist" and options["moments"].covariance:
        raise OptionsRefused(f"{transform}: use moments.covariance or covariance_method, not both")
    for name in ("covariance_decay", "covariance_gerber_threshold"):
        if options[name] in (0, 1):
            raise OptionsRefused(f"{transform}: {name} must be between 0 and 1")
    if options["covariance_bandwidth"] == 0:
        raise OptionsRefused(f"{transform}: covariance_bandwidth must be more than 0")
    if options["covariance_market_components"] != 1 and not options["covariance_detone"]:
        raise OptionsRefused(f"{transform}: covariance_market_components needs covariance_detone")


class Estimates:
    """The expected returns and the covariance at each decision: the author's, or the window's own.

    The author's come from the `moments` option, or from the inputs, read on the row of the decision.
    """

    def __init__(self, transform: str, inputs: Inputs, options: Options) -> None:
        self._transform, self._inputs, self._options = transform, inputs, options
        moments = options["moments"]
        for name in ("expected_returns", "covariance"):
            if name in inputs.slots and getattr(moments, name):
                raise ExecutionFailed(f"{transform}: use moments.{name} or the input '{name}', not both")
        if moments.expected_returns:
            self._complete("moments.expected_returns", moments.expected_returns)
        self._covariance = SuppliedCovariance.of(transform, inputs, options)
        if self._covariance and options["covariance_method"] != "hist":
            raise ExecutionFailed(f"{transform}: use a supplied covariance or covariance_method, not both")

    def _complete(self, name: str, values: Mapping[str, object]) -> None:
        if values.keys() != set(self._inputs.assets):
            raise ExecutionFailed(
                f"{self._transform}: {name} must have every asset and no other. The assets are "
                f"{list(self._inputs.assets)}"
            )

    def expected_returns(self, decision: Decision) -> np.ndarray | None:
        """None when one of the author's is missing."""
        given = self._options["moments"].expected_returns
        if given:
            return np.array([given[self._inputs.assets[place]] for place in decision.assets])
        if "expected_returns" in self._inputs.slots:
            return given_values(self._transform, self._inputs, "expected_returns", decision)
        return decision.returns.mean(axis=0)

    def covariance(self, decision: Decision) -> np.ndarray | None:
        """None when a value of the author's is missing."""
        if self._covariance:
            return self._covariance.at(decision)
        settings, count = covariance_settings(self._options), len(decision.assets)
        if settings["method"] == "jlogo" and count < 4:
            raise ExecutionFailed(
                f"{self._transform}: covariance_method=jlogo needs at least 4 assets with the history, got {count}"
            )
        values = ParamsEstimation.covar_matrix(pd.DataFrame(decision.returns), **settings)
        source = f"the covariance by covariance_method={settings['method']}"
        return usable_covariance(self._transform, values.to_numpy(), source)


def covariance_settings(options: Options) -> dict[str, object]:
    """The options of the covariance estimate, under the library's names."""
    return {
        "method": options["covariance_method"],
        "d": options["covariance_decay"],
        "alpha": options["covariance_shrinkage"],
        "bWidth": options["covariance_bandwidth"],
        "detone": options["covariance_detone"],
        "mkt_comp": options["covariance_market_components"],
        "threshold": options["covariance_gerber_threshold"],
    }


def given_values(transform: str, inputs: Inputs, slot: str, decision: Decision) -> np.ndarray | None:
    """An input's value for each asset of the decision, on its row. None when one is missing."""
    values = inputs.at(slot, decision.row)[decision.assets]
    values = values[:, 0] if slot not in inputs.tuple_fields else values
    if np.isinf(values).any():
        raise ExecutionFailed(f"{transform}: a value of '{slot}' is infinite")
    return None if np.isnan(values).any() else values


class SuppliedCovariance:
    """The author's covariance: one for the whole study, or an input with a row of it for each asset."""

    def __init__(self, transform: str, inputs: Inputs, slot: str, fixed: np.ndarray | None, order: list[int]):
        self._transform, self._inputs, self._slot = transform, inputs, slot
        self._fixed, self._order = fixed, order

    @classmethod
    def of(
        cls, transform: str, inputs: Inputs, options: Options, slot: str = "covariance", option: str = "moments"
    ) -> SuppliedCovariance | None:
        moments, assets = options[option], list(inputs.assets)
        if moments.covariance:
            rows = moments.covariance
            if rows.keys() != set(assets) or any(row.keys() != set(assets) for row in rows.values()):
                raise ExecutionFailed(
                    f"{transform}: {option}.covariance must have every pair of assets and no other. The "
                    f"assets are {assets}"
                )
            fixed = np.array([[rows[one][other] for other in assets] for one in assets])
            return cls(transform, inputs, slot, fixed, list(range(len(assets))))
        if slot not in inputs.slots:
            if moments.covariance_assets:
                raise ExecutionFailed(f"{transform}: {option}.covariance_assets needs the input '{slot}'")
            return None
        names = list(inputs.tuple_fields.get(slot, ()))
        order = list(moments.covariance_assets) or names
        # A place may have a name of its own. It must not be the name of another place.
        clash = [name for place, name in enumerate(names) if name in order and order.index(name) != place]
        if len(order) != len(names) or clash or not set(assets) <= set(order):
            raise ExecutionFailed(
                f"{transform}: '{slot}' has the places {names}, which do not name the assets {assets}. "
                f"Say which asset each place is in {option}.covariance_assets"
            )
        return cls(transform, inputs, slot, None, [order.index(name) for name in assets])

    def at(self, decision: Decision) -> np.ndarray | None:
        there = decision.assets
        if self._fixed is not None:
            values = self._fixed[np.ix_(there, there)]
        else:
            places = [self._order[place] for place in there]
            values = self._inputs.at(self._slot, decision.row)[np.ix_(there, places)]
            if np.isnan(values).any():
                return None
        return usable_covariance(self._transform, values, f"'{self._slot}'")


def usable_covariance(transform: str, values: np.ndarray, name: str) -> np.ndarray:
    """The matrix, if any set of returns could have it."""
    size = np.abs(values).max()
    if not np.isfinite(size) or not np.allclose(values, values.T, rtol=0, atol=1e-10 * size):
        raise ExecutionFailed(f"{transform}: {name} must be finite and symmetric")
    if size and np.linalg.eigvalsh(values / size)[0] < -1e-10 * len(values):
        raise ExecutionFailed(f"{transform}: {name} gives some portfolio a negative variance")
    return values
