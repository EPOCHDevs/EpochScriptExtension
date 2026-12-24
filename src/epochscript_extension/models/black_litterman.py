"""Expected returns that combine a market's own with an author's views, by PyPortfolioOpt."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from pypfopt import BlackLittermanModel
from pypfopt.black_litterman import market_implied_prior_returns

from ..errors import ExecutionFailed, OptionsRefused
from ..model import Inputs, Model, Options, Outputs
from ..portfolio import (
    Decision,
    Estimates,
    Mandate,
    allocate,
    check_covariance,
    check_full_investment,
    check_mandate,
    check_moments,
    check_rebalancing,
    given_values,
    usable_covariance,
)
from .frontier import EARNS, best_weights, tangency, unit, variance

OUTPUTS = (
    "weight", "posterior_return", "equilibrium_return", "prior_weight", "posterior_weight",
    "normalized_posterior_weight",
)  # fmt: skip


@dataclasses.dataclass(frozen=True)
class Views:
    loadings: np.ndarray  # a row for each view, a column for each asset
    returns: np.ndarray  # for each view, in a year
    uncertainty: np.ndarray | None  # the covariance of the views
    confidences: np.ndarray | None  # for each view, in place of `uncertainty`

    @property
    def certain(self) -> np.ndarray:
        """Whether each view must hold exactly."""
        return self.confidences == 1 if self.uncertainty is None else np.diag(self.uncertainty) == 0


class BlackLitterman(Model):
    id = "black_litterman"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)
        check_mandate(self.id, options)
        if not options["maximize_quadratic_utility"]:
            check_full_investment(self.id, options)
        check_moments(self.id, options, ("expected_returns", "covariance"))
        check_covariance(self.id, options)
        for name in ("tau", "risk_aversion"):
            if options[name] == 0:
                raise OptionsRefused(f"{self.id}: {name} must be more than 0")
        for name in ("asset_order", "view_order", "posterior_covariance_assets"):
            if len(set(options[name])) < len(options[name]) or "" in options[name]:
                raise OptionsRefused(f"{self.id}: {name} must have a different name in each place")
        if any(not 0 <= confidence <= 1 for confidence in options["view_confidences"]):
            raise OptionsRefused(f"{self.id}: view_confidences must be between 0 and 1")
        if options["view_confidences"] and options["view_covariance"]:
            raise OptionsRefused(f"{self.id}: use view_confidences or view_covariance, not both")
        priors = {
            "prior_returns": options["prior_returns"],
            "moments.expected_returns": options["moments"].expected_returns,
            f"prior_mode={options['prior_mode']}": options["prior_mode"] != "market",
        }
        priors = [name for name, given in priors.items() if given]
        if len(priors) > 1:
            raise OptionsRefused(f"{self.id}: use only one of {' and '.join(priors)}")
        if options["prior_returns"] and len(options["prior_returns"]) != len(options["asset_order"]):
            raise OptionsRefused(f"{self.id}: prior_returns needs a value for each name in asset_order")
        if options["emit_posterior_covariance"] and not options["posterior_covariance_assets"]:
            raise OptionsRefused(f"{self.id}: emit_posterior_covariance needs posterior_covariance_assets")

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        mandate = Mandate(self.id, options, inputs.assets)
        estimates = Estimates(self.id, inputs, options)
        read_views = _ViewReader(self.id, inputs, options)
        year, tau, aversion = options["annualization"], options["tau"], options["risk_aversion"]
        fields = options["posterior_covariance_assets"] if options["emit_posterior_covariance"] else ()
        if fields and not set(inputs.assets) <= set(fields):
            raise ExecutionFailed(
                f"{self.id}: posterior_covariance_assets must have every asset: {list(inputs.assets)}"
            )
        supplied = "expected_returns" in inputs.slots or bool(options["moments"].expected_returns)
        if supplied and (options["prior_returns"] or options["prior_mode"] != "market"):
            raise ExecutionFailed(f"{self.id}: use only one source of prior returns")
        returns = inputs.numbers("returns")
        posterior_covariance = np.full((*returns.shape, len(fields)), np.nan)

        def decide(decision: Decision) -> dict[str, np.ndarray] | None:
            limits = mandate.of(decision)
            covariance, expected = estimates.covariance(decision), estimates.expected_returns(decision)
            market, views = _market(self.id, inputs, decision), read_views(decision)
            if covariance is None or expected is None or market is None or views is None:
                return None
            covariance = covariance * year
            table = pd.DataFrame(covariance)
            implied = market_implied_prior_returns(
                pd.Series(market), aversion, table, options["risk_free_rate"]
            ).to_numpy()
            prior = {"market": implied, "equal": np.full(len(market), 1 / len(market)), "zero": 0 * implied}[
                options["prior_mode"]
            ]
            if supplied:
                prior = expected * year
            elif options["prior_returns"]:
                prior = np.array(options["prior_returns"])[read_views.places(decision)]
            model = BlackLittermanModel(
                table,
                pi=prior,
                Q=views.returns,
                P=views.loadings,
                omega="idzorek" if views.uncertainty is None else views.uncertainty,
                view_confidences=views.confidences,
                tau=tau,
                risk_aversion=aversion,
            )
            posterior, after = model.bl_returns().to_numpy(), model.bl_cov().to_numpy()
            if not np.allclose((views.loadings @ posterior)[views.certain], views.returns[views.certain]):
                raise ExecutionFailed(f"{self.id}: views without any uncertainty contradict each other")
            if options["historical_prior_blend"] and not len(views.returns):
                posterior = (prior + tau * decision.returns.mean(axis=0) * year) / (1 + tau)
            after = usable_covariance(self.id, (after + after.T) / 2, "the posterior covariance")
            used = after if options["use_posterior_covariance"] else covariance
            if options["maximize_quadratic_utility"]:
                scale = unit(np.diag(used))
                goal = {"objective": "QuadraticUtility", "risk_aversion": aversion / scale}
                weights = best_weights(self.id, variance(used * scale**2), posterior * scale, limits, goal)
            else:
                excess = posterior - options["risk_free_rate"]
                weights = tangency(self.id, excess, used, limits, EARNS)
            # What the posterior returns alone would imply, without any limit.
            implied_weights = np.linalg.lstsq(aversion * covariance, posterior, rcond=None)[0]
            total = implied_weights.sum()
            clear = abs(total) > 1e-12 * np.abs(implied_weights).sum()
            if fields:
                places = [fields.index(inputs.assets[place]) for place in decision.assets]
                posterior_covariance[np.ix_(decision.held, decision.assets, places)] = after / year
            answers = (weights, posterior, implied, market, implied_weights)
            normalized = implied_weights / total if clear else np.full(len(weights), np.nan)
            return dict(zip(OUTPUTS, (*answers, normalized)))

        outputs = allocate(self.id, returns, options, decide, OUTPUTS)
        columns = outputs.columns | {"posterior_covariance": posterior_covariance}
        return dataclasses.replace(outputs, columns=columns, tuple_fields={"posterior_covariance": fields})


def _market(transform: str, inputs: Inputs, decision: Decision) -> np.ndarray | None:
    """The market's weights. Without sizes to compare, every asset counts the same."""
    sizes = np.ones(len(decision.assets))
    if "market_weights" in inputs.slots:
        sizes = given_values(transform, inputs, "market_weights", decision)
        if sizes is None:
            return None
        sizes = np.maximum(sizes, 0)
        if not sizes.any():
            sizes = np.ones(len(sizes))
    return sizes / sizes.sum()


class _ViewReader:
    """The views at each decision: a single one that moves, or several, each part fixed or moving."""

    def __init__(self, transform: str, inputs: Inputs, options: Options) -> None:
        self._transform, self._inputs, self._options = transform, inputs, options
        parts = ("view_loadings", "view_returns", "view_confidences", "view_covariance")
        both = [name for name in parts if name in inputs.slots and options[name]]
        if both:
            self._fail(f"{both} are given both as an option and as an input")
        given = {name for name in parts if name in inputs.slots or options[name]}
        if {"view_confidences", "view_covariance"} <= given:
            self._fail("use view confidences or a view covariance, not both")
        self._several = bool(given or options["view_order"])
        if self._several and "view" in inputs.slots:
            self._fail("use the input 'view' or the views in view_order, not both")
        if any(name in inputs.slots for name in parts) and not options["view_order"]:
            self._fail("views that come from an input need view_order")
        self._count = len(options["view_order"] or options["view_returns"])
        unknown = sorted(set(options["asset_order"]) - set(inputs.assets))
        if unknown:
            self._fail(f"asset_order names assets that are not in the portfolio: {unknown}")
        if options["prior_returns"] and set(options["asset_order"]) != set(inputs.assets):
            self._fail("prior_returns needs asset_order to have every asset")
        sizes = {
            "view_loadings": self._count * len(options["asset_order"]),
            "view_returns": self._count,
            "view_confidences": self._count,
            "view_covariance": self._count**2,
        }
        for name in given:
            held = len(options[name]) or len(inputs.tuple_fields.get(name, ()))
            expected = self._count if name in inputs.slots and name == "view_loadings" else sizes[name]
            if held != expected or not expected:
                self._fail(f"{name} has {held} values where these views need {expected}")
        if self._several and not {"view_loadings", "view_returns"} <= given:
            self._fail("views need both view_loadings and view_returns")
        for name in given & inputs.tuple_fields.keys() - {"view_covariance"}:
            fields, order = inputs.tuple_fields[name], options["view_order"]
            if any(field in order and order.index(field) != place for place, field in enumerate(fields)):
                self._fail(f"the places of '{name}' are not in the order of view_order")

    def _fail(self, message: str) -> None:
        raise ExecutionFailed(f"{self._transform}: {message}")

    def places(self, decision: Decision) -> list[int]:
        """Where asset_order has each asset of the decision."""
        return [self._options["asset_order"].index(self._inputs.assets[place]) for place in decision.assets]

    def __call__(self, decision: Decision) -> Views | None:
        """None when a value is missing."""
        if not self._several:
            return self._single(decision)
        loadings = self._loadings(decision)
        returns, confidences, uncertainty = (
            self._shared(name, decision) for name in ("view_returns", "view_confidences", "view_covariance")
        )
        parts = (loadings[:, decision.assets], returns, confidences, uncertainty)
        if any(part is not None and np.isnan(part).any() for part in parts):
            return None
        if uncertainty is not None:
            matrix = usable_covariance(self._transform, uncertainty.reshape(self._count, self._count), "view_covariance")
            return Views(loadings[:, decision.assets], returns, matrix, None)
        confidences = np.full(self._count, 0.5) if confidences is None else confidences
        return self._believed(loadings[:, decision.assets], returns, confidences)

    def _single(self, decision: Decision) -> Views | None:
        options, count = self._options, len(self._inputs.assets)
        if "view" not in self._inputs.slots:
            return self._believed(np.zeros((0, len(decision.assets))), np.zeros(0), np.zeros(0))
        loadings = self._inputs.at("view", decision.row)[:, 0]
        if np.isnan(loadings[decision.assets]).any():
            return None
        loadings = np.nan_to_num(loadings).reshape(1, count)
        if not loadings.any():
            return self._believed(np.zeros((0, len(decision.assets))), np.zeros(0), np.zeros(0))
        self._all_there(loadings, decision)
        returns, confidences = np.array([options["view_return"]]), np.array([options["view_confidence"]])
        return self._believed(loadings[:, decision.assets], returns, confidences)

    def _loadings(self, decision: Decision) -> np.ndarray:
        """A row for each view, a column for every asset of the portfolio."""
        options, inputs = self._options, self._inputs
        if "view_loadings" in inputs.slots:
            loadings = inputs.at("view_loadings", decision.row).T
        else:
            loadings = np.zeros((self._count, len(inputs.assets)))
            order = [inputs.assets.index(name) for name in options["asset_order"]]
            loadings[:, order] = np.reshape(options["view_loadings"], (self._count, -1))
        self._all_there(loadings, decision)
        return loadings

    def _all_there(self, loadings: np.ndarray, decision: Decision) -> None:
        away = np.delete(loadings, decision.assets, axis=1)
        if np.nan_to_num(away).any():
            self._fail("a view is about an asset that lacks the history to be held")

    def _shared(self, name: str, decision: Decision) -> np.ndarray | None:
        """A list with the same values for every asset."""
        if name not in self._inputs.slots:
            return np.array(self._options[name]) if self._options[name] else None
        values = self._inputs.at(name, decision.row)[decision.assets]
        if not np.array_equal(values, np.broadcast_to(values[0], values.shape), equal_nan=True):
            self._fail(f"'{name}' must have the same values for every asset")
        return values[0]

    def _believed(self, loadings: np.ndarray, returns: np.ndarray, confidences: np.ndarray) -> Views:
        """Without the views in which the author has no confidence."""
        if ((confidences < 0) | (confidences > 1)).any():
            self._fail("a view's confidence must be between 0 and 1")
        kept = confidences > 0
        return Views(loadings[kept], returns[kept], None, confidences[kept])
