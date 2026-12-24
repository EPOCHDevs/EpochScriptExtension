"""Portfolios with the least risk or the most return, by cvxpy.

Each problem is stated with cvxpy's own risk functions and solved by Clarabel. PyPortfolioOpt states the
same problems, but only for weights that sum to one or to zero, and without open ranges.
"""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Callable, Mapping

import cvxpy as cp
import numpy as np

from ..errors import ExecutionFailed, OptionsRefused
from ..model import Inputs, Model, Options, Outputs
from ..portfolio import (
    Decision,
    Estimates,
    Limits,
    Mandate,
    allocate,
    check_covariance,
    check_full_investment,
    check_mandate,
    check_moments,
    check_moves,
    check_rebalancing,
)

Measure = Callable[[cp.Variable], cp.Expression]

EARNS = "is expected to earn more than the risk-free rate"


def unit(variances: np.ndarray) -> float:
    """What to multiply returns by so that a typical one has size 1.

    A solver stops at an absolute error. Daily returns are so small that it would stop too early.
    """
    typical = np.mean(variances)
    return 1 / np.sqrt(typical) if typical > 0 else 1.0


@dataclasses.dataclass(frozen=True)
class Risk:
    least: Measure  # what to have the least of, such as a variance
    size: Measure  # the same in the units of a return, such as a volatility, to hold against a target


def variance(covariance: np.ndarray) -> Risk:
    values, vectors = np.linalg.eigh(covariance)
    # Directions that differ from zero only by rounding cannot be moves of the portfolio.
    values = np.where(values > 1e-12 * values.max(), values, 0)
    moves = (vectors * np.sqrt(values)).T
    return Risk(
        least=lambda weights: cp.quad_form(weights, covariance, assume_PSD=True),
        size=lambda weights: cp.norm(moves @ weights),
    )


def best_weights(
    transform: str, risk: Risk, expected: np.ndarray, limits: Limits, options: Mapping[str, object]
) -> np.ndarray:
    """The weights that reach `objective`. The targets are in the units of `expected` and `risk`."""
    weights = cp.Variable(len(expected), bounds=[limits.lower, limits.upper])
    earned = expected @ weights
    rules = [cp.sum(weights) == limits.total, *_exposures(weights, limits, 1)]
    match options["objective"]:
        case "MinimumRisk":
            goal = cp.Minimize(risk.least(weights))
        case "EfficientReturn":
            goal = cp.Minimize(risk.least(weights))
            rules.append(earned >= options["target_return"])
        case "EfficientRisk":
            goal = cp.Maximize(earned)
            rules.append(risk.size(weights) <= options["target_risk"])
        case "QuadraticUtility":
            goal = cp.Maximize(earned - options["risk_aversion"] / 2 * risk.least(weights))
    _solve(transform, cp.Problem(goal, rules), "no portfolio meets every limit and target")
    return limits.fit(weights.value)


def tangency(
    transform: str, excess: np.ndarray, covariance: np.ndarray, limits: Limits, earns: str
) -> np.ndarray:
    """The weights with the most excess return for their volatility. They sum to one.

    `earns` says in words what a portfolio with a positive excess return does.
    """
    if len(excess) == 1 and limits.lower[0] <= 1 <= limits.upper[0] and not len(limits.loadings):
        return np.ones(1)
    # The ratio is the same for any multiple of the weights. Fixing the return leaves a least risk.
    scale = unit(np.diag(covariance))
    multiple, total = cp.Variable(len(excess)), cp.Variable(nonneg=True)
    below, above = np.isfinite(limits.lower), np.isfinite(limits.upper)
    rules = [
        scale * excess @ multiple == 1,
        cp.sum(multiple) == total,
        multiple[below] >= limits.lower[below] * total,
        multiple[above] <= limits.upper[above] * total,
        *_exposures(multiple, limits, total),
    ]
    none = f"no portfolio within the limits {earns}"
    _solve(transform, cp.Problem(cp.Minimize(variance(covariance * scale**2).least(multiple)), rules), none)
    if total.value <= 1e-6 * np.abs(multiple.value).sum():  # zero, to the solver's accuracy
        raise ExecutionFailed(f"{transform}: the best weights sum to zero or less, so they cannot sum to 1")
    return limits.fit(multiple.value / total.value)


def _exposures(weights: cp.Variable, limits: Limits, total: cp.Variable | int) -> list[cp.Constraint]:
    below, above = np.isfinite(limits.least), np.isfinite(limits.most)
    return [
        limits.loadings[below] @ weights >= limits.least[below] * total,
        limits.loadings[above] @ weights <= limits.most[above] * total,
    ]


def _solve(transform: str, problem: cp.Problem, none: str) -> None:
    """`none` says what it means that the problem has no solution."""
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError as error:
        raise ExecutionFailed(f"{transform}: the solver found no answer: {error}") from error
    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        raise ExecutionFailed(f"{transform}: {none}")
    if problem.status in (cp.UNBOUNDED, cp.UNBOUNDED_INACCURATE):
        raise ExecutionFailed(f"{transform}: the limits allow a portfolio of any size")
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):  # `allocate` reports the second
        raise ExecutionFailed(f"{transform}: the solver found no answer ({problem.status})")


class _Frontier(Model):
    """A portfolio on the efficient frontier of one measure of risk."""

    uses: tuple[str, ...] = ("expected_returns",)

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)
        check_mandate(self.id, options)
        check_moments(self.id, options, self.uses)
        if options["objective"] == "QuadraticUtility" and options["risk_aversion"] == 0:
            raise OptionsRefused(f"{self.id}: risk_aversion must be more than 0")

    @abc.abstractmethod
    def risk(self, decision: Decision, estimates: Estimates, options: Options) -> tuple[float, Risk] | None:
        """What to multiply returns by, and the risk of returns in that unit."""

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        mandate = Mandate(self.id, options, inputs.assets)
        estimates = Estimates(self.id, inputs, options)

        def decide(decision: Decision) -> dict[str, np.ndarray] | None:
            limits = mandate.of(decision)
            expected = estimates.expected_returns(decision)
            risk = self.risk(decision, estimates, options)
            if expected is None or risk is None:
                return None
            scale, measured = risk
            targets = {
                "objective": options["objective"],
                "target_return": options["target_return"] * scale,
                "target_risk": options["target_risk"] * scale,
                "risk_aversion": options.get("risk_aversion", 1.0) / scale,
            }
            return {"weight": best_weights(self.id, measured, expected * scale, limits, targets)}

        return allocate(self.id, inputs.numbers("SLOT"), options, decide)


class MinVariance(_Frontier):
    id = "min_variance"
    uses = ("expected_returns", "covariance")

    def check(self, options: Options) -> None:
        super().check(options)
        check_covariance(self.id, options)
        _check_deviation(self.id, options)

    def risk(self, decision, estimates, options):
        covariance = estimates.covariance(decision)
        if covariance is None:
            return None
        scale = unit(np.diag(covariance))
        return scale, variance(covariance * scale**2)


class MinSemivariance(_Frontier):
    id = "min_semivariance"

    def check(self, options: Options) -> None:
        super().check(options)
        _check_deviation(self.id, options)
        if not options["portfolio_downside"] and options["objective"] != "MinimumRisk":
            raise OptionsRefused(f"{self.id}: portfolio_downside=False supports only objective=MinimumRisk")

    def risk(self, decision, estimates, options):
        scale = unit(decision.returns.var(axis=0))
        above = (decision.returns - options["benchmark"]) * scale
        if options["portfolio_downside"]:
            # `above @ weights` is the portfolio's return less the benchmark times the weights' sum.
            return scale, Risk(
                least=lambda weights: cp.sum_squares(cp.neg(above @ weights)) / len(above),
                size=lambda weights: cp.norm(cp.neg(above @ weights)) / np.sqrt(len(above)),
            )
        below = np.minimum(above, 0)
        return scale, variance(below.T @ below / len(below))


class MinCvar(_Frontier):
    id = "min_cvar"

    def check(self, options: Options) -> None:
        super().check(options)
        if options["alpha"] == 0:
            raise OptionsRefused(f"{self.id}: alpha must be more than 0")

    def risk(self, decision, estimates, options):
        scale = unit(decision.returns.var(axis=0))
        losses = -decision.returns * scale

        def tail(weights: cp.Variable) -> cp.Expression:
            return cp.cvar(losses @ weights, 1 - options["alpha"])

        return scale, Risk(least=tail, size=tail)


def _check_deviation(transform: str, options: Options) -> None:
    if options["objective"] == "EfficientRisk" and options["target_risk"] < 0:
        raise OptionsRefused(f"{transform}: target_risk must be at least 0")


class MaxSharpe(Model):
    id = "max_sharpe"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)
        check_mandate(self.id, options)
        check_full_investment(self.id, options)
        check_moments(self.id, options, ("expected_returns", "covariance"))
        check_covariance(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        mandate = Mandate(self.id, options, inputs.assets)
        estimates = Estimates(self.id, inputs, options)
        free, year = options["risk_free_rate"], options["annualization"]

        def decide(decision: Decision) -> dict[str, np.ndarray | float] | None:
            limits = mandate.of(decision)
            expected, covariance = estimates.expected_returns(decision), estimates.covariance(decision)
            if expected is None or covariance is None:
                return None
            expected, covariance = expected * year, covariance * year
            weights = tangency(self.id, expected - free, covariance, limits, EARNS)
            earned, volatility = expected @ weights, np.sqrt(weights @ covariance @ weights)
            return {
                "weight": weights,
                "sharpe_ratio": (earned - free) / volatility if volatility > 0 else np.nan,
                "expected_return": earned,
                "volatility": volatility,
            }

        outputs = ("weight", "sharpe_ratio", "expected_return", "volatility")
        return allocate(self.id, inputs.numbers("SLOT"), options, decide, outputs)


class MaxDiversification(Model):
    """The highest ratio of the assets' own volatility to the portfolio's. That is a tangency portfolio
    in which every asset is expected to return its volatility.
    """

    id = "max_diversification"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)
        check_mandate(self.id, options)
        check_full_investment(self.id, options)
        check_moments(self.id, options, ("covariance",))
        check_covariance(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        mandate = Mandate(self.id, options, inputs.assets)
        estimates = Estimates(self.id, inputs, options)

        def decide(decision: Decision) -> dict[str, np.ndarray] | None:
            limits, covariance = mandate.of(decision), estimates.covariance(decision)
            if covariance is None:
                return None
            check_moves(self.id, np.diag(covariance), decision, inputs.assets)
            volatility = np.sqrt(np.diag(covariance))
            return {"weight": tangency(self.id, volatility, covariance, limits, "has any volatility")}

        return allocate(self.id, inputs.numbers("SLOT"), options, decide)
