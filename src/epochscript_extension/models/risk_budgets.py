"""Weights that share a portfolio's variance out by a budget, by Riskfolio-Lib."""

from __future__ import annotations

import numpy as np
import pandas as pd
import riskfolio

from ..errors import ExecutionFailed
from ..model import Inputs, Model, Options, Outputs
from ..portfolio import Decision, allocate, check_moves, check_rebalancing, given_values, observed

OUTPUTS = ("weight", "risk_contribution")


class RiskParity(Model):
    id = "risk_parity"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        tolerance = options["tol"]
        solver = {"max_iter": options["max_iter"], "tol_gap_abs": tolerance, "tol_gap_rel": tolerance}

        def decide(decision: Decision) -> dict[str, np.ndarray]:
            check_moves(self.id, np.ptp(decision.returns, axis=0), decision, inputs.assets)
            budget = np.full(len(decision.assets), 1 / len(decision.assets))
            return {"weight": _weights(self.id, decision.returns, budget, options["max_weight"], solver)}

        return _with_shares(self.id, inputs.numbers("SLOT"), options, decide)


class RiskBudgeting(Model):
    id = "risk_budgeting"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def decide(decision: Decision) -> dict[str, np.ndarray] | None:
            budget = np.ones(len(decision.assets))
            if "budget" in inputs.slots:
                budget = given_values(self.id, inputs, "budget", decision)
            if budget is None:
                return None
            if budget.min() < 0 or budget.sum() == 0:
                raise ExecutionFailed(f"{self.id}: a budget must not be negative, and one must be more than 0")
            check_moves(self.id, np.ptp(decision.returns, axis=0) + (budget == 0), decision, inputs.assets)
            budget = budget / budget.sum()
            return {"weight": _weights(self.id, decision.returns, budget, options["max_weight"], {})}

        return _with_shares(self.id, inputs.numbers("returns"), options, decide)


def _weights(
    transform: str, returns: np.ndarray, budget: np.ndarray, cap: float, solver: dict[str, float]
) -> np.ndarray:
    weights, held = np.zeros(len(budget)), budget > 0  # without a budget for risk, an asset is not held
    count = held.sum()
    if cap * count < 1:
        raise ExecutionFailed(f"{transform}: no portfolio of {count} assets meets max_weight={cap}")
    # A share of risk is the same in any unit. In units of its own volatility, no asset is much larger than
    # another, which a solver needs. `size` turns the answer back into weights.
    volatility = returns[:, held].std(axis=0)
    size = volatility.min() / volatility
    portfolio = riskfolio.Portfolio(returns=pd.DataFrame(returns[:, held] / volatility))
    portfolio.assets_stats(method_mu="hist", method_cov="hist")
    portfolio.solvers = ["CLARABEL"]
    if solver:
        portfolio.sol_params = {"CLARABEL": solver}
    if cap < 1:  # each weight is at most `cap` times their sum
        portfolio.ainequality, portfolio.binequality = np.diag(size) - cap * size, np.zeros((count, 1))
    found = portfolio.rp_optimization(model="Classic", rm="MV", rf=0, b=budget[held].reshape(-1, 1))
    if found is None:
        raise ExecutionFailed(f"{transform}: the solver found no answer")
    found = found["weights"].to_numpy() * size
    weights[held] = np.minimum(found / found.sum(), cap)
    return weights


def _with_shares(transform: str, returns: np.ndarray, options: Options, decide) -> Outputs:
    """The weights, and on each row the share of the variance that each held weight has.

    A share looks at the `lookback` rows before its own row, so it moves between two decisions.
    """
    outputs = allocate(transform, returns, options, decide, OUTPUTS)
    weights, shares = (outputs.columns[name] for name in OUTPUTS)
    kept, width = observed(returns), options["lookback"]
    for place in range(width, len(kept)):
        held = np.flatnonzero(weights[kept[place]] > 0)
        window = returns[np.ix_(kept[place - width : place], held)]
        earned = window @ weights[kept[place], held]
        moves = earned - earned.mean()
        spread = moves @ moves  # not a number where a held asset has no return
        if spread > 0:
            shares[kept[place]] = 0.0
            shares[kept[place], held] = weights[kept[place], held] * (window.T @ moves) / spread
    return outputs
