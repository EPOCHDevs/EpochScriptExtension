"""Kelly weights for several assets, by Riskfolio-Lib."""

from __future__ import annotations

import numpy as np
import pandas as pd
import riskfolio

from ..errors import ExecutionFailed
from ..model import Inputs, Model, Options, Outputs
from ..portfolio import Decision, allocate, check_cap, check_rebalancing


class MaxGrowth(Model):
    id = "max_growth"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        def decide(decision: Decision) -> dict[str, np.ndarray]:
            return {"weight": _weights(self.id, decision.returns, options["max_weight"])}

        return allocate(self.id, inputs.numbers("returns"), options, decide)


def _weights(transform: str, returns: np.ndarray, cap: float) -> np.ndarray:
    count = returns.shape[1]
    check_cap(transform, count, cap)
    portfolio = riskfolio.Portfolio(returns=pd.DataFrame(returns), upperlng=cap)
    portfolio.mu = pd.DataFrame(returns.mean(axis=0)[None])
    # The library takes the root of a covariance even when nothing uses it. That of the returns may have none,
    # such as when an asset never moves.
    portfolio.cov = pd.DataFrame(np.eye(count))
    portfolio.solvers = ["CLARABEL"]
    # `exact` is the mean of the logarithm of the portfolio's growth on each row, not an approximation of it.
    found = portfolio.optimization(model="Classic", rm="MV", obj="MaxRet", kelly="exact")
    if found is None:
        raise ExecutionFailed(f"{transform}: the solver found no answer")
    return np.minimum(found["weights"].to_numpy(), cap)
