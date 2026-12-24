"""Weights from a tree of similar assets, by Riskfolio-Lib."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import riskfolio
from scipy.cluster import hierarchy

from ..errors import ExecutionFailed, OptionsRefused
from ..model import Inputs, Model, Options, Outputs
from ..portfolio import (
    Decision,
    Limits,
    Mandate,
    SuppliedCovariance,
    allocate,
    check_covariance,
    check_full_investment,
    check_mandate,
    check_moments,
    check_moves,
    check_rebalancing,
    covariance_settings,
)
from ..portfolio_options import PortfolioRiskParameters


# The measures that are negative for returns whose tail is a gain, such as those of cash.
LOSSES = ("VaR", "CVaR", "TG", "EVaR", "RLVaR", "WR")


def _library(
    transform: str, linkage: str, limits: Limits, decision: Decision, assets: Sequence[str], **settings: object
) -> riskfolio.HCPortfolio:
    count = len(decision.assets)
    if not limits.lower.sum() <= 1 <= limits.upper.sum():
        raise ExecutionFailed(f"{transform}: no portfolio of {count} assets meets every limit")
    if linkage == "DBHT" and count < 4:
        raise ExecutionFailed(
            f"{transform}: linkage=DBHT needs at least 4 assets with the history, got {count}"
        )
    check_moves(transform, np.ptp(decision.returns, axis=0), decision, assets)
    # Text names: one of the library's distances cannot read numbers.
    names = [str(place) for place in range(count)]
    portfolio = riskfolio.HCPortfolio(returns=pd.DataFrame(decision.returns, columns=names), **settings)
    portfolio.w_max = pd.Series(limits.upper, index=names)
    portfolio.w_min = pd.Series(limits.lower, index=names)
    return portfolio


def _lone(transform: str, limits: Limits) -> np.ndarray:
    if not limits.lower[0] <= 1 <= limits.upper[0]:
        raise ExecutionFailed(
            f"{transform}: only one asset can be held, and its limits do not allow a weight of 1"
        )
    return np.ones(1)


class Hrp(Model):
    id = "hrp"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        mandate = Mandate(self.id, options, inputs.assets)
        tree = ("cluster_order", "merge_height", "merge_parent", "leaf_parent")

        def decide(decision: Decision) -> dict[str, np.ndarray]:
            limits = mandate.of(decision)
            if len(decision.assets) == 1:
                return {"weight": _lone(self.id, limits)} | dict(zip(tree, np.array([[0.0], [-1], [-1], [-1]])))
            portfolio = _library(self.id, options["linkage"], limits, decision, inputs.assets)
            # The original method takes the tree as it comes, without turning its branches.
            found = portfolio.optimization(model="HRP", linkage=options["linkage"], leaf_order=False)
            shape = merges(portfolio.clustering, portfolio.sort_order)
            return {"weight": limits.fit(found["weights"].to_numpy())} | dict(zip(tree, shape))

        return allocate(self.id, inputs.numbers("SLOT"), options, decide, ("weight", *tree))


def merges(linkage: np.ndarray, order: Sequence[int]) -> np.ndarray:
    """(rank, height of its merge, the merge that one joins, the merge the asset itself joins).

    The assets in `order` stand side by side, and each merge joins two neighbouring runs of them. It is
    recorded on the last asset of its first run, and is named by that asset's rank. -1 means none.
    """
    count = len(order)
    rank = np.argsort(order)
    height, above, own = np.full((3, count), -1.0)
    runs = {asset: (rank[asset], rank[asset]) for asset in range(count)}
    place = {}
    for number, (one, other, distance, _) in enumerate(linkage, start=count):
        first, second = sorted((runs[int(one)], runs[int(other)]))
        runs[number], place[number] = (first[0], second[1]), first[1]
        height[order[first[1]]] = distance
        for child in (int(one), int(other)):
            if child < count:
                own[child] = first[1]
            else:
                above[order[place[child]]] = first[1]
    return np.array([rank, height, above, own])


class Herc(Model):
    id = "herc"

    def check(self, options: Options) -> None:
        check_rebalancing(self.id, options)
        check_mandate(self.id, options)
        check_full_investment(self.id, options)
        check_moments(self.id, options, ("covariance",))
        check_moments(self.id, options, ("covariance",), "clustering_moments")
        check_covariance(self.id, options)
        mandate = options["mandate"]
        ranges = [mandate.default_bounds, *mandate.asset_bounds.values()]
        if mandate.exposures or any(bound.lower < 0 or bound.upper > 1 for bound in ranges):
            raise OptionsRefused(f"{self.id}: a mandate may only have ranges within 0 and 1 for each asset")
        parameters = options["risk_parameters"]
        if (parameters.p_em, parameters.p_esm) != (2, 2):
            raise OptionsRefused(f"{self.id}: risk_parameters.p_em and p_esm must be 2 between clusters")
        try:
            riskfolio.HCPortfolio(**_risk_settings(parameters))
        except (TypeError, ValueError) as error:
            raise OptionsRefused(f"{self.id}: risk_parameters: {error}") from error

    def execute(self, inputs: Inputs, options: Options) -> Outputs:
        mandate = Mandate(self.id, options, inputs.assets)
        risk = SuppliedCovariance.of(self.id, inputs, options)
        clustering = SuppliedCovariance.of(
            self.id, inputs, options, "clustering_covariance", "clustering_moments"
        )
        by_covariance = options["codependence"] == "custom_cov"
        if clustering and not by_covariance:
            raise ExecutionFailed(f"{self.id}: a clustering covariance needs codependence=custom_cov")
        if by_covariance and not (clustering or risk):
            raise ExecutionFailed(f"{self.id}: codependence=custom_cov needs a supplied covariance")
        if clustering and risk:
            raise ExecutionFailed(f"{self.id}: supply a covariance for the risk or for the clusters, not both")
        if risk and options["covariance_method"] != "hist":
            raise ExecutionFailed(f"{self.id}: use a supplied covariance or covariance_method, not both")

        def decide(decision: Decision) -> dict[str, np.ndarray | float] | None:
            limits, count = mandate.of(decision), len(decision.assets)
            supplied = risk or clustering
            covariance = supplied.at(decision) if supplied else None
            if supplied and covariance is None:
                return None
            if options["n_clusters"] > count:
                raise ExecutionFailed(
                    f"{self.id}: n_clusters is {options['n_clusters']}, but only {count} assets have the history"
                )
            if count == 1:
                return {"weight": _lone(self.id, limits), "cluster": 0.0, "num_clusters": 1.0}
            settings = _risk_settings(options["risk_parameters"])
            portfolio = _library(self.id, options["linkage"], limits, decision, inputs.assets, **settings)
            estimate = covariance_settings(options)
            method = estimate.pop("method")
            names = portfolio.assetslist
            arguments = dict(
                model="HERC2" if options["equal_within_clusters"] else "HERC",
                codependence=options["codependence"],
                rm="MV" if options["risk_measure"] == "variance" else options["risk_measure"],
                rf=options["risk_parameters"].rf,
                method_cov="custom_cov" if risk else method,
                dict_cov=estimate,
                custom_cov=pd.DataFrame(covariance, index=names, columns=names) if supplied else None,
                linkage=options["linkage"],
                opt_k_method=options["opt_k_method"],
                # The automatic count compares at least three assets.
                k=options["n_clusters"] or (1 if count < 3 else None),
                max_k=options["max_k"],
                bins_info=options["bins_count"] or options["bins_info"],
                alpha_tail=options["alpha_tail"],
                gs_threshold=options["gs_threshold"],
                leaf_order=options["leaf_order"],
            )
            no_cut = (
                f"{self.id}: the tree by linkage={options['linkage']} cannot be cut into the clusters asked for. "
                "Assets that move alike, or a linkage of centroid or median, can cause that"
            )
            try:
                found = portfolio.optimization(**arguments)
            except (ValueError, ZeroDivisionError) as error:
                raise ExecutionFailed(f"{no_cut} ({error})") from error
            clusters = hierarchy.cut_tree(portfolio.clustering, n_clusters=portfolio.k)[:, 0]
            # The library cuts the tree in two ways, one between clusters and one within them.
            between = hierarchy.fcluster(portfolio.clustering, portfolio.k, criterion="maxclust")
            if not len(set(zip(clusters, between))) == len(set(between)) == portfolio.k:
                raise ExecutionFailed(no_cut)
            if options["risk_measure"] in LOSSES:
                _check_losses(self.id, portfolio, options, clusters)
            return {
                "weight": limits.fit(found["weights"].to_numpy()),
                "cluster": clusters,
                "num_clusters": float(portfolio.k),
            }

        return allocate(self.id, inputs.numbers("SLOT"), options, decide, ("weight", "cluster", "num_clusters"))


def _check_losses(
    transform: str, portfolio: riskfolio.HCPortfolio, options: Options, clusters: np.ndarray
) -> None:
    """Refuse a tail without a loss. The library would turn negative risks into weights that look fine."""
    settings = _risk_settings(options["risk_parameters"])
    settings = {name: value for name, value in settings.items() if name not in ("p_em", "p_esm")}

    def loss(places: np.ndarray, weights: np.ndarray) -> float:
        return riskfolio.Sharpe_Risk(
            returns=portfolio.returns.iloc[:, places],
            w=weights.reshape(-1, 1),
            cov=portfolio.cov.iloc[places, places],
            rm=options["risk_measure"],
            rf=options["risk_parameters"].rf,
            solver=portfolio.solver_rl,
            **settings,
        )

    count = len(clusters)
    losses = np.array([loss(np.array([place]), np.ones(1)) for place in range(count)])
    groups = [np.flatnonzero(clusters == number) for number in range(portfolio.k)]
    if losses.min() > 0 and len(groups) > 1:  # the library compares clusters by their own losses
        shares = [1 / losses[group] for group in groups]
        losses = np.array([loss(group, share / share.sum()) for group, share in zip(groups, shares)])
    if losses.min() <= 0:
        raise ExecutionFailed(
            f"{transform}: {options['risk_measure']} of an asset or a cluster is not a loss over a window, so it "
            "cannot share out the weights. A measure of variation, such as variance, always can"
        )


def _risk_settings(parameters: PortfolioRiskParameters) -> dict[str, object]:
    names = ("alpha", "beta", "a_sim", "b_sim", "kappa", "kappa_g", "p_em", "p_esm")
    return {name: getattr(parameters, name) for name in names}
