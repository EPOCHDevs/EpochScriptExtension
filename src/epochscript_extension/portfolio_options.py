"""The option types that describe a portfolio, as the engine sends them."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import Any

from .errors import BadRequest, OptionsRefused


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest(f"{path} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise OptionsRefused(f"{path} must be a finite number")
    return float(value)


def _whole(value: Any, path: str) -> int:
    if _number(value, path) != int(value):
        raise OptionsRefused(f"{path} must be a whole number, got {value}")
    return int(value)


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise BadRequest(f"{path} must be text, got {value!r}")
    return value


def _several(read: Callable[[Any, str], Any]) -> Callable[[Any, str], tuple[Any, ...]]:
    def values(value: Any, path: str) -> tuple[Any, ...]:
        if not isinstance(value, list):
            raise BadRequest(f"{path} must be a list, got {value!r}")
        return tuple(read(item, f"{path}[{place}]") for place, item in enumerate(value))

    return values


def _by_name(read: Callable[[Any, str], Any]) -> Callable[[Any, str], dict[str, Any]]:
    def values(value: Any, path: str) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise BadRequest(f"{path} must be an object, got {value!r}")
        return {name: read(item, f"{path}.{name}") for name, item in value.items()}

    return values


def _object(kind: type) -> Callable[[Any, str], Any]:
    """A field that is absent or null keeps its default. `_type` and `_kind` are the engine's own."""

    def read(value: Any, path: str) -> Any:
        sent = {
            name: item
            for name, item in _by_name(lambda item, _: item)(value, path).items()
            if item is not None and name not in ("_type", "_kind")
        }
        fields = {field.name: field.metadata["read"] for field in dataclasses.fields(kind)}
        unknown = sorted(sent.keys() - fields.keys())
        if unknown:
            raise BadRequest(f"{path} has unknown fields: {unknown}")
        return kind(**{name: fields[name](item, f"{path}.{name}") for name, item in sent.items()})

    return read


def _field(read: Callable[[Any, str], Any], default: Any) -> Any:
    if isinstance(default, dict):
        return dataclasses.field(default_factory=dict, metadata={"read": read})
    return dataclasses.field(default=default, metadata={"read": read})


@dataclasses.dataclass(frozen=True)
class Bound:
    """A range. A side that is not given is open."""

    lower: float = _field(_number, -math.inf)
    upper: float = _field(_number, math.inf)


@dataclasses.dataclass(frozen=True)
class Exposure:
    """A range for a weighted sum of the weights. An asset that is not named counts zero."""

    coefficients: Mapping[str, float] = _field(_by_name(_number), {})
    lower: float = _field(_number, -math.inf)
    upper: float = _field(_number, math.inf)
    name: str = _field(_text, "")


@dataclasses.dataclass(frozen=True)
class PortfolioMandate:
    """What a portfolio may hold."""

    default_bounds: Bound = _field(_object(Bound), Bound(0.0, 1.0))
    asset_bounds: Mapping[str, Bound] = _field(_by_name(_object(Bound)), {})
    net_investment: float = _field(_number, 1.0)
    exposures: tuple[Exposure, ...] = _field(_several(_object(Exposure)), ())


@dataclasses.dataclass(frozen=True)
class PortfolioMoments:
    """Estimates the author supplies, for one observation."""

    expected_returns: Mapping[str, float] = _field(_by_name(_number), {})
    covariance: Mapping[str, Mapping[str, float]] = _field(_by_name(_by_name(_number)), {})
    # The asset of each place in a connected covariance tuple whose places have no names.
    covariance_assets: tuple[str, ...] = _field(_several(_text), ())


@dataclasses.dataclass(frozen=True)
class PortfolioRiskParameters:
    """The settings of the risk measures, under Riskfolio-Lib's own names."""

    alpha: float = _field(_number, 0.05)
    beta: float | None = _field(_number, None)
    a_sim: int = _field(_whole, 100)
    b_sim: int | None = _field(_whole, None)
    kappa: float = _field(_number, 0.3)
    kappa_g: float | None = _field(_number, None)
    p_em: int = _field(_whole, 2)
    p_esm: int = _field(_whole, 2)
    rf: float = _field(_number, 0.0)


OBJECTS = {kind.__name__: _object(kind) for kind in (PortfolioMandate, PortfolioMoments, PortfolioRiskParameters)}
LISTS = {"Numeric": _several(_number), "String": _several(_text)}
