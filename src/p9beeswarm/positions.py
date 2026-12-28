"""Plotnine position adjustments for beeswarm-style plots.

The position adjustments do the data transformation; the corresponding geoms
are intentionally thin wrappers around :class:`plotnine.geoms.geom_point`.
Keeping the transformation here means that a swarm can be shared by several
geoms and can be composed with plotnine's normal layer machinery.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from plotnine.positions.position import position
from plotnine.scales.scale_continuous import scale_continuous
from plotnine.scales.scale_discrete import scale_discrete

from beeswarm import beeswarm, quasirandom
from beeswarm.core import _grid_rows


def _resolution(values: np.ndarray) -> float:
    """Return the smallest positive spacing in *values*."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    unique = np.unique(finite)
    if len(unique) < 2:
        return 1.0
    return float(np.min(np.diff(unique)))


def _as_numeric_axis(data: pd.DataFrame, axis: str) -> pd.DataFrame:
    """Convert a discrete axis to plotnine's numeric representation.

    Plotnine normally performs this conversion before a position is called.
    Handling object and categorical columns as well makes the position classes
    useful in focused tests and when called directly.
    """
    if pd.api.types.is_numeric_dtype(data[axis]):
        data[axis] = data[axis].astype(float)
    else:
        data[axis] = pd.Series(
            pd.factorize(data[axis], sort=False)[0] + 1,
            index=data.index,
            dtype=float,
        )
    return data


def _dodge(data: pd.DataFrame, axis: str, width: float) -> pd.DataFrame:
    """Place groups side-by-side around each discrete-axis value."""
    result = data.copy()
    if width == 0:
        return result

    for axis_value, category in data.groupby(
        axis, sort=False, observed=True, dropna=False
    ):
        groups: list[Any] = list(pd.unique(category["group"]))
        if len(groups) < 2:
            continue
        try:
            groups.sort()
        except TypeError:
            # Group identifiers are normally integers, but a stable order is
            # preferable to failing for a user-supplied object column.
            groups.sort(key=str)
        step = width / len(groups)
        axis_center = cast(float, axis_value)
        centers = {
            group: axis_center - width / 2 + step / 2 + index * step
            for index, group in enumerate(groups)
        }
        for group, center in centers.items():
            mask = category["group"] == group
            result.loc[category.index[mask], axis] = center
    return result


def _is_dodgeable(data: pd.DataFrame, dodge_width: float | None) -> bool:
    """Whether a layer has a repeated grouping aesthetic to dodge."""
    if dodge_width is None or "group" not in data:
        return False
    groups = data["group"]
    return bool(groups.nunique(dropna=False) > 1 and groups.duplicated().any())


def _orientation(data: pd.DataFrame, params: dict[str, Any]) -> bool:
    """Return ``True`` when x is the discrete (swarm) axis."""
    value = params.get("orientation")
    if value not in (None, "x", "y"):
        raise ValueError("orientation must be 'x', 'y', or None")
    if value == "x":
        return True
    if value == "y":
        return False
    group_on_x = params.get("group_on_x")
    if group_on_x is not None:
        return bool(group_on_x)
    return data["x"].nunique(dropna=False) <= data["y"].nunique(dropna=False)


def _random_generator(random_state: Any) -> Any:
    """Create one generator for all groups in a panel."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def get_range(scale: Any) -> float:
    """Return a position scale's upstream-compatible range.

    This mirrors ggbeeswarm's ``get_range`` helper: continuous scales use the
    difference between their limits, while discrete scales use the number of
    unique limits. Explicit limits take precedence over trained values, and a
    zero-length range is normalized to one.
    """
    result: float
    if isinstance(scale, scale_discrete):
        discrete_limits: Any = scale.final_limits
        result = float(len(pd.unique(np.asarray(discrete_limits, dtype=object))))
    elif isinstance(scale, scale_continuous):
        continuous_limits: Any = scale.final_limits
        result = abs(float(continuous_limits[1]) - float(continuous_limits[0]))
    else:
        raise TypeError(f"unknown position scale type: {type(scale).__name__}")
    return float(result) if result else 1.0


def _data_range(values: pd.Series) -> float:
    """Provide the position-scale range when called outside plotnine's build."""
    finite = values.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    span = float(np.ptp(finite))
    return span if span else 1.0


def _beeswarm_sizes(
    data: pd.DataFrame,
    params: dict[str, Any],
    swarm_axis: str,
    value_axis: str,
    scales: Any,
) -> tuple[float, float]:
    """Match ggbeeswarm's one-hundredth-of-scale collision circle sizes."""
    if scales is None:
        swarm_range = _data_range(data[swarm_axis])
        value_range = _data_range(data[value_axis])
    else:
        swarm_range = get_range(getattr(scales, swarm_axis))
        value_range = get_range(getattr(scales, value_axis))
    width = params["width"]
    x_size = float(width) if width is not None else swarm_range / 100
    return x_size, value_range / 100


def _position_swarm(
    data: pd.DataFrame,
    params: dict[str, Any],
    algorithm: str,
    scales: Any,
) -> pd.DataFrame:
    """Shared panel pipeline for all swarm positions."""
    if data.empty:
        return data

    result = data.copy()
    x_is_discrete = _orientation(result, params)
    swarm_axis = "x" if x_is_discrete else "y"
    value_axis = "y" if x_is_discrete else "x"
    result = _as_numeric_axis(result, swarm_axis)
    is_grid = algorithm == "beeswarm" and params["method"] in {
        "center",
        "centre",
        "square",
        "hex",
    }
    if is_grid and not params["preserve_data_axis"]:
        result[value_axis] = result[value_axis].astype(float)

    counts = result.groupby(swarm_axis, observed=True, dropna=False).size()
    inferred_max_length = int(counts.max()) if len(counts) else 0
    dodge_width = params.get("dodge_width")
    dodged = _is_dodgeable(result, dodge_width)
    if dodged:
        result = _dodge(result, swarm_axis, float(cast(float, dodge_width)))

    if dodged:
        grouping = ["group", swarm_axis]
    else:
        grouping = [swarm_axis]
    max_length = params.get("max_length")
    if max_length is None:
        max_length = inferred_max_length

    width = params["width"]
    if algorithm != "beeswarm" and width is None:
        # ggbeeswarm derives the default width after collision/dodging. The
        # distance between dodged group centers, rather than the original
        # categorical spacing, is the scale of quasirandom offsets.
        width = 0.4 * _resolution(result[swarm_axis].to_numpy(dtype=float))
    if algorithm == "beeswarm":
        x_size, y_size = _beeswarm_sizes(result, params, swarm_axis, value_axis, scales)
    rng = _random_generator(params.get("random_state"))
    for _, group in result.groupby(grouping, sort=False, observed=True, dropna=False):
        indices = group.index
        values = result.loc[indices, value_axis].to_numpy(dtype=float)
        if algorithm == "beeswarm":
            offsets = beeswarm(
                values,
                width=width,
                cex=params["cex"],
                method=params["method"],
                priority=params["priority"],
                side=params["side"],
                corral=params["corral"],
                corral_width=params["corral_width"],
                random_state=rng,
                x_size=x_size,
                y_size=y_size,
                data_range=params.get("data_range"),
            )
            if is_grid and not params["preserve_data_axis"]:
                _, midpoints = _grid_rows(
                    values,
                    method=params["method"],
                    y_size=y_size,
                    cex=params["cex"],
                    data_range=params.get("data_range"),
                )
                result.loc[indices, value_axis] = midpoints
        else:
            offsets = quasirandom(
                values,
                width=width,
                bandwidth=params["bandwidth"],
                nbins=params["nbins"],
                method=params["method"],
                varwidth=params["varwidth"],
                max_length=max_length,
                random_state=rng,
            )
        result.loc[indices, swarm_axis] += offsets
    return result


class _SwarmPosition(position):
    """Base class implementing the common position pipeline."""

    algorithm: ClassVar[str] = "quasirandom"

    def setup_params(self, data: pd.DataFrame) -> dict[str, Any]:
        params = deepcopy(self.params)
        if self.algorithm == "beeswarm" and params["method"] in {
            "center",
            "centre",
            "square",
            "hex",
        }:
            value_axis = "y" if _orientation(data, params) else "x"
            values = pd.to_numeric(data[value_axis], errors="coerce").to_numpy(
                dtype=float
            )
            finite = values[np.isfinite(values)]
            if finite.size:
                minimum, maximum = float(np.min(finite)), float(np.max(finite))
                span = maximum - minimum
                params["data_range"] = (minimum - 0.01 * span, maximum + 0.01 * span)
        return params

    @classmethod
    def compute_panel(cls, data, scales, params):
        return _position_swarm(data, params, cls.algorithm, scales)


class position_beeswarm(_SwarmPosition):
    """Pack points along a grouping axis to reduce overlap.

    Points retain their values on the other axis, including with grid methods.
    Collision spacing is estimated from panel scale ranges rather than the
    rendered point size. Use this position with any compatible plotnine geom.

    Args:
        width: Collision diameter along the grouping axis in data units, before
            scaling by ``cex``. If ``None``, use one hundredth of the panel's
            grouping-axis scale range. This is not a maximum swarm width.
        cex: Positive multiplier for collision spacing. Increase it for more
            separation; it does not change the rendered point size.
        method: Placement algorithm. ``"swarm"`` places points in priority
            order; ``"compactswarm"`` greedily chooses the point that can be
            placed closest to the group center. ``"square"``, ``"hex"``, and
            ``"center"`` (or ``"centre"``) assign offsets using bins on the
            value axis and a square, hexagonal, or centered grid, respectively.
        priority: Placement order for swarm methods: ``"ascending"``,
            ``"descending"``, ``"density"`` (densest first), ``"random"``, or
            ``"none"`` (input order). For ``"compactswarm"``, it breaks ties.
            Grid methods ignore this argument.
        dodge_width: Total width over which aesthetic groups are placed
            side by side at each grouping-axis value. ``None`` disables dodging;
            dodging also requires multiple groups and a repeated group value.
        group_on_x: Choose the grouping axis when ``orientation`` is ``None``:
            ``True`` for x, ``False`` for y. If both are ``None``, the axis
            with fewer distinct values is chosen, with ties going to x.
        orientation: Grouping axis, ``"x"`` or ``"y"``. Overrides
            ``group_on_x`` when specified.
        side: Direction of offsets: ``0`` for both sides, ``1`` for right or
            up, and ``-1`` for left or down.
        corral: Treatment of offsets outside the corral: ``"none"`` leaves them
            unchanged, ``"gutter"`` clips them to the boundary, ``"wrap"`` wraps
            them, ``"random"`` replaces them with random offsets inside the
            corral, and ``"omit"`` sets them to missing.
        corral_width: Total width of the corral in grouping-axis data units.
            Must be positive when ``corral`` is not ``"none"``.
        random_state: Seed or NumPy ``Generator`` for random priority or corral
            placement. ``None`` creates an unseeded generator.

    Example:
        ```python
        import pandas as pd
        from plotnine import aes, geom_point, ggplot
        from p9beeswarm import position_beeswarm

        data = pd.DataFrame({"category": ["a", "a", "b"], "value": [1, 1, 2]})
        ggplot(data, aes("category", "value")) + geom_point(
            position=position_beeswarm(cex=1.5, orientation="x")
        )
        ```
    """

    algorithm: ClassVar[str] = "beeswarm"

    def __init__(
        self,
        width: float | None = None,
        cex: float = 1.0,
        method: str = "swarm",
        priority: str = "ascending",
        dodge_width: float | None = None,
        group_on_x: bool | None = None,
        orientation: str | None = None,
        side: int = 0,
        corral: str = "none",
        corral_width: float = 0.9,
        random_state: Any = None,
        preserve_data_axis: bool = False,
    ):
        """Initialize the position; see the class docstring for options."""
        self.params = {
            "width": width,
            "cex": cex,
            "method": method,
            "priority": priority,
            "dodge_width": dodge_width,
            "group_on_x": group_on_x,
            "orientation": orientation,
            "side": side,
            "corral": corral,
            "corral_width": corral_width,
            "random_state": random_state,
            "preserve_data_axis": preserve_data_axis,
        }


class position_quasirandom(_SwarmPosition):
    """Spread points along a grouping axis using vipor-style offsets.

    Most methods scale offsets by the estimated density of the values, giving
    a violin-like distribution while retaining each point's value on the
    other axis. This position can be used with any compatible plotnine geom.

    Args:
        width: Multiplier for the offsets in grouping-axis data units. If
            ``None``, use 0.4 times the smallest spacing between grouping-axis
            positions after dodging, or 0.4 if there is only one position.
        varwidth: If ``True``, multiply each group's offsets by the square root
            of its size relative to ``max_length``. Defaults to ``False``.
        bandwidth: Positive adjustment factor for the density bandwidth.
            Smaller values give a closer fit to the data; defaults to 0.5.
        nbins: Positive number of density grid points. If ``None``, use 1024
            for ``"quasirandom"`` and ``"pseudorandom"``, otherwise use the
            larger of 2 and the group size divided by 5, rounded up.
        method: Offset method: ``"quasirandom"`` uses a low-discrepancy
            sequence; ``"pseudorandom"`` uses random offsets; ``"maxout"``
            (alias ``"smiley"``) and ``"minout"`` (alias ``"frowney"``)
            arrange values within density bins; ``"tukey"`` and
            ``"tukeyDense"`` use Tukey texture. The default is ``"quasirandom"``.
        dodge_width: Total width over which aesthetic groups are placed
            side by side at each grouping-axis value. ``None`` disables dodging;
            dodging also requires multiple groups and a repeated group value.
        group_on_x: Choose the grouping axis when ``orientation`` is ``None``:
            ``True`` for x, ``False`` for y. If both are ``None``, the axis
            with fewer distinct values is chosen, with ties going to x.
        orientation: Grouping axis, ``"x"`` or ``"y"``. Overrides
            ``group_on_x`` when specified.
        max_length: Reference group size for ``varwidth``. If ``None``, use
            the largest count at a grouping-axis value before dodging. Ignored
            when ``varwidth`` is ``False``.
        random_state: Seed or NumPy ``Generator`` for random methods.
            ``None`` creates an unseeded generator.

    Example:
        ```python
        import pandas as pd
        from plotnine import aes, geom_point, ggplot
        from p9beeswarm import position_quasirandom

        data = pd.DataFrame({"category": ["a", "a", "b"], "value": [1, 1, 2]})
        ggplot(data, aes("category", "value")) + geom_point(
            position=position_quasirandom(width=0.3, orientation="x")
        )
        ```
    """

    algorithm: ClassVar[str] = "quasirandom"

    def __init__(
        self,
        width: float | None = None,
        varwidth: bool = False,
        bandwidth: float = 0.5,
        nbins: int | None = None,
        method: str = "quasirandom",
        dodge_width: float | None = None,
        group_on_x: bool | None = None,
        orientation: str | None = None,
        max_length: float | None = None,
        random_state: Any = None,
    ):
        """Initialize the position; see the class docstring for options."""
        self.params = {
            "width": width,
            "varwidth": varwidth,
            "bandwidth": bandwidth,
            "nbins": nbins,
            "method": method,
            "dodge_width": dodge_width,
            "group_on_x": group_on_x,
            "orientation": orientation,
            "max_length": max_length,
            "random_state": random_state,
        }


__all__ = ["position_beeswarm", "position_quasirandom"]
