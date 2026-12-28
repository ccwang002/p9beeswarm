"""Beeswarm-style geoms for plotnine."""

from __future__ import annotations

from typing import Any

from plotnine.geoms.geom_point import geom_point

from .positions import (
    position_beeswarm,
    position_quasirandom,
)


def _use_default_position(value: Any) -> bool:
    return value is None or value == "identity"


class geom_beeswarm(geom_point):
    """Draw points packed into a beeswarm to reduce overlap.

    This plotnine point layer offsets points along the grouping axis while
    retaining their values on the other axis. Point collision spacing is
    estimated from panel scales; it does not track the rendered point size.
    For a reusable position adjustment, see ``position_beeswarm``.

    Args:
        mapping: A plotnine aesthetic mapping, usually created with ``aes()``.
            The required aesthetics are ``x`` and ``y``.
        data: Layer data. If ``None``, use the plot's data.
        stat: Plotnine statistical transformation. Defaults to ``"identity"``.
        position: Position adjustment. ``None`` or ``"identity"`` selects
            ``position_beeswarm`` with the options below. Any other position
            is used as supplied, so the beeswarm options below are not applied.
        na_rm: If ``True``, remove missing values without a warning.
        cex: Positive multiplier for collision spacing, not point size.
            Defaults to 1.
        method: ``"swarm"`` (default), ``"compactswarm"``, ``"square"``,
            ``"hex"``, ``"center"``, or ``"centre"``. Swarm methods pack
            points sequentially or greedily; grid methods use value-axis bins
            to determine offsets without changing the values themselves.
        priority: Swarm placement order: ``"ascending"`` (default),
            ``"descending"``, ``"density"``, ``"random"``, or ``"none"``
            (input order). For compact swarms, this breaks ties; grid methods
            ignore it.
        width: Collision diameter along the grouping axis, before ``cex``
            scaling. ``None`` uses one hundredth of the panel's grouping-axis
            scale range. It is not a limit on the total swarm width.
        dodge_width: Total width used to place aesthetic groups side by side.
            ``None`` disables dodging; dodging requires multiple groups and a
            repeated group value.
        group_on_x: Group on x if ``True`` or y if ``False``, unless overridden
            by ``orientation``. If both are ``None``, the axis with fewer
            distinct values is chosen, with ties going to x.
        orientation: Grouping axis, ``"x"`` or ``"y"``; overrides ``group_on_x``.
        side: Offset direction: ``0`` for both sides, ``1`` for right or up,
            and ``-1`` for left or down.
        corral: Treatment of offsets outside the corral: ``"none"`` (default),
            ``"gutter"`` (clip), ``"wrap"``, ``"random"``, or ``"omit"``
            (set the position to missing).
        corral_width: Total corral width in grouping-axis data units; defaults
            to 0.9 and must be positive when a corral is used.
        random_state: Seed or NumPy ``Generator`` for random priority or corral
            placement. ``None`` creates an unseeded generator.
        **kwargs: Additional plotnine point-layer options and aesthetics, such
            as ``size``, ``color``, ``alpha``, ``show_legend``, and
            ``inherit_aes``.

    Example:
        ```python
        import pandas as pd
        from plotnine import aes, ggplot
        from p9beeswarm import geom_beeswarm

        data = pd.DataFrame({"group": ["a", "a", "b"], "value": [1, 1, 2]})
        ggplot(data, aes("group", "value")) + geom_beeswarm(cex=1.5)
        ```
    """

    def __init__(
        self,
        mapping=None,
        data=None,
        *,
        stat: Any = "identity",
        position: Any = "identity",
        na_rm: bool = False,
        cex: float = 1.0,
        method: str = "swarm",
        priority: str = "ascending",
        width: float | None = None,
        dodge_width: float | None = None,
        group_on_x: bool | None = None,
        orientation: str | None = None,
        side: int = 0,
        corral: str = "none",
        corral_width: float = 0.9,
        random_state: Any = None,
        preserve_data_axis: bool = False,
        **kwargs: Any,
    ):
        """Initialize the layer; see the class docstring for options."""
        if _use_default_position(position):
            position = position_beeswarm(
                width=width,
                cex=cex,
                method=method,
                priority=priority,
                dodge_width=dodge_width,
                group_on_x=group_on_x,
                orientation=orientation,
                side=side,
                corral=corral,
                corral_width=corral_width,
                random_state=random_state,
                preserve_data_axis=preserve_data_axis,
            )
        super().__init__(
            mapping=mapping,
            data=data,
            stat=stat,
            position=position,
            na_rm=na_rm,
            **kwargs,
        )


class geom_quasirandom(geom_point):
    """Draw points with vipor-style offsets to reveal their distribution.

    Points are spread along the grouping axis, usually according to the
    density of their values, while the other axis retains those values. For a
    reusable position adjustment, see ``position_quasirandom``.

    Args:
        mapping: A plotnine aesthetic mapping, usually created with ``aes()``.
            The required aesthetics are ``x`` and ``y``.
        data: Layer data. If ``None``, use the plot's data.
        stat: Plotnine statistical transformation. Defaults to ``"identity"``.
        position: Position adjustment. ``None`` or ``"identity"`` selects
            ``position_quasirandom`` with the options below. Any other position
            is used as supplied, so the quasirandom options below are not applied.
        na_rm: If ``True``, remove missing values without a warning.
        width: Multiplier for offsets in grouping-axis data units. ``None``
            uses 0.4 times the smallest spacing between grouping-axis positions
            after dodging, or 0.4 if there is only one position.
        varwidth: Scale each group's offsets by the square root of its size
            relative to ``max_length``. Defaults to ``False``.
        bandwidth: Positive density-bandwidth adjustment; smaller values give
            a closer fit. Defaults to 0.5.
        nbins: Positive number of density grid points. ``None`` uses 1024 for
            ``"quasirandom"`` and ``"pseudorandom"``, or the larger of 2 and
            the group size divided by 5, rounded up, for other methods.
        method: ``"quasirandom"`` (default), ``"pseudorandom"``, ``"maxout"``
            (alias ``"smiley"``), ``"minout"`` (alias ``"frowney"``),
            ``"tukey"``, or ``"tukeyDense"``. These use low-discrepancy,
            random, binned, or Tukey-texture offsets, respectively.
        dodge_width: Total width used to place aesthetic groups side by side.
            ``None`` disables dodging; dodging requires multiple groups and a
            repeated group value.
        group_on_x: Group on x if ``True`` or y if ``False``, unless overridden
            by ``orientation``. If both are ``None``, the axis with fewer
            distinct values is chosen, with ties going to x.
        orientation: Grouping axis, ``"x"`` or ``"y"``; overrides ``group_on_x``.
        max_length: Reference group size for ``varwidth``. ``None`` uses the
            largest count at a grouping-axis value before dodging. Ignored when
            ``varwidth`` is ``False``.
        random_state: Seed or NumPy ``Generator`` for random methods.
            ``None`` creates an unseeded generator.
        **kwargs: Additional plotnine point-layer options and aesthetics, such
            as ``size``, ``color``, ``alpha``, ``show_legend``, and
            ``inherit_aes``.

    Example:
        ```python
        import pandas as pd
        from plotnine import aes, ggplot
        from p9beeswarm import geom_quasirandom

        data = pd.DataFrame({"group": ["a", "a", "b"], "value": [1, 1, 2]})
        ggplot(data, aes("group", "value")) + geom_quasirandom(width=0.3)
        ```
    """

    def __init__(
        self,
        mapping=None,
        data=None,
        *,
        stat: Any = "identity",
        position: Any = "identity",
        na_rm: bool = False,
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
        **kwargs: Any,
    ):
        """Initialize the layer; see the class docstring for options."""
        if _use_default_position(position):
            position = position_quasirandom(
                width=width,
                varwidth=varwidth,
                bandwidth=bandwidth,
                nbins=nbins,
                method=method,
                dodge_width=dodge_width,
                group_on_x=group_on_x,
                orientation=orientation,
                max_length=max_length,
                random_state=random_state,
            )
        super().__init__(
            mapping=mapping,
            data=data,
            stat=stat,
            position=position,
            na_rm=na_rm,
            **kwargs,
        )


__all__ = ["geom_beeswarm", "geom_quasirandom"]
