"""Test swarm layout, corral, and argument handling."""

import numpy as np
import pytest

from beeswarm import beeswarm, quasirandom, swarmx
from beeswarm.core import _grid_rows


def test_swarmx_returns_upstream_style_columns_and_checks_collisions():
    """Check returned coordinates for three colliding points."""
    result = swarmx(np.zeros(3), np.zeros(3), x_size=1, y_size=1, fast=False)
    np.testing.assert_allclose(result.x, [0, 1, -1])
    np.testing.assert_allclose(result["y"], np.zeros(3))


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("side, expected", [(1, [0, 1, 2]), (-1, [0, -1, -2])])
def test_swarmx_one_sided_layout(compact, side, expected):
    """Check both one-sided layouts with and without compaction."""
    result = swarmx(
        np.zeros(3), np.zeros(3), x_size=1, y_size=1, side=side, compact=compact
    )
    np.testing.assert_allclose(result.x, expected)


@pytest.mark.parametrize(
    "priority", ["ascending", "descending", "density", "random", "none"]
)
def test_priority_modes_are_deterministic(priority):
    """Check each priority mode is reproducible with a fixed seed."""
    values = np.array([0.0, 0.01, 0.02, 1.0])
    first = swarmx(0, values, x_size=0.5, y_size=1, priority=priority, random_state=42)
    second = swarmx(0, values, x_size=0.5, y_size=1, priority=priority, random_state=42)
    np.testing.assert_array_equal(first.x, second.x)


@pytest.mark.parametrize("corral", ["gutter", "wrap", "random", "omit"])
def test_corral_modes_control_runaway_points(corral):
    """Check corrals bound offsets or omit overflowing points."""
    result = swarmx(
        0,
        np.zeros(20),
        x_size=1,
        y_size=1,
        corral=corral,
        corral_width=0.9,
        random_state=3,
    )
    if corral == "omit":
        assert np.isnan(result.x).sum() > 0
    else:
        assert np.nanmin(result.x) >= -0.45
        assert np.nanmax(result.x) <= 0.45


def test_swarmx_preserves_missing_values_and_supports_log_data():
    """Check missing values and logarithmic scaling on both axes."""
    result = swarmx(10, [1, np.nan, 10], x_size=1, y_size=1, log="y")
    assert np.isnan(result.x[1])
    np.testing.assert_array_equal(result.y, [1, np.nan, 10])
    np.testing.assert_allclose(
        swarmx(10, [1, 1], x_size=1, y_size=1, log="x").x, [10, 100]
    )


def test_beeswarm_methods_and_vipor_helpers():
    """Check centered offsets and missing values in both helpers."""
    values = np.array([0.0, 0.0, 1.0, np.nan])
    centered = beeswarm(values, method="center")
    np.testing.assert_allclose(centered[:2], [-0.2, 0.2])
    assert np.isnan(centered[-1])
    assert np.isnan(quasirandom(values)[-1])


@pytest.mark.parametrize(
    "method, expected_offsets, expected_y",
    [
        ("center", [-1.5, -0.5, 0.5, 1.5, -1, 0, 1], [0.5] * 4 + [1.5] * 3),
        ("square", [-1, 0, 1, 2, -1, 0, 1], [0.5] * 4 + [1.5] * 3),
        (
            "hex",
            [-0.25, 0.75, -1.75, -0.75, 0.25, 1.25, -0.25],
            [np.sqrt(3) / 4] * 2 + [3 * np.sqrt(3) / 4] * 4 + [5 * np.sqrt(3) / 4],
        ),
    ],
)
def test_grid_offsets_and_midpoints_match_r_ggbeeswarm(
    method, expected_offsets, expected_y
):
    """Compare grid offsets and midpoints with ggbeeswarm results."""
    # ggbeeswarm 0.7.3 offset_beeswarm with explicitly supplied expanded limits.
    values = np.array([0, 0.5, 1, 1, 1.1, 1.7, 2])
    rows, midpoints = _grid_rows(
        values, method=method, y_size=1, cex=1, data_range=(0, 2)
    )
    np.testing.assert_allclose(midpoints, expected_y)
    np.testing.assert_allclose(
        beeswarm(values, method=method, x_size=1, y_size=1, data_range=(0, 2)),
        expected_offsets,
    )
    assert np.all(np.isfinite(rows))


def test_grid_bins_are_right_closed_and_keep_missing_values():
    """Check grid bin boundaries and propagation of missing values."""
    values = np.array([0, 1, np.nextafter(1, np.inf), 2, np.nan])
    rows, midpoints = _grid_rows(
        values, method="square", y_size=1, cex=1, data_range=(0, 2)
    )
    np.testing.assert_equal(rows, [1, 1, 2, 2, np.nan])
    np.testing.assert_equal(midpoints, [0.5, 0.5, 1.5, 1.5, np.nan])


def test_invalid_swarm_arguments_fail_loudly():
    """Reject invalid priority and side arguments."""
    with pytest.raises(ValueError, match="priority"):
        swarmx(0, [1, 2], priority="invalid")
    with pytest.raises(ValueError, match="side"):
        swarmx(0, [1], side=2)
