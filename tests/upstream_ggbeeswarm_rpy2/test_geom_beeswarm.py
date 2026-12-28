"""Built-coordinate parity for ggbeeswarm's documented Iris example."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from plotnine import aes, facet_wrap, ggplot, scale_x_continuous
from plotnine.data import mpg, penguins
from sklearn.datasets import load_iris

from p9beeswarm import geom_beeswarm


@pytest.fixture(scope="module")
def r_ggbeeswarm() -> Any:
    """Load R ggbeeswarm dependencies and return robjects, or skip."""
    try:
        from rpy2 import robjects  # type: ignore[import-not-found, import-untyped]
        from rpy2.robjects import (  # type: ignore[import-not-found, import-untyped]
            packages,
        )
        from rpy2.robjects.packages import (  # type: ignore[import-not-found, import-untyped]
            PackageNotInstalledError,
        )
    except (ImportError, RuntimeError) as error:
        pytest.skip(f"R and rpy2 are unavailable: {error}")
    try:
        packages.importr("ggbeeswarm")
        packages.importr("ggplot2")
    except (PackageNotInstalledError, RuntimeError) as error:
        pytest.skip(f"R ggbeeswarm dependencies are unavailable: {error}")
    return robjects


def test_documented_iris_geom_beeswarm_coordinates_match_upstream(
    r_ggbeeswarm: Any,
) -> None:
    """Compare built Iris plot coordinates with ggbeeswarm's output."""
    dataset: Any = load_iris()
    iris = pd.DataFrame(
        dataset.data,
        columns=["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"],
    ).assign(Species=[dataset.target_names[index] for index in dataset.target])

    expected_x = np.asarray(
        r_ggbeeswarm.r(
            """
            ggplot2::ggplot_build(
              ggplot2::ggplot(datasets::iris, ggplot2::aes(Species, Sepal.Length)) +
                ggbeeswarm::geom_beeswarm()
            )$data[[1]]$x
            """
        ),
        dtype=float,
    )
    expected_y = np.asarray(
        r_ggbeeswarm.r(
            """
            ggplot2::ggplot_build(
              ggplot2::ggplot(datasets::iris, ggplot2::aes(Species, Sepal.Length)) +
                ggbeeswarm::geom_beeswarm()
            )$data[[1]]$y
            """
        ),
        dtype=float,
    )

    plot = ggplot(iris, aes("Species", "Sepal.Length")) + geom_beeswarm()
    plot._build()
    actual = plot.layers[0].data

    np.testing.assert_allclose(actual["x"], expected_x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual["y"], expected_y, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", ["center", "square", "hex"])
@pytest.mark.parametrize("side", [-1, 0, 1])
@pytest.mark.parametrize("preserve_data_axis", [False, True])
@pytest.mark.parametrize("orientation", ["x", "y"])
def test_grid_geom_coordinates_match_upstream(
    r_ggbeeswarm: Any,
    method: str,
    side: int,
    preserve_data_axis: bool,
    orientation: str,
) -> None:
    """Compare grid coordinates with ggbeeswarm across configuration options."""
    values = [0.0, 0.1, 0.2, 0.2, 0.9, 1.0, 0.17, 0.21, 0.21, 0.53, 0.98]
    categories = [1] * 6 + [2] * 5
    data = pd.DataFrame(
        {"category": categories, "value": values, "id": range(len(values))}
    )
    x, y = ("category", "value") if orientation == "x" else ("value", "category")
    plot = ggplot(data, aes(x, y, label="id")) + geom_beeswarm(
        method=method,
        side=side,
        cex=1.7,
        orientation=orientation,
        preserve_data_axis=preserve_data_axis,
    )
    plot._build()
    actual = plot.layers[0].data.sort_values("label")

    r_build = r_ggbeeswarm.r(
        """
        function(category, value, method, side, preserve, orientation) {
          d <- data.frame(category=category, value=value, id=seq_along(value)-1)
          mapping <- if (orientation == "x") ggplot2::aes(category, value, label=id)
                     else ggplot2::aes(value, category, label=id)
          p <- ggplot2::ggplot(d, mapping) +
            ggbeeswarm::geom_beeswarm(method=method, side=side, cex=1.7,
              orientation=orientation, preserve.data.axis=preserve)
          result <- suppressWarnings(ggplot2::ggplot_build(p)$data[[1]])
          result[order(result$label), c("x", "y")]
        }
        """
    )
    expected = r_build(
        r_ggbeeswarm.FloatVector(categories),
        r_ggbeeswarm.FloatVector(values),
        method,
        side,
        preserve_data_axis,
        orientation,
    )
    for axis in ("x", "y"):
        np.testing.assert_allclose(
            actual[axis], np.asarray(expected.rx2(axis)), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("method", ["center", "square", "hex"])
@pytest.mark.parametrize("dataset", ["penguins", "mpg"])
def test_grid_geom_report_datasets_match_upstream(
    r_ggbeeswarm: Any, method: str, dataset: str
) -> None:
    """Compare grid coordinates with ggbeeswarm on example datasets."""
    if dataset == "penguins":
        data = (
            penguins[["species", "bill_length_mm"]]
            .dropna()
            .rename(columns={"species": "category", "bill_length_mm": "value"})
        )
        groups = ["Adelie", "Chinstrap", "Gentoo"]
    else:
        data = mpg.loc[
            mpg["class"].isin(["compact", "midsize", "suv"]), ["class", "hwy"]
        ].rename(columns={"class": "category", "hwy": "value"})
        groups = ["compact", "midsize", "suv"]
    data = data.copy()
    data["category"] = pd.Categorical(data["category"], categories=groups, ordered=True)
    data["category"] = data["category"].cat.codes + 1
    data["id"] = np.arange(len(data))
    plot = (
        ggplot(data, aes("category", "value", group="category", label="id"))
        + geom_beeswarm(method=method, orientation="x")
        + scale_x_continuous(limits=(0.5, 3.5))
    )
    plot._build()
    actual = plot.layers[0].data.sort_values("label")
    r_build = r_ggbeeswarm.r(
        """
        function(category, value, method) {
          d <- data.frame(category=category, value=value, id=seq_along(value)-1)
          p <- ggplot2::ggplot(d, ggplot2::aes(category, value, group=category, label=id)) +
            ggbeeswarm::geom_beeswarm(method=method, orientation="x") +
            ggplot2::scale_x_continuous(limits=c(.5, 3.5))
          result <- suppressWarnings(ggplot2::ggplot_build(p)$data[[1]])
          result[order(result$label), c("x", "y")]
        }
        """
    )
    expected = r_build(
        r_ggbeeswarm.FloatVector(data["category"].tolist()),
        r_ggbeeswarm.FloatVector(data["value"].tolist()),
        method,
    )
    for axis in ("x", "y"):
        np.testing.assert_allclose(
            actual[axis], np.asarray(expected.rx2(axis)), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("method", ["center", "square", "hex"])
@pytest.mark.parametrize("constant", [False, True])
def test_grid_geom_dodging_and_corral_match_upstream(
    r_ggbeeswarm: Any, method: str, constant: bool
) -> None:
    """Compare dodged and corralled grid coordinates with ggbeeswarm."""
    values = [2.0] * 6 if constant else [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    data = pd.DataFrame(
        {"value": values, "group_id": [1, 2, 1, 2, 1, 2], "id": range(6)}
    )
    plot = ggplot(
        data, aes("1", "value", group="group_id", label="id")
    ) + geom_beeswarm(
        method=method,
        cex=10,
        orientation="x",
        dodge_width=0.8,
        corral="gutter",
        corral_width=0.08,
    )
    plot._build()
    actual = plot.layers[0].data.sort_values("label")
    r_build = r_ggbeeswarm.r(
        """
        function(value, method) {
          d <- data.frame(value=value, group_id=c(1,2,1,2,1,2), id=0:5)
          p <- ggplot2::ggplot(d, ggplot2::aes(1, value, group=group_id, label=id)) +
            ggbeeswarm::geom_beeswarm(method=method, cex=10, orientation="x",
              dodge.width=0.8, corral="gutter", corral.width=0.08)
          result <- suppressWarnings(ggplot2::ggplot_build(p)$data[[1]])
          result[order(result$label), c("x", "y")]
        }
        """
    )
    expected = r_build(r_ggbeeswarm.FloatVector(values), method)
    for axis in ("x", "y"):
        np.testing.assert_allclose(
            actual[axis], np.asarray(expected.rx2(axis)), rtol=0, atol=1e-12
        )


def test_grid_geom_uses_layer_range_for_facet_panels(r_ggbeeswarm: Any) -> None:
    """Compare grid ranges across facet panels with ggbeeswarm."""
    data = pd.DataFrame(
        {"value": [0, 1, 0.1, 0.1, 0.11, 0.11], "panel": [1, 1, 2, 2, 2, 2]}
    )
    plot = (
        ggplot(data, aes("1", "value", label="value"))
        + geom_beeswarm(method="hex", cex=4, orientation="x")
        + facet_wrap("panel")
    )
    plot._build()
    actual = plot.layers[0].data
    expected = r_ggbeeswarm.r(
        """
        local({
          d <- data.frame(value=c(0,1,.1,.1,.11,.11), panel=c(1,1,2,2,2,2))
          p <- ggplot2::ggplot(d, ggplot2::aes(1, value, label=value)) +
            ggbeeswarm::geom_beeswarm(method="hex", cex=4, orientation="x") +
            ggplot2::facet_wrap(~panel)
          suppressWarnings(ggplot2::ggplot_build(p)$data[[1]])
        })
        """
    )
    for axis in ("x", "y"):
        np.testing.assert_allclose(
            actual[axis], np.asarray(expected.rx2(axis)), rtol=0, atol=1e-12
        )
