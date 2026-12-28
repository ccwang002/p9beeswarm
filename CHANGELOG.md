# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

### Added

- Added `preserve_data_axis` to `geom_beeswarm` and `position_beeswarm` to retain original data-axis values for grid methods.

### Changed

- Expanded the beeswarm and quasirandom geom and position docstrings with parameter details and examples.

### Fixed

- Matched `center`, `square`, and `hex` grid placement to R ggbeeswarm, including shared row boundaries and default data-axis discretization.


## [0.3.0] - 2026-09-20

### Changed

- Improve documentation.

### Removed

- Removed `geom_sina`/`position_sina` and the `beeswarm.sina` helper. The bundled sina-plot algorithm did not correspond to any upstream R package (neither `beeswarm`/`vipor`/`ggbeeswarm` nor `ggforce`, which is what plotnine's own `stat_sina`/`geom_sina` port) and produced different point placement. Use plotnine's built-in [`geom_sina`](https://plotnine.org) instead, which already matches the R `ggforce::geom_sina` implementation.

### Fixed

- Fixed `vipor.tukeyTexture` (used by `method="tukey"` in `geom_quasirandom`/`geom_beeswarm`) applying its periodic "+2" texture boost only to the first 50 output values instead of to every recycled 50-value cycle, causing the point layout to diverge from R's `vipor::tukeyTexture` for groups larger than 50 observations.
- Fixed `vipor.offsetSingleGroup` disabling jitter for `method="tukeyDense"`, which collapsed its offsets into at most 50 discrete bands instead of the continuously jittered texture R's `vipor::tukeyTexture(y)` (default `jitter=TRUE`) produces.



## [0.2.1] - 2026-09-15

### Changed

- Documented installation from PyPI and usage in the README.



## [0.2.0] - 2026-09-15

### Added

- Added plotnine beeswarm, quasirandom, and sina `geom_*` and their corresponding `position_*` functions.
- Added Python compatibility modules for the upstream `beeswarm` and `vipor` packages.
- Added Upstream parity tests and side-by-side examples for `ggbeeswarm`.

### Changed

- Added typed APIs, Python 3.10 support, and `uv`-based package builds and testing.

### Fixed

- Corrected beeswarm, quasirandom, and density behavior to match the upstream R implementations.

[Unreleased]: https://github.com/ccwang002/p9beeswarm/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ccwang002/p9beeswarm/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/ccwang002/p9beeswarm/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ccwang002/p9beeswarm/releases/tag/v0.2.0
