# Changes in SysIdentPy

## v0.9.3 (Unreleased)

### CONTRIBUTORS

- JING Huihao (Egbertjing)
- Tuhin Chakrabarty (Tuhin-SnapD)
- Wilson Rocha Lacerda Junior (wilsonrljr)

### CHANGES

- **Model Structure Selection:**
    - Fixed Householder reflections for vectors with a zero first element, zero vectors and values at very large or small scales.
    - Fixed ERR values for unselected terms and preserved `float64` precision when computing the sum of squared outputs with PyTorch.
    - With `err_tol`, `FROLS`, `UOFR` and `MERR` now respect the requested term limit across fits. Automatic order selection compares only the orders reached before or at the threshold. The `info_values` curve can be shorter than `n_info_values`. Direct ERR calculations no longer change `n_terms`.
    - `FROLS`, `UOFR`, `OSF`, `OIF` and `OOS` (`O2S`) now convert integer targets to floating point before fitting. Fixed direct calls to `error_reduction_ratio()` and `information_criterion()` with integer targets.
    - Fixed one-step-ahead prediction with integer targets when Array API dispatch is enabled.

- **Simulation:**
    - `SimulateNARMAX` now reports ERR values in the order of the regressors in `model_code`. Fixed the ERR calculation with integer targets.

- **Basis Functions:**
    - Fixed a bug in `Bilinear` that could omit valid regressors or add invalid ones for explicit or sparse lags in SISO and MISO models. `Bilinear` now ignores `ylag` when generating `NFIR` terms. Previously saved models keep their original column order. To apply the fix when refitting, use a new `Bilinear` instance.

- **Regressor Utilities:**
    - Fixed the maximum lag calculation for MISO systems with lag lists of different lengths.
    - `NAR` now ignores `xlag` and `NFIR` ignores `ylag` when computing `max_lag`, including the training set size check in `MetaMSS`. If the unused lag was larger, the fit now includes samples that were previously skipped.
    - Building the lagged matrix now rejects empty lag lists and repeated, non-integer or non-positive lags. Regressor codes now support NumPy integers in lag lists.

- **Residual Analysis:**
    - Fixed the input mean in the cross-correlation between inputs and residuals. Each lag now uses only the overlapping samples.

- **Regression Metrics:**
    - Fixed integer overflow in regression metrics. `forecast_error` now returns floating-point residuals for integer inputs.
    - Fixed `median_absolute_error` for multidimensional arrays with Array API backends.
    - Improved the accuracy of `mean_squared_log_error` for values close to zero.

- **Compatibility:**
    - You can still use `predict()` with `FROLS`, `UOFR`, `MERR`, `OSF`, `OIF` and `OOS` (`O2S`) models saved before v0.9.3. To refit one of these models with `err_tol` enabled, create a new instance with the original settings. Earlier versions did not store the requested `n_terms` separately from the number of selected terms.
    - Saved models keep their original `max_lag` during prediction. In `NARXNN`, `split_data()` and `data_transform()` recalculate `max_lag`. If the value changes, subsequent predictions may differ.

- **Documentation & Examples:**
    - Clarified how `err_tol` and `n_terms` affect model selection in the book and the Silver Box example. Updated the information criteria plots to show only the orders evaluated.

## v0.9.2

### CONTRIBUTORS

- Samir Angelo Milani Martins (samirmartins)
- Wilson Rocha Lacerda Junior (wilsonrljr)

### CHANGES

- **Model Structure Selection:**
    - Added `MERR` (Multiobjective Error Reduction Ratio) for polynomial SISO NARMAX models. It combines dynamic and static signals before polynomial expansion and uses only dynamic data to estimate parameters. With `weights=(1, 0)` and `include_initial_samples=False`, it matches `FROLS` under the same settings.

- **Model Analysis:**
    - Added `sysidentpy.model_analysis` to find equilibria, linearize `Polynomial` and `Bilinear` models and classify local stability.
    - Added `plot_equilibria`, `plot_poles` and `plot_hysteresis`.

- **Parameter Estimation:**
    - Fixed a bug in Extended Least Squares (`unbiased=True`) where a constant in the residual regressors could halve the `LeastSquares` intercept. Thanks to Samir Angelo Milani Martins for reporting it.
    - Fixed static mapping, gain calculation and objective weighting in `AILS`. For three objectives, `weighing_matrix` uses dynamic data, static function and static gain, in that order. `J` keeps the last two in reverse order.

- **Regressor Utilities:**
    - Fixed `get_index_from_regressor_code` for high-degree polynomials while preserving regressor order.

- **Documentation & Examples:**
    - Added tutorials on `MERR` and local stability. Updated the buck converter example and the book chapter on multiobjective parameter estimation.

## v0.9.1

### CONTRIBUTORS

- Wilson Rocha Lacerda Junior (wilsonrljr)

### CHANGES

This release adds configurable basis-function bias, neural-network early stopping, and new regression metrics. It also corrects model selection, prediction, simulation, and numerical behavior, with updated examples, book chapters, and development workflows.

- **Basis Functions & Regressor Utilities:**
    - Added `include_bias=True` to Polynomial and Bilinear, matching the option already available in Bernstein, Legendre, Hermite, Hermite Normalized, and Laguerre. Bias flags are validated, including Bernstein's deprecated `bias` alias.
    - Setting `include_bias=False` removes the constant term from both the generated feature matrix and its regressor codes, keeping selected terms and coefficients aligned throughout fitting, prediction, and simulation. Bilinear rejects the degree-one, bias-free configuration because it generates no regressors.
    - Corrected feature-code generation for non-Polynomial bases, respecting transformation order, ensemble features, and the actual location or absence of the bias. Fourier retains its existing constructor and generated features; it does not gain an `include_bias` option.
    - Updated regressor-code utilities, feature counting, and equation formatting to respect the basis function, lag configuration, bias option, and NAR/NARMAX/NFIR model type. Neural feature counting removes the Polynomial intercept only when present.
    - Added feature-code shape checks while retaining compatibility paths for custom basis functions and existing `regressor_space` overrides.

- **Neural NARX Early Stopping:**
    - Added optional validation-loss early stopping to `NARXNN`, with configurable `patience` and `min_delta`. Training restores the network weights from the best validation epoch.
    - Reused the existing validation-data flow. NAR models can monitor validation loss and use early stopping with `y_test` alone; NARMAX and NFIR models still require `X_test` and `y_test`.
    - Added validation for early-stopping parameters, missing validation data, non-finite validation loss, and training data without samples beyond the maximum lag.

- **Model Structure Selection:**
    - Fixed FROLS and UOFR stopping with `err_tol`: the regressor that reaches the threshold is now retained, keeping the selected structure, estimated parameters, and reported ERR aligned.
    - Fixed Entropic Regression backward elimination to check the conditional-information threshold before removing a term. Forward and backward selection reuse the tolerance estimated for the fit.
    - Corrected ER intercept handling so it identifies the actual bias column instead of assuming that the first feature is always a constant.
    - Fixed ordered column selection, including duplicate and empty selections, in OSF/OIF/OOS for strict Array API backends, preserving the namespace and device. The scoring policy for rank-deficient subsets is unchanged.

- **MetaMSS & BPSOGSA:**
    - Added consistent random-state handling throughout population generation and optimizer updates. Integer seeds reproduce trajectories on repeated fits or optimization calls; supplied generator instances advance their state.
    - Corrected BPSOGSA mass calculation and agent ordering, and improved handling of equal, extreme, and non-finite fitness values. Optimization fails explicitly when no candidate has finite fitness.
    - Preserved the configured MetaMSS search-space lags across candidate evaluation and repeated fits. Added checks for single-output data, sufficient identification samples, valid significance levels, and population probabilities, with bounded resampling of empty candidates.
    - MetaMSS now uses identification residuals for coefficient significance tests. Pruning is applied only to supported full-rank OLS designs with residual degrees of freedom, using a QR-based covariance calculation and scaled residual variance. The documentation describes these tests as a selection heuristic rather than confirmatory post-selection inference.
    - Candidate validation now prepends the training tail as initial conditions, so candidates with different lags are scored over the same validation observations. The selected model is re-estimated after optimization.
    - Corrected the MetaMSS BIC penalty to `n_parameters * log(n_samples)`. AIC and BIC now use scaled log MSE, preserving comparisons under changes of output units without flooring positive errors. Exact fits use a finite convention local to MetaMSS so they remain eligible for optimization.
    - Corrected MetaMSS complexity-penalty indexing for full-size models and handling of non-finite loss values.

- **Prediction & Simulation:**
    - Centralized prediction validation, recursive block scheduling, dtype handling, exponent caching, and CPU fallback in `BaseMSS`, with model selectors, simulation, general estimators, and neural estimators using the shared workflow.
    - Fixed NAR n-step prediction for polynomial and non-polynomial bases, including incomplete final blocks. Each block restarts from the preceding observed outputs, and initial conditions are prepended exactly once.
    - Clarified and validated free-run, one-step, and n-step contracts, including output shapes, input-column counts, aligned observation lengths, integer step counts, and NAR forecast horizons. NFIR forecast modes consistently use the input-only feature matrix.
    - Corrected `NARXNN` NFIR recursive input-lag handling and preserved neural prediction dtype and individual module training modes. Prediction no longer changes the fitted NAR input count.
    - Improved prediction dtype promotion, exponent-cache invalidation, and non-NumPy fallback handling. CPU fallback operates on a model copy and returns predictions in the caller's namespace and device.
    - Fixed variable and lag decoding for delays of 100–999 and the ninth and later inputs, including shared prediction, simulation, and AILS matrix-building paths.
    - `SimulateNARMAX` now preserves the supplied `model_code` row order so each coefficient remains paired with its intended regressor. Added checks for missing, duplicate, and ambiguous regressor codes, and accepted parameter vectors with shape `(n_terms,)` or `(n_terms, 1)`.

- **Regression Metrics:**
    - Added `mean_absolute_scaled_error` (MASE), using the supplied training observations and a configurable seasonal period for the naive-forecast scale, with validation of shapes and the seasonal period.
    - Added the public `log_mean_squared_error` metric with Array API support. Residual scaling avoids underflow or overflow when squaring finite residuals. This computes log(MSE), not MSLE, and returns negative infinity for exact fits; the finite model-selection convention remains in MetaMSS.
    - Regression metrics now reject incompatible `y` and `yhat` shapes instead of silently broadcasting them. In particular, `(N,)` and `(N, 1)` must be aligned explicitly.
    - Defined NRMSE and RRSE for constant targets: zero for a perfect prediction and infinity for an imperfect prediction, while preserving NaN errors.
    - Defined zero/zero SMAPE contributions as zero and rejected MSLE targets or predictions less than or equal to -1, outside its real logarithm domain.

- **Parameter Estimation & Numerical Maintenance:**
    - TotalLeastSquares now uses reduced SVD for tall and square augmented matrices, avoiding an unused quadratic-size left-singular-vector matrix. Wide matrices retain full SVD to preserve the right null space and existing TLS formula.
    - Fixed independent copies of RLS parameter history for strict Array API backends. This does not change RLS initialization or its non-default-device allocation behavior.
    - Replaced deprecated NumPy operations in UOFR, multiobjective estimation, and simulation utilities.

- **Array API Testing:**
    - Updated vendored `array-api-extra` from v0.10.1 to v0.11.0, replacing the experimental testing overlay with the complete upstream implementation while retaining vendored `array-api-compat` v1.14.0.
    - Adopted the public Array API testing assertions through a small test-only facade. Backend-aware tests avoid unnecessary NumPy materialization and check namespaces, shapes, and dtypes; intentional NumPy-only tests retain NumPy assertions.
    - Added coverage for assertion normalization, scalar and zero-dimensional cases, backend mismatches, and non-default devices. Retained a narrowly scoped expected failure for the known `array-api-strict` device-transfer issue under NumPy 1.x.
    - Corrected a FROLS prediction-prefix assertion and stabilized the Fourier neural-network test with an explicit learning rate.

- **Documentation & Examples:**
    - Added and revised the Portuguese validation and case-study chapters and updated their English counterparts, including model evaluation, residual analysis, forecasting, and benchmark workflows.
    - Updated the Air Passenger, M4, PV forecasting, F-16, Silverbox, Bouc–Wen, Wiener–Hammerstein, coupled electric device (CE8), and electromechanical MetaMSS notebooks and their English/Portuguese tutorials, including refreshed results and figures where applicable.
    - Updated the existing-model simulation example to match the corrected coefficient ordering, and documented bias configuration, feature codes, neural early stopping, and forecast-mode semantics.
    - Corrected quickstart variable references, API docstring formatting, and mathematical rendering in the book. Updated installation examples to use version placeholders resolved from the package being documented.
    - Updated English and Portuguese book download links to the latest PDF/EPUB artifacts and removed outdated MOBI links.
    - Added a security policy with private vulnerability-reporting guidance and documented that loading `.syspy` or pickle model files can execute code and should be restricted to trusted sources.

- **Tooling & CI:**
    - Added a workflow that requests book artifact builds in `sysidentpy-data` when book sources or MkDocs configuration change on `main`.
    - Prepared the documentation for external validation, added a strict MkDocs build before deployment, configured closest-reference resolution, and corrected localized theme settings.
    - Updated documentation hooks to render package-version placeholders while keeping the latest PyPI version separate from the version being documented.
    - Corrected CI extras installation and dependency quoting, restricted test-workflow permissions to read-only repository contents, and removed unused OIDC write permission from the PyPI publishing workflow.
    - Raised development-only minimums to `pytest-cov >=5.0.0` and `array-api-strict >=2.1.3`. Runtime dependency requirements are unchanged.
    - Treat package deprecation warnings as test failures and exclude vendored sources from Black and pre-commit formatting/lint hooks.

### IMPACT

Early stopping and bias exclusion are opt-in. Existing basis functions retain their default generated feature matrices, while corrected feature codes can change `regressor_code` and `final_model` metadata for non-Polynomial bases. Fourier retains its existing feature expansion.

Selected structures, optimizer trajectories, coefficients, and predictions can change where previous behavior was incorrect, including MetaMSS validation and statistics, BPSOGSA updates, ER backward elimination, ERR-threshold stopping, regressor decoding, and NAR/NFIR prediction. Code supplying `theta` to `SimulateNARMAX` must follow the row order of `model_code`, rather than the internal regressor-space order.

Regression metrics require matching observation shapes. Callers relying on broadcasting between `(N,)` and `(N, 1)` must align those arrays explicitly. Constant-target metrics and zero/zero SMAPE pairs now have defined results. The standard installation and runtime dependency requirements remain unchanged; Array API testing dependencies are development-only.

### TESTING

Expanded regression tests cover bias inclusion and exclusion across fitting, feature codes, equation formatting, simulation, and prediction; ERR-threshold selection; long-lag and multi-input decoding; polynomial and non-polynomial forecast modes; and TLS equivalence to the full-SVD formulation.

MetaMSS and BPSOGSA tests cover seeded optimization, candidate validation alignment, coefficient statistics, repeated fits, invalid candidates, and information-criterion rankings across output scales. Neural tests cover validation requirements, patience, minimum improvement, best-weight restoration, repeated training, and NAR validation without exogenous inputs.

Metric and assertion tests exercise NumPy, PyTorch CPU, and `array-api-strict`, including integer and boolean promotion, extreme residual scales, exact fits, non-finite inputs, shape validation, input preservation, and non-default devices.

Local validation on Python 3.12 passed 1,558 tests with NumPy 2.3.5 (16 skipped) and 1,557 tests with NumPy 1.26.4 (16 skipped and one expected failure). Coverage was 98.66% in both environments. Ruff, Black, distribution builds, and wheel smoke tests passed. GPU execution was not part of this local validation. The CI test matrix continues to cover Python 3.10–3.14.

## v0.9.0

### CONTRIBUTORS

- Wilson Rocha Lacerda Junior (wilsonrljr)

### CHANGES

This release introduces experimental, opt-in **Array API standard support**. The strongest automated coverage in this release is for NumPy, PyTorch (CPU and CUDA), and `array_api_strict`, while CuPy and JAX are exposed as experimental compatibility targets through the same dispatch layer. This is a major architectural milestone that brings backend flexibility and GPU-capable execution to supported backend-native paths without changing the NumPy default behavior.

- **Major Feature — Array API Standard Support:**
    - SysIdentPy now provides experimental Array API support through an opt-in dispatch mechanism. Users can enable it globally with `set_config(array_api_dispatch=True)` or temporarily with `config_context(array_api_dispatch=True)`. When disabled (the default), SysIdentPy behaves exactly as before, using NumPy exclusively.
    - The dispatch system is built on vendored copies of `array-api-compat` (v1.14.0) and `array-api-extra` (v0.10.1), following the same approach used by scikit-learn and SciPy. The vendoring strategy avoids adding runtime dependencies and ensures version stability.
    - A new internal module `sysidentpy._lib._array_api` provides the core compatibility layer with functions like `get_namespace()`, `_to_numpy()`, `_lstsq()`, `_zeros()`, `_ones()`, `_concat()`, `_diag()`, `_set_element()`, `_copy()`, `_median()`, `_nanargmin()`, `_vector_norm()`, `_pow()`, and others. Each function is implemented to work across all supported backends, with optimized fast paths for NumPy and robust fallbacks for other namespaces.
    - A new `sysidentpy._lib._err` module provides a backend-agnostic implementation of the Error Reduction Ratio (ERR) slice computation, used by all ERR-based model structure selection algorithms.
    - Thread-safe configuration via `sysidentpy._config` ensures isolation in multi-threaded workloads.

- **Array API Integration Across Modules:**
    - **Model Structure Selection**: FROLS, AOLS, OFRBase, and the Orthogonal Floating Search family (OSF, OIF, OOS/O2S) support Array API dispatch on the validated backends described above. `fit()` and 1-step prediction remain backend-native, while sequential prediction on non-NumPy backends follows the documented NumPy/CPU fallback. UOFR, MetaMSS, Entropic Regression (ER), and RMSS use `_require_numpy_namespace()` to raise a clear error when called with non-NumPy backends, since they depend on NumPy/SciPy operations that do not yet support the Array API standard.
    - **Parameter Estimation**: LeastSquares, RidgeRegression, TotalLeastSquares, RecursiveLeastSquares, AffineLeastMeanSquares, and all 12 LMS family variants (LeastMeanSquares, NormalizedLeastMeanSquares, LeastMeanSquaresSignError, NormalizedLeastMeanSquaresSignError, LeastMeanSquaresSignRegressor, LeastMeanSquaresNormalizedSignRegressor, LeastMeanSquaresSignSign, LeastMeanSquaresNormalizedSignSign, LeastMeanSquaresNormalizedLeaky, LeastMeanSquaresLeaky, LeastMeanSquaresFourth, LeastMeanSquareMixedNorm) fully support Array API dispatch. NonNegativeLeastSquares, BoundedVariableLeastSquares and LeastSquaresMinimalResidual require NumPy due to SciPy dependency.
    - **Basis Functions**: Polynomial, Fourier, and Bilinear basis functions work with Array API dispatch. Bernstein, Legendre, Hermite, Hermite Normalized, and Laguerre remain NumPy-only because they rely on SciPy polynomial evaluators.
    - **Simulation**: The entire simulation module (`SimulateNARMAX`) supports Array API dispatch, with device-preserving array indexing and column extraction.
    - **Metrics**: All regression metrics (MSE, RMSE, NRMSE, RRSE, MAE, MedAE, R², SMAPE, forecast error, explained variance, and others) support Array API dispatch.
    - **Utilities**: `check_arrays`, `information_matrix` (including `shift_column` and `build_lagged_matrix`), and residual analysis support Array API dispatch.
    - **NARMAX Base**: The prediction pipeline (`predict`, `_basis_function_predict`) supports Array API dispatch. `fit()` and 1-step prediction remain backend-native, while sequential prediction on non-NumPy backends (`steps_ahead=None` or `steps_ahead > 1`) uses a NumPy/CPU fallback and converts predictions back to the original namespace and device.

- **New Public API:**
    - `sysidentpy.set_config(array_api_dispatch=True/False)` — set global configuration.
    - `sysidentpy.get_config()` — retrieve current configuration.
    - `sysidentpy.config_context(array_api_dispatch=True/False)` — context manager for temporary configuration.

- **Bug Fixes:**
    - Fixed scalar indexing in Entropic Regression when using NumPy 2.x: `np.array(piv)` now uses `np.asarray(piv, dtype=np.intp)` to avoid float64 index errors.
    - Fixed RMSS `_prepare_datasets` to validate input dimension consistency before the model building loop, avoiding a confusing error from `build_lagged_matrix` when dimensions mismatch.
    - Public Array API `fit()`/`predict()` boundaries now reject mixed namespaces and mixed devices explicitly instead of silently normalizing inputs to the first array.
    - Removed a dead-code guard (`if piv[i] not in []`) in Entropic Regression backward elimination.

- **Testing:**
    - Added Array API dispatch tests across all major modules using `array_api_strict` (reference implementation) and PyTorch CPU/CUDA backends.
    - Added `config_context` integration tests verifying namespace preservation through complete fit/predict cycles.
    - Added cross-backend numerical equivalence tests (NumPy vs PyTorch) for ERR computation.
    - Added release-gate tests for mixed namespace/device rejection and sequential CPU-fallback namespace restoration.
    - Added tests confirming `Fourier` and `Bilinear` accept Array API inputs and that SciPy-dependent basis functions fail fast under dispatch.
    - Added new example notebook `array-api-benchmark.ipynb` demonstrating Array API dispatch usage and performance comparisons across backends.

- **Tooling & Configuration:**
    - Updated Ruff from v0.2.2 to v0.15.8 (local and pre-commit). Applied all new best practices from updated rule set.
    - Updated pre-commit hook id from `ruff` to `ruff-check` to match Ruff v0.15.x conventions.
    - Replaced deprecated `TCH` rule prefix with `TC` in Ruff configuration.
    - Removed `isort` from dev dependencies (Ruff handles import sorting).
    - Added `array-api-strict >=2.0` to dev dependencies for testing.
    - Added `[tool.ruff.lint.per-file-ignores]` section to suppress `PLC0415` in test files.

### IMPACT

Array API support is one of the most significant architectural changes in SysIdentPy's history. It enables researchers and practitioners to use validated GPU-capable backends such as PyTorch for supported backend-native paths without changing their model code beyond toggling a configuration flag, while keeping CuPy and JAX explicitly experimental until the automated evidence catches up. The opt-in design preserves full backward compatibility, and unsupported SciPy-dependent paths now fail fast instead of over-claiming compatibility. The implementation follows the patterns established by scikit-learn and SciPy, ensuring alignment with the broader Scientific Python ecosystem's direction toward hardware-agnostic computing.

### TESTING

The CI matrix continues to test against Python 3.10–3.14. Array API dispatch is exercised with `array_api_strict` (skipped gracefully when not installed) and PyTorch backends, including namespace-preservation checks, public mixed-input rejection, sequential fallback restoration, and fail-fast coverage for NumPy-only paths.

## v0.8.0

### CONTRIBUTORS

- Wilson Rocha Lacerda Junior (wilsonrljr)

### CHANGES

This release adds two new families of model structure selection algorithms, fixes to UOFR, and comprehensive documentation and configuration updates.

- **New Features:**
    - Added `RMSS` (Robust Model Structure Selection), a new algorithm for selecting model structure using the Overall Mean Absolute Error (OMAE) criterion with leave-one-out resampling by default. Designed for robustness on small sample sizes and multiple datasets. Based on the paper by Gu, Y., & Wei, H.-L., "A Robust Model Structure Selection Method for Small Sample Size and Multiple Datasets Problems." Fully compatible with existing SysIdentPy estimators and basis functions.
    - Added the Orthogonal Floating Search family of algorithms: `OSF` (Orthogonal Sequential Floating Forward), `OIF` (Orthogonal Insertion-removal Floating search), `OOS` (Orthogonal Oscillating Search), and `O2S` (alias for OOS). These algorithms combine orthogonal projections with the Error Reduction Ratio (ERR) criterion and floating feature selection strategies. Drop-in compatible with existing SysIdentPy API.

- **Bug Fixes / Improvements:**
    - Fixed UOFR Sobolev augmentation to match the original paper equations.
    - Improved UOFR performance with BLAS-level block operations and einsum.

- **Testing:**
    - Added comprehensive test suites for RMSS and OFS algorithms.
    - Expanded UOFR tests including depth-based coverage for repeated swing failures.

- **Documentation & Configuration:**
    - Added API documentation pages for RMSS and Orthogonal Floating Search algorithms.
    - Updated quickstart guides (EN, PT, ES) to list all available MSS algorithms.
    - Fixed outdated Python and NumPy version requirements in README.
    - Fixed changelog URL in pyproject.toml (master → main).
    - Updated Black target_version to match supported Python versions (3.10–3.14).
    - Removed deprecated Ruff `ignore-init-module-imports` setting.
    - Widened dev dependency version pins for pytest and pytest-cov.
    - Added graceful import guard for optional PyTorch dependency.
    - Upgraded `actions/setup-python` to v5 in CI workflow.
    - Updated copyright year to 2026.

### IMPACT

Two new families of model structure selection algorithms expand the toolkit available to researchers and practitioners. RMSS addresses the important problem of robust model selection with small datasets, while the OFS family provides flexible floating search strategies for model term selection.

### TESTING

Expanded test suites cover all new algorithms. The CI matrix continues to test against Python 3.10–3.14.

## v0.7.0

### CONTRIBUTORS

- Wilson Rocha Lacerda Junior (wilsonrljr)
- aryan

### CHANGES

This release introduces human-readable equation exports, reproducible neural workflows, major runtime improvements, and the largest documentation refresh in the project's history with localized content and a redesigned site.

- **New Features:**
    - Added `sysidentpy.utils.equation_formatter` with helper APIs such as `format_equation` so any trained model can output a symbolic equation that respects the selected basis function, lags, and `pivv` ordering.
    - `NeuralNarx` now exposes a `random_state` argument, normalizes constructor parameters, reuses pinned tensors across devices, and reports verbose metrics in a single pass, making experiments deterministic and lighter on GPU/CPU memory.
    - The formatter returns structured `EquationItem` objects, making it easy for documentation, notebooks, and external tools to embed the exact set of regressors and coefficients that define the fitted model.

- **Performance Improvements:**
    - Polynomial basis functions cache column-combination indices and evaluate terms with vectorized multiplications and preallocated buffers; large NARX/NARMAX fits with degree ≥3 run several times faster.
    - `predict` and internal regressor builders reuse exponent matrices and exponent buffers, drastically reducing allocations for long simulations.
    - UOFR, ERR, and helper routines such as `shift_column` were rewritten around BLAS-friendly slices/einsum, while Accelerated OLS is now fully vectorized.

- **API Changes:**
    - Official support now targets Python 3.10–3.14 (and the CI test matrix reflects it); Python 3.8/3.9 were removed in order to guarantee compatibility with NumPy ≥2.0 and the newest PyTorch.
    - Mutual information metrics (`mutual_information_knn` and `conditional_mutual_information`) sort indices before slicing distance matrices, making epsilon selection deterministic across NumPy releases.
    - Torch dependencies were bumped and workflows updated so coverage results are published automatically on pull requests.

- **Documentation & Website:**
    - Docs were reorganized under `docs/en`, `docs/es`, and `docs/pt`; Material for MkDocs now uses `mkdocs-static-i18n`, a brand-new translation guide, and full Portuguese translations (book, developer guide, quickstart, landing pages). Spanish landing/home pages and assets were added too.
    - Every tutorial and how-to notebook was converted to Markdown so the site renders reliably on mobile, diffs stay readable, and translators can work straight from text.
    - Added new how-to guides (custom basis functions, Neural NARX walkthrough, saving/loading models, simulating existing models, extended least squares, etc.) plus refreshed community support pages and READMEs.
    - Landing pages received a fresh layout with new CSS, organization logos, color-aware logo variants, refined “Trusted by” blocks, and per-language home templates.
    - MkDocs now runs custom hooks (`scripts/mkdocs_hooks.py`) that call the PePy API to inject live download counters and the latest PyPI version into the site.

- **Testing, Tooling & CI:**
    - Added extensive tests covering MetaMSS, OFRBase, AOLS, ERR, Neural NARX branches, simulation helpers, general estimators, and the new equation formatter; regression spaces now have deterministic fixtures.
    - GitHub Actions gained a coverage publishing workflow and pass secrets needed to hydrate download metrics during docs builds.
    - `.gitignore` and dev tooling were updated to tolerate `.venv`, `uv` artifacts, and modern linters, simplifying local setups.

### IMPACT

Equation exports make it trivial to audit the final model, reproducible neural training unlocks fair benchmarks, and the performance work shortens both fitting and simulation time for high-order models. Localized documentation (English, Spanish, Portuguese) plus the translated book dramatically expand the community that can learn SysIdentPy.

### TESTING

The CI matrix now runs against Python 3.10–3.14, publishes coverage, and the expanded pytest suite exercises the new formatter, MetaMSS, OFR/AOLS flows, simulation utilities, neural branches, and documentation hooks.

## v0.6.0

### CONTRIBUTORS

- wilsonrljr
- oliveira-mark

### CHANGES

This release introduces significant improvements focused on improving code organization, readability, and compliance with PEP8 standards. It also includes a new foundational class for Error Reduction Ratio (ERR) based algorithms, expanded testing, and the discontinuation of Python 3.7 support.


- **New Features:**
  - Introduced the `OFRBase` class, encapsulating common methods essential for ERR-based algorithms.
  - Refactored the `FROLS` class to inherit from `OFRBase`, focusing it solely on the ERR algorithm.
  - Implemented the Ultra Orthogonal Forward Regression (UOFR) algorithm, also inheriting from `OFRBase`.

- **API Changes:**
  - **BREAKING CHANGE**: Fixed a typo in Bernstein Basis Function. Previously it was defined as Bersntein.
  - **Refactoring and Modularization:**
    - Extracted the `InformationMatrix` class from `narmax_base` into a new module: `utils.information_matrix`.
    - Moved specific methods to newly created modules: `utils.lags` and `utils.simulation`, promoting better separation of concerns.
    - Add deprecation message for RidgeRegression `solver` argument.

- **Code Quality Improvements:**
  - Renamed variables and methods for better readability and PEP8 compliance, including changing uppercase variable names to lowercase.
  - Updated imports to use new utility modules, reducing redundancy and improving maintainability.
  - Removed unused imports and redundant parentheses, streamlining the codebase.
  - Change python version in deploy action.

- **Testing Enhancements:**
  - Added comprehensive tests for basis functions: Bernstein, Bilinear, Hermite (normalized), Laguerre, and Legendre.
  - Introduced tests for utility methods, including `narmax_tools`, `save_load`, and the new simulation utilities.
  - Increased test coverage to **92%**, ensuring robustness and reliability.

- **Validation and Error Handling:**
  - Implemented a validation check for `train_percentage`, raising an error for values exceeding 100%.
  - Adapted methods and tests following the removal of the `InformationMatrix` class to ensure consistency across the codebase.

- **Documentation Updates:**
  - Launched a redesigned frontend page featuring a modern UI and improved responsiveness.
  - Restructured multiple sections for better organization and clarity.
  - Overhauled key guides, including `quick_start`, `developer_guide`, and `user_guide`.
  - Added new examples, including the Lorenz System and Chaotic Map.
  - Enhanced grammar and readability across documentation.
  - Updated dependencies related to `mkdocs` for better performance and compatibility.
  - Improved Google Analytics integration.
  - Fixed broken links for the Nubank and Estatidados blogs, and refined link formatting in the book.
  - Updated class docstrings to align with the latest changes.
  - Standardized docstrings and method signatures to use lowercase variable names, following PEP8 guidelines.
  - Revised contribution examples to reflect the latest `sysidentpy` version.
  - Integrated book examples into traditional documentation, with direct links to the book section.
  - Adjusted structure, titles, and links across various docs and examples for better navigation.
  - Removed dataset files; datasets are now hosted in a dedicated repository, `sysidentpy-data`.
  - Acknowledged JetBrains support and collaboration in the README and sponsor page.
  - Fix edit uri when clicking to edit doc page in doc website.
  - Now every example loads the data from `sysidentpy-data` repository.

- **Python Version Support Update:**
  - **Support for Python 3.7 has been discontinued.** This aligns with the official end of support for Python 3.7 and resolves compatibility issues with newer dependencies.
  - Certain parameter estimation algorithms, such as Bounded Variable Least Squares, require newer versions of SciPy that no longer support Python 3.7.
  - Users can still run SysIdentPy on Python 3.7, but some features, including some parameter estimation functionalities, will be unavailable.

### IMPACT

These changes improve the modularity, readability, and maintainability of the codebase. The introduction of the `OFRBase` class simplifies the implementation of ERR-based algorithms, facilitating future extensions. Comprehensive testing ensures the reliability of both new and existing functionalities.

### TESTING

All new and existing tests were executed, achieving **92% test coverage**.


## v0.5.3

### CONTRIBUTORS

- wilsonrljr

### CHANGES

IMPORTANT! This update addresses a bug related to the Bilinear basis function for models with more the 2 inputs. This release keep providing crucial groundwork for the future development of SysIdentPy, making easier to add new features and improve the code, setting the stage for a robust and feature-complete 1.0.0 release in the future.

- **API Changes:**
  - Fix Bilinear basis function issue for models with more than 2 inputs. This fix the `get_max_xlag` method in `basis_function_base` and also fix how `combination_xlag` is created.

## v0.5.2

### CONTRIBUTORS

- wilsonrljr

### CHANGES

IMPORTANT! This update addresses a critical bug related to the Polynomial and Bilinear basis function for models with more the 3 inputs. The issue raised due to the changes in basis function for v0.5.0, but has now been resolved. This release keep providing crucial groundwork for the future development of SysIdentPy, making easier to add new features and improve the code, setting the stage for a robust and feature-complete 1.0.0 release in the feature.

- **API Changes:**
  - Fix Polynomial and Bilinear basis function issue for models with more than 3 inputs.


## v0.5.1

### CONTRIBUTORS

- wilsonrljr

### CHANGES

This update addresses a critical bug related to the unbiased estimator. The issue previously impacted all basis functions but has now been resolved. This release keep providing crucial groundwork for the future development of SysIdentPy, making easier to add new features and improve the code, setting the stage for a robust and feature-complete 1.0.0 release in the feature.

- **Documentation:**
  - Remove unnecessary code when importing basis functions in many examples.

- **API Changes:**
  - Fix unbiased estimator for every basis function.

## v0.5.0

### CONTRIBUTORS

- wilsonrljr
- nataliakeles
- LeWerner42
- Suyash Gaikwad


### CHANGES

This update introduces major new features and important bug fixes. This release provides crucial groundwork for the future development of SysIdentPy, making easier to add new features and improve the code, setting the stage for a robust and feature-complete 1.0.0 release in the feature.


- **New Features:**
  - **MAJOR**: Add Bilinear Basis Function (thanks nataliakeles). Now the user can use Bilinear NARX models for forecasting.
  - **MAJOR**: Add Legendre polynomial basis function. Now the user can use Legendre NARX models for forecasting.
  - **MAJOR**: Add Hermite polynomial basis function. Now the user can use Hermite NARX models for forecasting.
  **MAJOR**: Add Hermite Normalized polynomial basis function. Now the user can use Hermite Normalized NARX models for forecasting.
  **MAJOR**: Add Laguerre polynomial basis function. Now the user can use Laguerre NARX models for forecasting.

- **Documentation:**
  - Add basis function overview.
  - Files related to v.3.* doc removed.
  - Improved formatting in mathematical equations.
  - Fixed typos and grammatical errors in README.md (thanks Suyash Gaikwad and LeWerner42)
  - Minor additions and grammar fixes.
  - Remove book assets from main repository. The assets were moved to sysidentpy-data repository to keep main repository cleaner and lighter.
  - Fixed link in the book cover to ensure it correctly redirects to the book details. Also change x2_val to x_valid in examples of how to use in readme.
  - Add Pix method as an alternative for brazilian sponsors.
  - Fix code documentation for basis function (it was not showing up in the docs before).
  - Remove `pip install` from the list of the dependencies needed in the chapter.

- **Datasets:**
  - Datasets are now available in a separate repository.

- **API Changes:**
  - add deprecated messages for bias and n in Bersntein basis function. Both parameters will be removed in v0.6.0. Use `include_bias` and `degree`, respectively, instead.
  - Deploy-docs.yml: Change option to make a clean build of the documentation.
  - Deploy-docs.yml: Change python version to deploy docs.
  - Support for Python 3.13 depending on the release of the Pytorch 2.6. Every method in sysidentpy works in python 3.13 excluding neural narx.
  - Update mkdocstrings dependency version
  - Change Polynomial check from class name to isinstance method in every class.
  - Remove support for torch==2.4.0 due to pip error in pytorch side. I'll check if it was solved before allow newer versions of pytorch.
  - Make "main" the new default branch. Master branch removed.
  - Change actions from master to main branch.
  - Split basis function classes into multiples files (one for each basis).
  - Fix redundant bias check on bersntein basis.
  - Fix docstring math notation in basis functions docstring.
  - Remove requirements.txt file.
  - Extensive code refactoring, including type hint improvements, docstring enhancements, removal of unused code, and other behind-the-scenes changes to support new features.
  - Add model_type in basis function base fit and predict method.
  - Change variable name from `combinations` to `combination_list` to avoid any issue with itertools `combination` method in case I want to use it in the future.
  - Remove requirements.txt file.


## v0.4.0

### CONTRIBUTORS

- wilsonrljr

### CHANGES

This update introduces several major features and changes, including some breaking changes. There is a guide to help you update your code to the new version. Depending on your model definition, you might not need to change anything. I decided to go directly to version v0.4.0 instead of providing incremental updates (0.3.5, 0.3.6, etc.) because the breaking changes are easy to fix and the new features are highly beneficial. This release provides crucial groundwork for the future development of SysIdentPy, making easier to add new features and improve the code, setting the stage for a robust and feature-complete 1.0.0 release in the feature.


- **New Features:**
  - **MAJOR**: NonNegative Least Squares algorithm for parameter estimation.
  - **MAJOR**: Bounded Variables Least Squares algorithm for parameter estimation.
  - **MAJOR**: Least Squares Minimal Residual algorithm for parameter estimation.
  - **MAJOR**: Error Reduction Ratio algorithm enhancement for FROLS model structure selection. Users can now set an `err_tol` value to stop the algorithm when the sum of the ERR values reaches this threshold, offering a faster alternative to Information Criteria algorithms. A new example is available in the documentation.
  - **MAJOR**: New Bernstein basis function available, allowing users to choose between Polynomial, Fourier, and Bernstein.
  - **MAJOR**: v0.1 of the companion book "Nonlinear System Identification: Theory and Practice With SysIdentPy." This open-source book serves as robust documentation for the SysIdentPy package and a friendly introduction to Nonlinear System Identification and Timeseries Forecasting. There are case studies in the book that were not included in the documentation at the time of the update release. The book will always feature more in-depth studies and will be updated regularly with additional case studies.

- **Documentation:**
  - All examples updated to reflect changes in v0.4.0.
  - Added guide on defining a custom parameter estimation method and integrating it with SysIdentPy.
  - Documentation moved to the `gh-pages` branch.
  - Defined a GitHub Action to automatically build the docs when changes are pushed to the main branch.
  - Removal of unused code in general

- **Datasets:**
  - Datasets are now available in a separate repository.

- **API Changes:**
  - **BREAKING CHANGE**: Parameter estimation method must now be imported and passed to the model definition, replacing the previous string method. For example, use `from sysidentpy.parameter_estimation import LeastSquares` instead of `"least_squares"`. This change enhances code flexibility, organization, readability, and facilitates easier integration of custom methods. A specific doc page is available to guide migration from v0.3.4 to v0.4.0.
  - **BREAKING CHANGE**: The `fit` method in MetaMSS now requires only `X` and `y` values, omitting the need to pass `fit(X=, y=, X_test=, y_test=)`.
  - Introduced `test_size` hyperparameter to set the proportion of training data used in the fitting process.
  - Added support for Python 3.12.
  - Extensive code refactoring, including type hint improvements, docstring enhancements, removal of unused code, and other behind-the-scenes changes to support new features.

## v0.3.4

### CONTRIBUTORS

- wilsonrljr
- dj-gauthier
- mtsousa

### CHANGES

- **New Features:**
  - **MAJOR**: Ridge Regression Parameter Estimation:
    - Introducing Ridge algorithm for model parameter estimation (Issue #104). Set `estimator="ridge_regression"` and control regularization with the `alpha` parameter. Special thanks to @dj-gauthier and @mtsousa for their contribution. Users are encouraged to visit https://www.researchgate.net/publication/380429918_Controlling_chaos_using_edge_computing_hardware to explore how @dj-gauthier used SysIdentPy in his research.

- **API Changes:**
  - Improved `plotting.py` code with type hints and new options for plotting results.
  - Refactored methods to resolve future warnings from numpy.
  - Code refactoring following PEP8 guidelines.
  - Set "default" as the default style for plotting to avoid errors in new versions of matplotlib.

- **Datasets:**
  - Added `buck_id.csv` and `buck_valid.csv` datasets to the SysIdentPy repository.

- **Documentation:**
  - Add NFIR example (Issue #103). The notebook show how to build models without past output regressors (using only input regressors).
  - Enhanced usage example for MetaMSS.
  - Continued adding type hints to methods.
  - Improved docstrings throughout the codebase.
  - Minor additions and grammar fixes in documentation.
  - @dj-gauthier provided valuable suggestions for enhancing the documentation, which are currently undergoing refinement and will soon be accessible.

- **Development Tools:**
  - Added pre-commit hooks to the repository.
  - Enhanced `pyproject.toml` to assist contributors in setting up their own environment.

## v0.3.3

### CONTRIBUTORS

- wilsonrljr
- GabrielBuenoLeandro
- samirmartins

### CHANGES

- The update **v0.3.3**  has been released with additional features, API changes and fixes.

- MAJOR: Multiobjective Framework: Affine Information Least Squares Algorithm (AILS)
    - Now you can use AILS to estimate parameters of NARMAX models (and variants) using a multiobjective approach.
    - AILS can be accessed using `from sysidentpy.multiobjective_parameter_estimation import AILS`
    - See the docs for a more in depth explanation of how to use AILS.
    - This feature is related to Issue #101. This work is the result of an undergraduate research conducted by Gabriel Bueno Leandro under the supervision of Samir Milani Martins and Wilson Rocha Lacerda Junior.
    - Several new methods were implemented to get the new feature and you can check all of it in sysidentpy -> multiobjective_parameter_estimation.

- API Change: `regressor_code` variable was renamed as `enconding` to avoid using the same name as the method in `narmax_tool` `regressor_code` method.

- DATASET: Added buck_id.csv and buck_valid.csv dataset to SysIdentPy repository.

- DOC: Add a Multiobjetive Parameter Optimization Notebook showing how to use the new AILS method

- DOC: Minor additions and grammar fixes.

## v0.3.2

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- The update **v0.3.2**  has been released with API changes and fixes.

- Major:
    - Added Akaike Information Criteria corrected in FROLS. Now the user can use aicc as the information criteria to select the model order when using FROLS algorithm.

- FIX: Issue #114. Replace yhat with y in root relative squared error. Thanks @miroder

- TESTS: Minor changes in tests by removing unnecessary data load.

- Remove unused code and comments.

- Docs: Minor changes in notebooks. Added AICc method in the information criteria example.

## v0.3.1

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- The update **v0.3.1**  has been released with API changes and fixes.

- API Change:
    - MetaMSS was returning the max lag of the final model instead of the maximum lag related to the xlag and ylag. This is not wrong (its related to the issue #55), but this change will be made for all methods at the same time. In this respect, I'm reverted this to return the maximum lag of the xlag and ylag.

- API Change: Added build_matrix method in BaseMSS. This change improved overall code readability by rewriting if/elif/else clauses in every model structure selection algorithm.

- API Change: Added bic, aic, fpe, and lilc methods in FROLS. Now the method is selected by using a predefined dictionary with the available options. This change improved overall code readability by rewriting if/elif/else clauses in the FROLS algorithm.

- TESTS: Added tests for Neural NARX class. The issue with pytorch was fixed and now we have the tests for every model class.

- Remove unused code and comments.


## v0.3.0

### CONTRIBUTORS

- wilsonrljr
- gamcorn
- Gabo-Tor

### CHANGES

- The update **v0.3.0**  has been released with additional features, API changes and fixes.

- MAJOR: Estimators support in AOLS
    - Now you can use any SysIdentPy estimator in AOLS model structure selection.

- API Change:
    - Refactored base class for model structure selection. A refactored base class for model structure selection has been introduced in SysIdentPy. This update aims to enhance the system identification process by preparing the package for new features that are currently in development, like multiobjective parameter estimation, new basis functions and more.

    Several methods within the base class have undergone significant restructuring to improve their functionality and optimize their performance. This reorganization will facilitate the incorporation of advanced model selection techniques in the future, which will enable users to obtain dynamic models with robust dynamic and static performance.
    - Avoid unnecessary inheritance in every MSS method and improve the readability with better structured classes.
    - Rewritten methods to avoid code duplication.
    - Improve overall code readability by rewriting if/elif/else clauses.

- Breaking Change: `X_train` and `y_train` were replaced respectively by `X` and `y` in `fit` method in MetaMSS model structure selection algorithm.  `X_test` and `y_test` were replaced by `X` and `y` in `predict` method in MetaMSS.

- API Change: Added BaseBasisFunction class, an abstract base class for implementing basis functions.

- Enhancement: Added support for python 3.11.

- Future Deprecation Warning: The user will have to define the estimator and pass it to every model structure selection algorithm instead of using a string to define the Estimator. Currently the estimator is defined like "estimator='least_squares'". In version 0.4.0 the definition will be like "estimator=LeastSquares()"

- FIX: Issue #96. Fix issue with numpy 1.24.* version. Thanks for the contribution @gamcorn.

- FIX: Issue #91. Fix r2_score metric issue with 2 dimensional arrays.

- FIX: Issue #90.

- FIX: Issue #88 .Fix one step ahead prediction error in SimulateNARMAX class (thanks for pointing out, Lalith).

- FIX: Fix error in selecting the correct regressors in AOLS.

- Fix: Fix n step ahead prediction method not returning all values of the defined steps-ahead value when passing only the initial condition.

- FIX: Fix Visible Deprecation Warning raised in get_max_lag method.

- FIX: Fix deprecation warning in Extended Least Squares Example

- DATASET: Added air passengers dataset to SysIdentPy repository.

- DATASET: Added San Francisco Hospital Load dataset to SysIdentPy repository.

- DATASET: Added San Francisco PV GHI dataset to SysIdentPy repository.

- DOC: Improved documentation in Setting Specif Lags page. Now we bring an example of how to set specific lags for MISO models.

- DOC: Minor additions and grammar fixes.

- DOC: Improve image visualization using mkdocs-glightbox.

- Update dev packages versions

## v0.2.1

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- The update **v0.2.1**  has been released with additional feature, minor API changes and fixes.

- MAJOR: Neural NARX now support CUDA
    - Now the user can build Neural NARX models with CUDA support. Just add `device='cuda'` to use the GPU benefits.
    - Updated docs to show how to use the new feature.


- MAJOR: New documentation website
    - The documentation is now entirely based on Markdown (no rst anymore).
    - We use MkDocs and Material for MkDocs theme now.
    - Dark theme option.
    - The Contribute page have more details to help those who wants to contribute with SysIdentPy.
    - New sections (e.g., Blog, Sponsors, etc.)
    - Many improvements under the hood.

- MAJOR: Github Sponsor
    - Now you can support SysIdentPy by becoming a Sponsor! Details: https://github.com/sponsors/wilsonrljr

- Tests:
    - Now there are test for almost every function.
    - Neural NARX tests are raising numpy issues. It'll be fixed til next update.

- FIX: NFIR models in General Estimators
    - Fix support for NFIR models using sklearn estimators.

- The setup is now handled by the pyproject.toml file.

- Remove unused code.

- Fix docstring variables.

- Fix code format issues.

- Fix minor grammatical and spelling mistakes.

- Fix issues related to html on Jupyter notebooks examples on documentation.

- Updated Readme.


## v0.2.0

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- The update **v0.2.0**  has been released with additional feature, minor API changes and fixes.

- MAJOR: Many new features for General Estimators
    - Now the user can build General NARX models with Fourier basis function.
    - The user can choose which basis they want by importing it from sysidentpy.basis_function. Check the notebooks with examples of how to use it.
    - Now it is possible to build General NAR models. The user just need to pass model_type="NAR" to build NAR models.
    - Now it is possible to build General NFIR models. The user just need to pass model_type="NFIR" to build NAR models.
    - Now it is possible to run n-steps ahead prediction using General Estimators. Until now only infinity-steps ahead were allowed. Now the users can set any steps they want.
    - Polynomial and Fourier are supported for now. New basis functions will be added in next releases.
    - No need to pass the number of inputs anymore.
    - Improved docstring.
    - Fixed minor grammatical and spelling mistakes.
    - many under the hood changes.

- MAJOR: Many new features for NARX Neural Network
    - Now the user can build Neural NARX models with Fourier basis function.
    - The user can choose which basis they want by importing it from sysidentpy.basis_function. Check the notebooks with examples of how to use it.
    - Now it is possible to build Neural NAR models. The user just need to pass model_type="NAR" to build NAR models.
    - Now it is possible to build Neural NFIR models. The user just need to pass model_type="NFIR" to build NAR models.
    - Now it is possible to run n-steps ahead prediction using Neural NARX. Until now only infinity-steps ahead were allowed. Now the users can set any steps they want.
    - Polynomial and Fourier are supported for now. New basis functions will be added in next releases.
    - No need to pass the number of inputs anymore.
    - Improved docstring.
    - Fixed minor grammatical and spelling mistakes.
    - many under the hood changes.

- Major: Support for old methods removed.
    - Now the old sysidentpy.PolynomialNarmax is not available anymore. All the old features are included in the new API with a lot of new features and performance improvements.

- API Change (new): sysidentpy.general_estimators.ModelPrediction
    - ModelPrediction class was adapted to support General Estimators as a stand-alone class.
    - predict: base method for prediction. Support infinity_steps ahead, one-step ahead and n-steps ahead prediction and any basis function.
    - _one_step_ahead_prediction: Perform the 1-step-ahead prediction for any basis function.
    - _n_step_ahead_prediction: Perform the n-step-ahead prediction for polynomial basis.
    - _model_prediction: Perform the infinity-step-ahead prediction for polynomial basis.
    - _narmax_predict: wrapper for NARMAX and NAR models.
    - _nfir_predict: wrapper for NFIR models.
    - _basis_function_predict: Perform the infinity-step-ahead prediction for basis functions other than polynomial.
    - basis_function_n_step_prediction: Perform the n-step-ahead prediction for basis functions other than polynomial.

- API Change (new): sysidentpy.neural_network.ModelPrediction
    - ModelPrediction class was adapted to support Neural NARX as a stand-alone class.
    - predict: base method for prediction. Support infinity_steps ahead, one-step ahead and n-steps ahead prediction and any basis function.
    - _one_step_ahead_prediction: Perform the 1-step-ahead prediction for any basis function.
    - _n_step_ahead_prediction: Perform the n-step-ahead prediction for polynomial basis.
    - _model_prediction: Perform the infinity-step-ahead prediction for polynomial basis.
    - _narmax_predict: wrapper for NARMAX and NAR models.
    - _nfir_predict: wrapper for NFIR models.
    - _basis_function_predict: Perform the infinity-step-ahead prediction for basis functions other than polynomial.
    - basis_function_n_step_prediction: Perform the n-step-ahead prediction for basis functions other than polynomial.

- API Change: Fit method for Neural NARX revamped.
    - No need to convert the data to tensor before calling Fit method anymore.

API Change: Keyword and positional arguments
    - Now users have to provide parameters with their names, as keyword arguments, instead of positional arguments. This is valid for every model class now.

- API Change (new): sysidentpy.utils.narmax_tools
    - New functions to help user getting useful information to build model. Now we have the regressor_code helper function to help to build neural NARX models.

- DOC: Improved Basic Steps notebook with new details about the prediction function.
- DOC: NARX Neural Network notebook was updated following the new api and showing new features.
- DOC: General Estimators notebook was updated following the new api and showing new features.
- DOC: Fixed minor grammatical and spelling mistakes, including Issues #77 and #78.
- DOC: Fix issues related to html on Jupyter notebooks examples on documentation.


## v0.1.9

### CONTRIBUTORS

- wilsonrljr
- samirmartins

### CHANGES

- The update **v0.1.9**  has been released with additional feature, minor API changes and fixes of the new features added in v0.1.7.

- MAJOR: Entropic Regression Algorithm
    - Added the new class ER to build NARX models using the Entropic Regression algorithm.
    - Only the Mutual Information KNN is implemented in this version and it may take too long to run on a high number of regressor, so the user should be careful regarding the number of candidates to put in the model.

- API: save_load
    - Added a function to save and load models from file.

- API: Added tests for python 3.9

- Fix : Change condition for n_info_values in FROLS. Now the value defined by the user is compared against X matrix shape instead of regressor space shape. This fix the Fourier basis function usage with more the 15 regressors in FROLS.

- DOC: Save and Load models
    - Added a notebook showing how to use the save_load method.

- DOC: Entropic Regression example
    - Added notebook with a simple example of how to use AOLS

- DOC: Fourier Basis Function Example
    - Added notebook with a simple example of how to use Fourier Basis Function

- DOC: PV forecasting benchmark
    - FIX AOLS prediction. The example was using the meta_mss model in prediction, so the results for AOLS were wrong.

- DOC: Fixed minor grammatical and spelling mistakes.

- DOC: Fix issues related to html on Jupyter notebooks examples on documentation.


## v0.1.8

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- The update **v0.1.8**  has been released with additional feature, minor API changes and fixes of the new features added in v0.1.7.

- MAJOR: Ensemble Basis Functions
    - Now you can use different basis function together. For now we allow to use Fourier combined with Polynomial of different degrees.

- API change: Add "ensemble" parameter in basis function to combine the features of different basis function.

- Fix: N-steps ahead prediction for model_type="NAR" is working properly now with different forecast horizon.

- DOC: Air passenger benchmark
    - Remove unused code.
    - Use default hyperparameter in SysIdentPy models.

- DOC: Load forecasting benchmark
    - Remove unused code.
    - Use default hyperparameter in SysIdentPy models.

- DOC: PV forecasting benchmark
    - Remove unused code.
    - Use default hyperparameter in SysIdentPy models.


## v0.1.7

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- The update **v0.1.7**  has been released with major changes and additional features. There are several API modifications and you will need to change your code to have the new (and upcoming) features. All modifications are meant to make future expansion easier.

- On the user's side, the changes are not that disruptive, but in the background there are many changes that allowed the inclusion of new features and bug fixes that would be complex to solve without the changes. Check the `documentation page <http://sysidentpy.org/notebooks.html>`__

- Many classes were basically rebuild it from scratch, so I suggest to look at the new examples of how to use the new version.

- I will present the main updates below in order to highlight features and usability and then all API changes will be reported.

- MAJOR: NARX models with Fourier basis function `Issue63 <https://github.com/wilsonrljr/sysidentpy/issues/63>`__, `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/64>`__
    - The user can choose which basis they want by importing it from sysidentpy.basis_function. Check the notebooks with examples of how to use it.
    - Polynomial and Fourier are supported for now. New basis functions will be added in next releases.

- MAJOR: NAR models `Issue58 <https://github.com/wilsonrljr/sysidentpy/issues/58>`__
    - It was already possible to build Polynomial NAR models, but with some hacks. Now the user just need to pass model_type="NAR" to build NAR models.
    - The user doesn't need to pass a vector of zeros as input anymore.
    - Works for any model structure selection algorithm (FROLS, AOLS, MetaMSS)

- Major: NFIR models `Issue59 <https://github.com/wilsonrljr/sysidentpy/issues/59>`__
    - NFIR models are models where the output depends only on past inputs. It was already possible to build Polynomial NFIR models, but with a lot of code on the user's side (much more than NAR, btw). Now the user just need to pass model_type="NFIR" to build NFIR models.
    - Works for any model structure selection algorithm (FROLS, AOLS, MetaMSS)

- Major: Select the order for the residues lags to use in Extended Least Squares - elag
    - The user can select the maximum lag of the residues to be used in the Extended Least Squares algorithm. In previous versions sysidentpy used a predefined subset of residual lags.
    - The degree of the lags follows the degree of the basis function

- Major: Residual analysis methods `Issue60 <https://github.com/wilsonrljr/sysidentpy/issues/60>`__
    - There are now specific functions to calculate the autocorrelation of the residuals and cross-correlation for the analysis of the residuals. In previous versions the calculation was limited to just two inputs, for example, limiting user usability.

- Major: Plotting methods `Issue61 <https://github.com/wilsonrljr/sysidentpy/issues/61>`__
    - The plotting functions are now separated from the models objects, so there are more flexibility regarding what to plot.
    - Residual plots were separated from the forecast plot

- API Change: sysidentpy.polynomial_basis.PolynomialNarmax is deprecated. Use sysidentpy.model_structure_selection.FROLS instead. `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/62>`__
    - Now the user doesn't need to pass the number of inputs as a parameter.
    - Added the elag parameter for unbiased_estimator. Now the user can define the number of lags of the residues for parameter estimation using the Extended Least Squares algorithm.
    - model_type parameter: now the user can select the model type to be built. The options are "NARMAX", "NAR" and "NFIR". "NARMAX" is the default. If you want to build a NAR model without any "hack", just set model_type="NAR". The same for "NFIR" models.

- API Change: sysidentpy.polynomial_basis.MetaMSS is deprecated. Use sysidentpy.model_structure_selection.MetaMSS instead. `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/64>`__
    - Now the user doesn't need to pass the number of inputs as a parameter.
    - Added the elag parameter for unbiased_estimator. Now the user can define the number of lags of the residues for parameter estimation using the Extended Least Squares algorithm.

- API Change: sysidentpy.polynomial_basis.AOLS is deprecated. Use sysidentpy.model_structure_selection.AOLS instead. `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/64>`__

- API Change: sysidentpy.polynomial_basis.SimulatePolynomialNarmax is deprecated. Use sysidentpy.simulation.SimulateNARMAX instead.

- API Change: Introducing sysidentpy.basis_function. Because NARMAX models can be built on different basis function, a new module is added to make easier to implement new basis functions in future updates `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/64>`__.
    - Each basis function class must have a fit and predict method to be used in training and prediction respectively.

- API Change: unbiased_estimator method moved to Estimators class.
    - added elag option
    - change the build_information_matrix method to build_output_matrix

- API Change (new): sysidentpy.narmax_base
    - This is the new base for building NARMAX models. The classes have been rewritten to make it easier to expand functionality.

- API Change (new): sysidentpy.narmax_base.GenerateRegressors
    - create_narmax_code: Creates the base coding that allows representation for the NARMAX, NAR, and NFIR models.
    - regressor_space: Creates the encoding representation for the NARMAX, NAR, and NFIR models.

- API Change (new): sysidentpy.narmax_base.ModelInformation
    - _get_index_from_regressor_code: Get the index of the model code representation in regressor space.
    - _list_output_regressor_code: Create a flattened array of output regressors.
    - _list_input_regressor_code: Create a flattened array of input regressors.
    - _get_lag_from_regressor_code: Get the maximum lag from array of regressors.
    - _get_max_lag_from_model_code: the name says it all.
    - _get_max_lag: Get the maximum lag from ylag and xlag.

- API Change (new): sysidentpy.narmax_base.InformationMatrix
    - _create_lagged_X: Create a lagged matrix of inputs without combinations.
    - _create_lagged_y: Create a lagged matrix of the output without combinations.
    - build_output_matrix: Build the information matrix of output values.
    - build_input_matrix: Build the information matrix of input values.
    - build_input_output_matrix: Build the information matrix of input and output values.

- API Change (new): sysidentpy.narmax_base.ModelPrediction
    - predict: base method for prediction. Support infinity_steps ahead, one-step ahead and n-steps ahead prediction and any basis function.
    - _one_step_ahead_prediction: Perform the 1-step-ahead prediction for any basis function.
    - _n_step_ahead_prediction: Perform the n-step-ahead prediction for polynomial basis.
    - _model_prediction: Perform the infinity-step-ahead prediction for polynomial basis.
    - _narmax_predict: wrapper for NARMAX and NAR models.
    - _nfir_predict: wrapper for NFIR models.
    - _basis_function_predict: Perform the infinity-step-ahead prediction for basis functions other than polynomial.
    - basis_function_n_step_prediction: Perform the n-step-ahead prediction for basis functions other than polynomial.

- API Change (new): sysidentpy.model_structure_selection.FROLS `Issue62 <https://github.com/wilsonrljr/sysidentpy/issues/62>`__, `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/64>`__
    - Based on the old sysidentpy.polynomial_basis.PolynomialNARMAX. The class has been rebuilt with new functions and optimized code.
    - Enforcing keyword-only arguments. This is an effort to promote clear and non-ambiguous use of the library.
    - Add support for new basis functions.
    - The user can choose the residual lags.
    - No need to pass the number of inputs anymore.
    - Improved docstring.
    - Fixed minor grammatical and spelling mistakes.
    - New prediction method.
    - many under the hood changes.

- API Change (new): sysidentpy.model_structure_selection.MetaMSS `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/64>`__
    - Based on the old sysidentpy.polynomial_basis.MetaMSS. The class has been rebuilt with new functions and optimized code.
    - Enforcing keyword-only arguments. This is an effort to promote clear and non-ambiguous use of the library.
    - The user can choose the residual lags.
    - Extended Least Squares support.
    - Add support for new basis functions.
    - No need to pass the number of inputs anymore.
    - Improved docstring.
    - Fixed minor grammatical and spelling mistakes.
    - New prediction method.
    - many under the hood changes.

- API Change (new): sysidentpy.model_structure_selection.AOLS `Issue64 <https://github.com/wilsonrljr/sysidentpy/issues/64>`__
    - Based on the old sysidentpy.polynomial_basis.AOLS. The class has been rebuilt with new functions and optimized code.
    - Enforcing keyword-only arguments. This is an effort to promote clear and non-ambiguous use of the library.
    - Add support for new basis functions.
    - No need to pass the number of inputs anymore.
    - Improved docstring.
    - Change "l" parameter to "L".
    - Fixed minor grammatical and spelling mistakes.
    - New prediction method.
    - many under the hood changes.

- API Change (new): sysidentpy.simulation.SimulateNARMAX
    - Based on the old sysidentpy.polynomial_basis.SimulatePolynomialNarmax. The class has been rebuilt with new functions and optimized code.
    - Fix the Extended Least Squares support.
    - Fix n-steps ahead prediction and 1-step ahead prediction.
    - Enforcing keyword-only arguments. This is an effort to promote clear and non-ambiguous use of the library.
    - The user can choose the residual lags.
    - Improved docstring.
    - Fixed minor grammatical and spelling mistakes.
    - New prediction method.
    - Do not inherit from the structure selection algorithm anymore, only from narmax_base. Avoid circular import and other issues.
    - many under the hood changes.

- API Change (new): sysidentpy.residues
    - compute_residues_autocorrelation: the name says it all.
    - calculate_residues: get the residues from y and yhat.
    - get_unnormalized_e_acf: compute the unnormalized autocorrelation of the residues.
    - compute_cross_correlation: compute cross correlation between two signals.
    - _input_ccf
    - _normalized_correlation: compute the normalized correlation between two signals.

- API Change (new): sysidentpy.utils.plotting
    - plot_results: plot the forecast
    - plot_residues_correlation: the name says it all.

- API Change (new): sysidentpy.utils.display_results
    - results: return the model regressors, estimated parameter and ERR index of the fitted model in a table.

- DOC: Air passenger benchmark `Issue65 <https://github.com/wilsonrljr/sysidentpy/issues/65>`__
    - Added notebook with Air passenger forecasting benchmark.
    - We compare SysIdentPy against prophet, neuralprophet, autoarima, tbats and many more.

- DOC: Load forecasting benchmark `Issue65 <https://github.com/wilsonrljr/sysidentpy/issues/65>`__
    - Added notebook with load forecasting benchmark.

- DOC: PV forecasting benchmark `Issue65 <https://github.com/wilsonrljr/sysidentpy/issues/65>`__
    - Added notebook with PV forecasting benchmark.

- DOC: Presenting main functionality
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Multiple Inputs usage
    - Example rewritten following the new api
    - Fixed minor grammatical and spelling mistakes.

- DOC: Information Criteria - Examples
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Important notes and examples of how to use Extended Least Squares
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Setting specific lags
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Parameter Estimation
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Using the Meta-Model Structure Selection (MetaMSS) algorithm for building Polynomial NARX models
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Using the Accelerated Orthogonal Least-Squares algorithm for building Polynomial NARX models
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Example: F-16 Ground Vibration Test benchmark
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Building NARX Neural Network using Sysidentpy
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Building NARX models using general estimators
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Simulate a Predefined Model
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: System Identification Using Adaptive Filters
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Identification of an electromechanical system
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Example: N-steps-ahead prediction - F-16 Ground Vibration Test benchmark
    - Example rewritten following the new api.
    - Fixed minor grammatical and spelling mistakes.

- DOC: Introduction to NARMAX models
    - Fixed grammatical and spelling mistakes.



## v0.1.6

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- MAJOR: Meta-Model Structure Selection Algorithm (Meta-MSS).
    - A new method for build NARMAX models based on metaheuristics. The algorithm uses a Binary hybrid Particle Swarm Optimization and Gravitational Search Algorithm with a new cost function to build parsimonious models.
    - New class for the BPSOGSA algorithm. New algorithms can be adapted in the Meta-MSS framework.
	- Future updates will add NARX models for classification and multiobjective model structure selection.

- MAJOR: Accelerated Orthogonal Least-Squares algorithm.
    - Added the new class AOLS to build NARX models using the Accelerated Orthogonal Least-Squares algorithm.
    - At the best of my knowledge, this is the first time this algorithm is used in the NARMAX framework. The tests I've made are promising, but use it with caution until the results are formalized into a research paper.

- Added notebook with a simple example of how to use MetaMSS and a simple model comparison of the Electromechanical system.

- Added notebook with a simple example of how to use AOLS

- Added ModelInformation class. This class have methods to return model information such as max_lag of a model code.
    - added _list_output_regressor_code
    - added _list_input_regressor_code
    - added _get_lag_from_regressor_code
    - added _get_max_lag_from_model_code

- Minor performance improvement: added the argument "predefined_regressors" in build_information_matrix function on base.py to improve the performance of the Simulation method.

- Pytorch is now an optional dependency. Use pip install sysidentpy['full']

- Fix code format issues.

- Fixed minor grammatical and spelling mistakes.

- Fix issues related to html on Jupyter notebooks examples on documentation.

- Updated Readme with examples of how to use.

- Improved descriptions and comments in methods.

- metaheuristics.bpsogsa (detailed description on code docstring)
    - added evaluate_objective_function
    - added optimize
    - added generate_random_population
    - added mass_calculation
    - added calculate_gravitational_constant
    - added calculate_acceleration
    - added update_velocity_position

- FIX issue #52


## v0.1.5

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- MAJOR: n-steps-ahead prediction.
    - Now you can define the numbers of steps ahead in the predict function.
	- Only for Polynomial models for now. Next update will bring this functionality to Neural NARX and General Estimators.

- MAJOR: Simulating predefined models.
    - Added the new class SimulatePolynomialNarmax to handle the simulation of known model structures.
    - Now you can simulate predefined models by just passing the model structure codification. Check the notebook examples.

- Added 4 new notebooks in the example section.

- Added iterative notebooks. Now you can run the notebooks in Jupyter notebook section of the documentation in Colab.

- Fix code format issues.

- Added new tests for SimulatePolynomialNarmax and generate_data.

- Started changes related to numpy 1.19.4 update. There are still some Deprecation warnings that will be fixed in next update.

- Fix issues related to html on Jupyter notebooks examples on documentation.

- Updated Readme with examples of how to use.


## v0.1.4

### CONTRIBUTORS

- wilsonrljr

### CHANGES

- MAJOR: Introducing NARX Neural Network in SysIdentPy.
    - Now you can build NARX Neural Network on SysIdentPy.
    - This feature is built on top of Pytorch. See the docs for more details and examples of how to use.

- MAJOR: Introducing general estimators in SysIdentPy.
    - Now you are able to use any estimator that have Fit/Predict methods (estimators from Sklearn and Catboost, for example) and build NARX models based on those estimators.
    - We use the core functions of SysIdentPy and keep the Fit/Predict approach from those estimators to keep the process easy to use.
    - More estimators are coming soon like XGboost.

- Added notebooks to show how to build NARX neural Network.

- Added notebooks to show how to build NARX models using general estimators.

- Changed the default parameters of the plot_results function.

- NOTE: We will keeping improving the Polynomial NARX models (new model structure selection algorithms and multiobjective identification
is on our roadmap). These recent modifications will allow us to introduce new NARX models like PWARX models very soon.

- New template for the documentation site.

- Fix issues related to html on Jupyter notebooks examples on documentation.

- Updated Readme with examples of how to use.

## v0.1.3

### CONTRIBUTORS

- wilsonrljr
- renard162

### CHANGES

- Fixed a bug concerning the xlag and ylag in multiple input scenarios.
- Refactored predict function. Improved performance up to 87% depending on the number of regressors.
- You can set lags with different size for each input.
- Added a new function to get the max value of xlag and ylag. Work with int, list, nested lists.
- Fixed tests for information criteria.
- Added SysIdentPy logo.
- Refactored code of all classes following PEP 8 guidelines to improve readability.
- Added Citation information on Readme.
- Changes on information Criteria tests.
- Added workflow to run the tests when merge branch into master.
- Added new site domain.
- Updated docs.
