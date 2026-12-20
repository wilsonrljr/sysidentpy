# Multiobjective Error Reduction Ratio - An Overview

Example created by Samir Angelo Milani Martins

> **Looking for more details on NARMAX models?**
> For comprehensive information on models, methods, and a wide range of examples and benchmarks implemented in SysIdentPy, check out our book:
> [*Nonlinear System Identification and Forecasting: Theory and Practice With SysIdentPy*](https://sysidentpy.org/book/0%20-%20Preface/)
>
> This book provides in-depth guidance to support your work with SysIdentPy.

Can a static curve help us select the terms of a dynamic model? In this example, we use the Multiobjective Error Reduction Ratio (MERR) to identify a buck converter and two simulated systems.

## How does MERR use the static curve?

To reproduce the buck converter example in Martins (2012), we pair each dynamic sample $(u_d(k), y_d(k))$ with a point $(u_s(k), y_s(k))$ on the static curve. We use the same number of samples in both data sets. Changing the order of the static points changes the pairs and can affect which terms MERR selects.

Let $w_d$ and $w_s$ be the nonnegative weights assigned to the dynamic and static data, respectively, with $w_d + w_s = 1$. We first combine the signals.

$$
u_m(k) = w_d u_d(k) + w_s u_s(k)
$$

$$
y_m(k) = w_d y_d(k) + w_s y_s(k)
$$

We then build the matrix of candidate regressors,

$$
\Psi_m = \Phi(u_m, y_m),
$$

where $\Phi$ forms the lagged inputs and outputs and applies the polynomial basis. For example, the column for $u(k-1)^2$ contains $[w_d u_d(k-1) + w_s u_s(k-1)]^2$. This is why the order of the two steps matters for nonlinear terms.

MERR uses the error reduction ratio (ERR) to select terms from $\Psi_m$ using $y_m$ as the target. We then estimate the coefficients of the selected terms using only the dynamic data.

## Reference

MARTINS, Samir Angelo Milani. **Application of multi-objective optimization to polynomial NARMAX model structure detection** [Title translated from Portuguese]. 2012. Master's thesis (Electrical Engineering) – Federal University of São João del-Rei, São João del-Rei, 2012. Available at: [PDF](https://www.ufsj.edu.br/portal2-repositorio/File/ppgel/018-2012-03-09-DissertacaoSamir.pdf). Accessed on: 15 Dec. 2026.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sysidentpy.basis_function import Polynomial
from sysidentpy.metrics import root_relative_squared_error as rrse
from sysidentpy.model_analysis import find_equilibria
from sysidentpy.model_structure_selection import FROLS, MERR
from sysidentpy.multiobjective_parameter_estimation import AILS
from sysidentpy.parameter_estimation import LeastSquares
from sysidentpy.utils.display_results import results
```

```python
common = dict(
    ylag=2, xlag=2, basis_function=Polynomial(degree=2), estimator=LeastSquares()
)
```

## Use case: Buck converter

```python
url = "https://raw.githubusercontent.com/wilsonrljr/sysidentpy-data/refs/heads/main/datasets/buck"

train = pd.read_csv(f"{url}/buck_id.csv").iloc[::12]
valid = pd.read_csv(f"{url}/buck_valid.csv").iloc[::12]
X, y = train[["input"]].values, train[["y"]].values
Xv, yv = valid[["input"]].values, valid[["y"]].values
U = np.linspace(0, 10, len(X))[:, None]
Y = 32 - 8 * U

fig, axes = plt.subplots(1, 3, figsize=(12, 3), layout="constrained")
for ax, col in zip(axes, ["input", "y"]):
    ax.plot(train.sampling_time, train[col], label="Identification")
    ax.plot(valid.sampling_time, valid[col], label="Validation")
    ax.set(xlabel="Time (s)", ylabel=col)
axes[0].legend()
axes[2].plot(U, Y)
axes[2].set(xlabel="Static input (V)", ylabel="Static output (V)")
plt.show()
```

![Buck converter identification and validation data and the reference static curve.](https://github.com/wilsonrljr/sysidentpy-data/blob/d796f1fbb0148f08fc993e94736e2b02f1ed39a5/book/assets/merr-01.png?raw=true)

## Model structure and parameters

We use nine terms for each model and vary the dynamic weight $w_d$. The static weight is $1-w_d$. To reproduce the buck example in Martins (2012), we set `include_initial_samples=True`. This keeps the first two rows with zero-padded lags when fitting the coefficients. The selection step still starts at the third sample.

```python
weights = [0.35, 0.7, 0.9, 1.0]
models = {}
for w in weights:
    models[w] = MERR(
        weights=(w, 1 - w), order_selection=False, n_terms=9, **common
    ).fit(X=X, y=y, X_static=U, y_static=Y, include_initial_samples=True)
tables = {
    w: pd.DataFrame(
        results(m.final_model, m.theta, 100 * m.err, 9),
        columns=["Regressor", "Parameter", "MERR (%)"],
    )
    for w, m in models.items()
}
pd.concat(tables, axis=1).rename_axis("Iteration").set_axis(range(1, 10))
```

**Dynamic weight 0.35**

| Iteration | Regressor | Parameter | MERR (%) |
| --- | ---: | ---: | ---: |
| 1 | y(k-1) | 1.6168 | 99.82073697 |
| 2 | y(k-2) | -1.1554 | 0.17474143 |
| 3 | x1(k-1) | -2.1340 | 0.00085652 |
| 4 | 1 | 13.9972 | 0.00160375 |
| 5 | x1(k-2) | -2.8396 | 0.00001024 |
| 6 | y(k-2)^2 | -0.0744 | 0.00000829 |
| 7 | y(k-2)y(k-1) | 0.1519 | 0.00003709 |
| 8 | y(k-1)^2 | -0.0863 | 0.00007627 |
| 9 | x1(k-2)y(k-2) | 0.2078 | 0.00004463 |

**Dynamic weight 0.70**

| Iteration | Regressor | Parameter | MERR (%) |
| --- | ---: | ---: | ---: |
| 1 | y(k-1) | -0.4849 | 99.89977043 |
| 2 | y(k-2) | 0.1546 | 0.06428471 |
| 3 | x1(k-1)^2 | -3.0944 | 0.00133752 |
| 4 | x1(k-2)^2 | 0.3150 | 0.00535831 |
| 5 | x1(k-2)x1(k-1) | 1.2441 | 0.00106122 |
| 6 | 1 | 14.0006 | 0.00080738 |
| 7 | x1(k-1) | -0.7677 | 0.00926699 |
| 8 | x1(k-1)y(k-1) | 0.7952 | 0.00011554 |
| 9 | x1(k-2)y(k-2) | -0.3438 | 0.00032277 |

**Dynamic weight 0.90**

| Iteration | Regressor | Parameter | MERR (%) |
| --- | ---: | ---: | ---: |
| 1 | y(k-1) | -0.0396 | 99.91306937 |
| 2 | y(k-2) | -1.0472 | 0.04293292 |
| 3 | 1 | 14.0005 | 0.00231383 |
| 4 | x1(k-1) | -5.6780 | 0.01790424 |
| 5 | x1(k-2) | 9.3834 | 0.00010369 |
| 6 | x1(k-2)^2 | -2.0313 | 0.00005777 |
| 7 | x1(k-1)y(k-1) | 0.5945 | 0.00106290 |
| 8 | y(k-2)^2 | 0.0152 | 0.00031479 |
| 9 | x1(k-1)^2 | -0.8788 | 0.00029090 |

**Dynamic weight 1.00**

| Iteration | Regressor | Parameter | MERR (%) |
| --- | ---: | ---: | ---: |
| 1 | y(k-1) | -0.6867 | 99.91860151 |
| 2 | y(k-2) | -0.3253 | 0.04046581 |
| 3 | y(k-1)^2 | -0.0081 | 0.00567966 |
| 4 | x1(k-1)^2 | -2.8685 | 0.01410132 |
| 5 | y(k-2)^2 | -0.0404 | 0.00006527 |
| 6 | y(k-2)y(k-1) | 0.0593 | 0.00107340 |
| 7 | 1 | 14.0007 | 0.00021849 |
| 8 | x1(k-1)y(k-1) | 0.6153 | 0.00060479 |
| 9 | x1(k-1) | 3.2458 | 0.00059699 |

### Checking the BIC with a fixed number of terms

How many terms would the Bayesian information criterion (BIC) favor for $w_d=0.70$? We can check this without changing the size of the model. With `order_selection=True` and `n_info_values=11`, MERR computes the BIC for models with one to eleven terms. Setting `n_terms=9` keeps nine terms in the final model.

```python
w = 0.7
bic_model = MERR(
    weights=(w, 1 - w),
    order_selection=True,
    info_criteria="bic",
    n_info_values=11,
    n_terms=9,
    **common,
).fit(X=X, y=y, X_static=U, y_static=Y, include_initial_samples=True)

bic = pd.Series(bic_model.info_values, index=range(1, bic_model.n_info_values + 1))
bic.rename_axis("Terms").to_frame("BIC").round(4)
```

| Terms | BIC |
| ---: | ---: |
| 1 | -153.5726 |
| 2 | -205.6150 |
| 3 | -203.4825 |
| 4 | -213.1774 |
| 5 | -214.2126 |
| 6 | -245.4040 |
| 7 | -242.8868 |
| 8 | -239.9973 |
| 9 | -236.3057 |
| 10 | -231.9549 |
| 11 | -228.0554 |

The lowest BIC occurs at six terms (`bic.idxmin()`). If we leave `n_terms` unset, MERR selects two terms because the BIC first increases from two to three terms. Here we set `n_terms=9`, so we get the same nine regressors and coefficients as `models[0.7]`. The BIC uses the 82 samples with complete lag histories. The two initial samples enter only the final parameter estimation.

## Validation

We compare the free-run predictions on the validation data and check how well the models satisfy the static constraint. For each reference pair $(\bar u, \bar y)$, `AILS.build_static_function_information` evaluates the regressors at that point. The static residual is $\bar y - QR\hat\theta$.

We compute $J_s$ from the sum of squared static residuals and $J_d$ from the sum of squared one-step prediction errors on the identification data. To compare the two costs in the same plot, we scale each one from zero to one across the models.

```python
def evaluate_models(models, train, validation, static, true_model=None):
    X, y = train
    Xv, yv = validation
    U, Y = static
    curves, costs, rows = {}, {}, []
    for label, model in models.items():
        start = model.max_lag
        pred = model.predict(X=Xv, y=yv)
        ails = AILS(final_model=model.final_model)
        QR, _, _ = ails.build_static_function_information(U, Y)
        at_reference = QR @ model.theta
        curves[label] = pred, at_reference

        error = (y - model.predict(X=X, y=y, steps_ahead=1))[start:]
        costs[label] = {"Js": np.sum((Y - at_reference) ** 2), "Jd": np.sum(error**2)}
        row = {"Model": label}
        if true_model is not None:
            recovered = set(true_model).intersection(map(tuple, model.final_model))
            row["Recovered terms"] = f"{len(recovered)}/{len(true_model)}"
        row["Dynamic RRSE"] = rrse(yv[start:], pred[start:])
        row["Static constraint RRSE"] = rrse(Y, at_reference)
        rows.append(row)

    J = pd.DataFrame.from_dict(costs, orient="index")
    J = (J - J.min()) / (J.max() - J.min()).replace(0, 1)
    return pd.DataFrame(rows).set_index("Model"), curves, J
```

For comparison, we fit a nine-term model with FROLS. Both methods use `LeastSquares` here. With $w_d=1$, MERR selects the same regressors as FROLS. The coefficients differ because we kept the initial rows for the buck example. Setting `include_initial_samples=False` gives the same fit as FROLS.

```python
frols = FROLS(order_selection=False, n_terms=9, **common).fit(X=X, y=y)
buck_models = {**models, "FROLS": frols}
scores, curves, costs = evaluate_models(buck_models, (X, y), (Xv, yv), (U, Y))
scores.round(4)
```

| Model | Dynamic RRSE | Static constraint RRSE |
| --- | ---: | ---: |
| 0.35 | 0.4802 | 2.2061 |
| 0.7 | 0.3545 | 5.0912 |
| 0.9 | 0.2935 | 6.6192 |
| 1.0 | 0.3004 | 7.0314 |
| FROLS | 0.1875 | 19.7704 |

FROLS gives the lowest dynamic RRSE in this comparison. The smallest static residual is obtained with $w_d=0.35$. We use all 84 reference points to compute the static cost and show the interval from 0 to 4 V in the plot.

```python
def plot_validation(curves, costs, yv, U, Y):
    _, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    ax_d, ax_s, ax_j = axes
    ax_d.plot(yv[:150], "k", lw=2, label="Reference")
    ax_s.plot(U, Y, "k", lw=2, label="Reference")
    for label, (pred, at_reference) in curves.items():
        ax_d.plot(pred[:150], label=label)
        ax_s.plot(U, at_reference, label=label)
        ax_j.plot(costs.loc[label, "Js"], costs.loc[label, "Jd"], "o", label=label)

    ax_d.set(title="Free run (validation)", xlabel="Sample", ylabel="Output")
    ax_s.set(title="At reference points (QRθ)", xlabel="Input", ylabel="Output")
    ax_j.set(title="Normalized costs", xlabel="Js", ylabel="Jd")
    ax_s.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=len(curves) + 1,
        title="Model ($w_d$ for MERR)",
        frameon=False,
    )
    return axes
```

```python
axes = plot_validation(curves, costs, yv, U, Y)
axes[1].set(xlim=(0, 4), ylim=(-25, 40))
plt.show()
```

![Buck converter free-run predictions, static constraints and normalized costs for MERR and FROLS.](https://github.com/wilsonrljr/sysidentpy-data/blob/d796f1fbb0148f08fc993e94736e2b02f1ed39a5/book/assets/merr-02.png?raw=true)

### Equilibria of the buck converter

At $\bar u=2.4$ V the reference output is $32-8\bar u=12.8$ V. What output does each model predict at equilibrium? We solve $F(\bar y,\bar u)=\bar y$ with `find_equilibria` and keep every real solution.

```python
command = 2.4
reference = 32 - 8 * command
rows = []
for label, model in buck_models.items():
    ails = AILS(final_model=model.final_model)
    QR, _, _ = ails.build_static_function_information([command], [reference])
    equilibria = find_equilibria(model, input_value=command)
    rows.append(
        {
            "Model": label,
            "Reference (V)": reference,
            "QRθ (V)": (QR @ model.theta).item(),
            "Equilibria (V)": equilibria.values.round(4).tolist(),
        }
    )

pd.DataFrame(rows).set_index("Model").round(4)
```

| Model | Reference (V) | QRθ (V) | Equilibria (V) |
| --- | ---: | ---: | ---: |
| 0.35 | 12.8 | 12.9041 | [-17.6977, 13.1866] |
| 0.7 | 12.8 | 12.9520 | [13.4152] |
| 0.9 | 12.8 | 12.9804 | [13.4958, 29.8121] |
| 1.0 | 12.8 | 12.9910 | [13.5646, 35.8712] |
| FROLS | 12.8 | 12.3833 | [11.5415, 23.6688] |

For $w_d=0.70$, evaluating the model at the reference gives 12.9520 V. Solving the equilibrium equation gives 13.4152 V. Some of the other models have two real equilibria at the same input. The static residual alone does not tell us which of these outputs the converter can reach.

## Simulated systems

We now know the terms of the generating model, so we can check how many of them MERR recovers. For each system, we use 1,000 samples for identification and 1,000 for validation. We select the number of terms once with FROLS and AIC, using the number of terms in the generating model as the upper limit.

Here we leave `include_initial_samples=False`. The row with $w_d=1$ gives the same result as FROLS with `LeastSquares`.

```python
sim_weights = [0.35, 0.7, 0.9, 0.95, 0.99, 1.0]
```

### Nonlinear static curve (Martins, 2012, Eq. 5.19)

$$y(k)=0.5y(k-1)+0.8u(k-2)+u(k-1)^2-0.05y(k-2)^2+0.5+e(k).$$

$$\bar y=10\left(\sqrt{0.25+0.2(\bar u^2+0.8\bar u+0.5)}-0.5\right).$$

Gaussian excitation (unit variance) and noise (variance 0.05), with a new realization.

```python
rng = np.random.default_rng(0)
u = rng.normal(size=2000)
e = rng.normal(0, np.sqrt(0.05), len(u))
y_sim = np.zeros_like(u)
for k in range(2, len(u)):
    y_sim[k] = (
        0.5 * y_sim[k - 1]
        + 0.8 * u[k - 2]
        + u[k - 1] ** 2
        - 0.05 * y_sim[k - 2] ** 2
        + 0.5
        + e[k]
    )

U_sim = np.linspace(0, 1, len(u) // 2)[:, None]
Y_sim = 10 * (np.sqrt(0.25 + 0.2 * (U_sim**2 + 0.8 * U_sim + 0.5)) - 0.5)
true_model = [(1001, 0), (2002, 0), (2001, 2001), (1002, 1002), (0, 0)]
X, Xv = np.split(u[:, None], 2)
y, yv = np.split(y_sim[:, None], 2)
n_terms = int(FROLS(n_info_values=len(true_model), **common).fit(X=X, y=y).n_terms)
models = {}
for w in sim_weights:
    models[w] = MERR(
        weights=(w, 1 - w), order_selection=False, n_terms=n_terms, **common
    ).fit(X=X, y=y, X_static=U_sim, y_static=Y_sim)

scores, curves, costs = evaluate_models(
    models, (X, y), (Xv, yv), (U_sim, Y_sim), true_model
)
plot_validation(curves, costs, yv, U_sim, Y_sim)
plt.show()
scores.round(4)
```

![Validation and normalized costs for the system with a nonlinear static curve.](https://github.com/wilsonrljr/sysidentpy-data/blob/d796f1fbb0148f08fc993e94736e2b02f1ed39a5/book/assets/merr-03.png?raw=true)

| Model | Recovered terms | Dynamic RRSE | Static constraint RRSE |
| --- | ---: | ---: | ---: |
| 0.35 | 4/5 | 0.4376 | 0.2835 |
| 0.70 | 4/5 | 0.3464 | 0.5600 |
| 0.90 | 5/5 | 0.1401 | 0.0071 |
| 0.95 | 5/5 | 0.1401 | 0.0071 |
| 0.99 | 5/5 | 0.1401 | 0.0071 |
| 1.00 | 5/5 | 0.1401 | 0.0071 |

### Linear static curve (nonlinear dynamics)

$$y(k)=0.5y(k-1)+0.3u(k-1)+0.4\left(u(k-1)^2-u(k-2)^2\right)+0.1+e(k).$$

$$\bar y=0.6\bar u+0.2.$$

Uniform dynamic input in $[-1,1]$, static input in $[-3,3]$ and Gaussian noise with standard deviation 0.05.

```python
rng = np.random.default_rng(0)
u = rng.uniform(-1, 1, 2000)
e = rng.normal(0, 0.05, len(u))
y_sim = np.zeros_like(u)
for k in range(2, len(u)):
    y_sim[k] = (
        0.5 * y_sim[k - 1]
        + 0.3 * u[k - 1]
        + 0.4 * (u[k - 1] ** 2 - u[k - 2] ** 2)
        + 0.1
        + e[k]
    )

U_sim = np.linspace(-3, 3, len(u) // 2)[:, None]
Y_sim = 0.6 * U_sim + 0.2
true_model = [(1001, 0), (2001, 0), (2001, 2001), (2002, 2002), (0, 0)]
X, Xv = np.split(u[:, None], 2)
y, yv = np.split(y_sim[:, None], 2)
n_terms = int(FROLS(n_info_values=len(true_model), **common).fit(X=X, y=y).n_terms)
models = {}
for w in sim_weights:
    models[w] = MERR(
        weights=(w, 1 - w), order_selection=False, n_terms=n_terms, **common
    ).fit(X=X, y=y, X_static=U_sim, y_static=Y_sim)

scores, curves, costs = evaluate_models(
    models, (X, y), (Xv, yv), (U_sim, Y_sim), true_model
)
plot_validation(curves, costs, yv, U_sim, Y_sim)
plt.show()
scores.round(4)
```

![Validation and normalized costs for the system with a linear static curve and nonlinear dynamics.](https://github.com/wilsonrljr/sysidentpy-data/blob/d796f1fbb0148f08fc993e94736e2b02f1ed39a5/book/assets/merr-04.png?raw=true)

| Model | Recovered terms | Dynamic RRSE | Static constraint RRSE |
| --- | ---: | ---: | ---: |
| 0.35 | 3/5 | 0.6317 | 0.0961 |
| 0.70 | 3/5 | 0.6317 | 0.0961 |
| 0.90 | 4/5 | 0.3496 | 0.8057 |
| 0.95 | 5/5 | 0.2438 | 0.0221 |
| 0.99 | 3/5 | 0.4107 | 1.4213 |
| 1.00 | 3/5 | 0.4107 | 1.4213 |

For this realization, FROLS ($w_d=1$) recovers three of the five terms. It misses the constant and $y(k-1)$. With $w_d=0.95$ and $w_s=0.05$, MERR recovers all five terms, and the free-run RRSE drops from 0.4107 to 0.2438. Of the weights we tested, only this pair recovers the full structure.
