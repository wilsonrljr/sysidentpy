# Equilibrium and Local Stability Analysis

When identifying a system, we often compare the simulated output with the measured output to see how well the model performs. But can the model also recover the fixed points of the system and their local stability?

In this example, we'll use FROLS to identify a polynomial NARX model. The output ranges from $-0.342$ to $0.380$ in the training data, yet one of the fixed points is at $5$. Let's see how well the model estimates this equilibrium. We'll then apply the same analysis to the Duffing–Holmes oscillator.

Use a version of SysIdentPy that includes `sysidentpy.model_analysis`. When working from the source repository, run `pip install -e .` at its root. For a released version, use the following command.

```bash
pip install sysidentpy
```

If you already have a fitted SISO polynomial model, import the functions below and go to [the equilibrium equation](#equilibrium).

```python
import matplotlib.pyplot as plt
import numpy as np

from sysidentpy.basis_function import Polynomial
from sysidentpy.metrics import root_mean_squared_error
from sysidentpy.model_analysis import (
    classify_stability,
    equilibrium_polynomial,
    find_equilibria,
    linearize,
)
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.parameter_estimation import LeastSquares
from sysidentpy.simulation import SimulateNARMAX
from sysidentpy.utils.display_results import results
from sysidentpy.utils.plotting import plot_equilibria, plot_poles
```

## Identifying a polynomial NARX model

We generate 4,000 samples from the following system.

$$
y_k = 0.5y_{k-1} + 0.1y_{k-1}^2 + 0.2u_{k-1} + e_k.
$$

The input is uniform on $[-1,1]$. The independent Gaussian process noise $e_k$ has zero mean and standard deviation $0.005$. Each noisy output feeds back into the next sample. We reserve the last 1,000 samples for validation.

```python
rng = np.random.default_rng(42)
u = rng.uniform(-1, 1, size=(4000, 1))
e = rng.normal(0, 0.005, size=(4000, 1))
y = np.zeros_like(u)

for k in range(1, len(y)):
    y[k] = 0.5 * y[k - 1] + 0.1 * y[k - 1] ** 2 + 0.2 * u[k - 1] + e[k]

u_train, u_valid = u[:3000], u[3000:]
y_train, y_valid = y[:3000], y[3000:]
print(f"{y_train.min():.3f} ≤ y ≤ {y_train.max():.3f}")
```

```text
-0.342 ≤ y ≤ 0.380
```

We'll use one lag for the input and one for the output. With a second-degree polynomial basis, we have six candidate regressors, including the constant term.

Although we know the equation used to generate the data, we don't tell FROLS which three terms to select. FROLS ranks the regressors and we use the Bayesian information criterion (BIC) to select the number of terms. We then estimate the parameters using least squares.

Since the model has only one output lag, we use the first measured output in the validation set as the initial condition. In free-run simulation, the model then uses its own simulated output at each step. We compute the root mean squared error (RMSE) starting with the second sample.

```python
model = FROLS(
    ylag=1,
    xlag=1,
    basis_function=Polynomial(degree=2),
    estimator=LeastSquares(),
    order_selection=True,
    info_criteria="bic",
    n_info_values=6,
)
model.fit(X=u_train, y=y_train)

for term, coefficient, _ in results(
    model.final_model, model.theta, model.err, model.n_terms, theta_precision=6
):
    print(f"{term:12s} {coefficient}")

yhat = model.predict(X=u_valid, y=y_valid, steps_ahead=None)
start = model.max_lag
rmse = root_mean_squared_error(y_valid[start:], yhat[start:])
print(f"RMSE = {rmse:.6f}")
```

```text
x1(k-1)      0.200397
y(k-1)       0.500550
y(k-1)^2     0.099748
RMSE = 0.005694
```

Notice that FROLS selected the three terms we used to generate the data. In the SysIdentPy output, `x1(k-1)` corresponds to $u_{k-1}$.

## The equilibrium equation { #equilibrium }

Let's keep the input constant at $\bar u$ and set the noise to zero. At equilibrium, the output remains at $\bar y$ from one sample to the next. Replacing all lagged outputs by $\bar y$ in the equation we used to generate the data gives

$$
P(\bar y;\bar u) = F(\bar y,\bar u)-\bar y
= 0.1\bar y^2 - 0.5\bar y + 0.2\bar u = 0.
$$

$$
\bar y_\pm(\bar u) = \frac{0.5 \pm \sqrt{0.25 - 0.08\bar u}}{0.2}.
$$

At $\bar u=0$ the roots are $0$ and $5$. Now compute the polynomial of the **identified model**. `equilibrium_polynomial` returns rational coefficients in ascending powers of $\bar y$. We round only the printed values.

```python
coefficients = equilibrium_polynomial(model, input_value=0)
print(np.round([float(c) for c in coefficients], 6))

points = find_equilibria(model, input_value=0)
print(points.status, points.multiplicities)
```

```text
[ 0.       -0.49945   0.099748]
finite [1 1]
```

Here we have two equilibria, each with multiplicity 1. `find_equilibria` returns each distinct real root once.

Check `points.status` when you get an empty array. If the status is `empty`, there is no real equilibrium for the specified input. If it's `continuum`, any constant output satisfies the equilibrium equation.

## Linearization and local stability

Hold the input fixed and write $y_k=\bar y+\delta y_k$. Expanding the original recurrence about $\bar y$ gives

$$
\delta y_k = \lambda\,\delta y_{k-1} + O(\delta y_{k-1}^2),
\qquad
\lambda = \left.\frac{\partial F}{\partial y_{k-1}}\right|_{\bar y,\bar u}.
$$

Notice that we differentiate $F$ with respect to the lagged output to obtain the multiplier. Differentiating the equilibrium polynomial $P$ would give $\lambda-1$. For the system we used to generate the data, $\lambda=0.5+0.2\bar y$.

What happens if we perturb the output slightly? If $|\lambda|<1$, the perturbation decays at each step. If $|\lambda|>1$, it grows as long as the trajectory stays close to the equilibrium.

Let's linearize the identified model at both equilibria and compare the results with the analytical values.

```python
local_models = []
for root in points.values:
    local = linearize(model, equilibrium=root, input_value=0)
    local_models.append(local)
    stability = classify_stability(local)
    print(f"{root:.6f}  {local.poles[0]:.6f}  {stability.status}")
```

```text
0.000000  0.500550  asymptotically_stable
5.007122  1.499450  unstable
```

| Branch | $\bar y$ | $\bar y$ (FROLS) | $\lambda$ | $\lambda$ (FROLS) | Local stability |
| --- | ---: | ---: | ---: | ---: | --- |
| Lower | 0 | 0 | 0.5 | 0.500550 | Asymptotically stable |
| Upper | 5 | 5.007122 | 1.5 | 1.499450 | Unstable |

The identified model also has an asymptotically stable equilibrium at the origin and an unstable one near 5. Here we have only one pole at each equilibrium. For models with multiple output lags, we need to check all the poles. If they all lie inside the unit circle, the equilibrium is locally asymptotically stable. A single pole outside the circle makes the equilibrium unstable.

The values in `local.poles` are numerical approximations. To classify stability, `classify_stability` uses Schur tests and accounts for the interval containing the root. The function may return `inconclusive` if a pole is on or very close to the unit circle, or if the available precision is insufficient to decide stability.

## Equilibria as the input varies

So far, we've set the input to zero. How do the equilibria change with the input? Let's repeat the calculation for 25 input values, keeping the input constant in each case.

In this example, both models have two distinct real roots at every input level. We can compare the smaller roots of the two models and then the larger ones. If the number of roots changes, sorting them is no longer enough to follow each branch.

```python
grid = np.linspace(-1, 1, 25)
roots = []
statuses = []

for level in grid:
    equilibria = find_equilibria(model, input_value=level)
    roots.append(equilibria.values)
    labels = []
    for root in equilibria.values:
        local = linearize(model, equilibrium=root, input_value=level)
        labels.append(classify_stability(local).status)
    statuses.append(labels)

roots = np.array(roots)
statuses = np.array(statuses)
```

```python
delta = np.sqrt(0.25 - 0.08 * grid)
reference = [(0.5 - delta) / 0.2, (0.5 + delta) / 0.2]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

for i, ax in enumerate(axes):
    branch = [r"$\bar y_-$", r"$\bar y_+$"][i]
    ax.plot(grid, reference[i], color="#243b53", zorder=1)
    ax.set_xticks(grid[::6])
    plot_equilibria(
        grid,
        roots[:, i],
        stability=statuses[:, i],
        ax=ax,
        xlabel=r"$\bar u$",
        ylabel=r"$\bar y$",
    )
    ax.set_title([r"$|\lambda| < 1$", r"$|\lambda| > 1$"][i])
    ax.legend(labels=[branch, "FROLS"])
    ax.grid(alpha=0.2)

axes[0].axhspan(y_train.min(), y_train.max(), color="#e3f3ef", zorder=0)
plt.show()
```

![Fitted equilibria follow the two analytical curves. The stable branch overlaps the training range and the unstable branch lies far above it.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-01.png?raw=true)

The lines show the analytical solutions. The circles mark the stable equilibria of the identified model and the crosses mark the unstable ones.

Notice the shaded area in the plot on the left. It shows the range of outputs used for identification. The entire upper branch, shown on the right, lies outside this range. We can check how well the model recovers this branch because we know the equation used to generate the data. If we only had experimental data near the lower branch, a low RMSE in that region wouldn't be enough to validate the upper branch.

## Poles at zero input

Return to the two linearizations at $\bar u=0$. The dashed circle has radius one. The pole of the lower equilibrium lies inside the circle and the pole of the upper equilibrium lies outside.

```python
fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
colors = ["#147d70", "#b33e46"]

for ax, local, color in zip(axes, local_models, colors, strict=True):
    plot_poles(local.poles, ax=ax, color=color, label=None)
    ax.set_title(rf"$\bar y = {local.equilibrium:.4f}$")
    ax.set(xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$")
    ax.set_adjustable("box")
    ax.set(xlim=(-1.2, 1.85), ylim=(-1.2, 1.2))
    ax.text(local.poles[0], 0.14, f"{local.poles[0]:.4f}", ha="center", color=color)
    ax.grid(alpha=0.2)

plt.show()
```

![Real poles at 0.5006 and 1.4994 on opposite sides of the unit circle.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-02.png?raw=true)

## Simulating a small perturbation

Start each simulation $0.01$ above its equilibrium and keep the input at zero. For this first-order model the linear approximation is $\delta y_k \approx \lambda^k\delta y_0$. We compare it with the free-run response of the fitted nonlinear model over 12 steps.

```python
k = np.arange(13)
zero_input = np.zeros((len(k), 1))
perturbation = 0.01
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

for ax, local, color in zip(axes, local_models, colors, strict=True):
    initial = np.array([[local.equilibrium + perturbation]])
    trajectory = model.predict(X=zero_input, y=initial, steps_ahead=None)
    deviation = trajectory[:, 0] - local.equilibrium
    approximation = perturbation * local.poles[0] ** k
    ax.plot(k, deviation, "o-", color=color, label=r"$y_k - \bar y$")
    ax.plot(k, approximation, "--", color="#243b53", label=r"$\lambda^k \delta y_0$")
    ax.set_title(rf"$\bar y = {local.equilibrium:.4f}$")
    ax.set(xlabel="$k$", ylabel=r"$\delta y_k$", xticks=k[::2])
    ax.grid(alpha=0.2)
    ax.legend()

plt.show()
```

![The perturbation decays near zero and grows near 5.0071, where the nonlinear response eventually exceeds the linear approximation.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-03.png?raw=true)

Notice the difference in scale between the two plots. Near the origin, the deviation from equilibrium drops by about half at each step. Near $5.0071$, it initially grows by a factor of about $1.5$ per step.

The two curves in the plot on the right start to separate as the output moves away from equilibrium and the quadratic term becomes more significant. By step 12, the deviation is $1.546$ for the nonlinear model and $1.292$ for the linear approximation.

## Two output delays in the Duffing–Holmes oscillator

[Aguirre and Billings (1994), report 506, p. 29](https://eprints.whiterose.ac.uk/id/eprint/79659/1/acse%20research%20report%20506.pdf#page=29) give a model identified from a periodically forced oscillator. We use the deterministic part of Eq. (29) with the printed coefficients.

$$
\begin{aligned}
y_k ={}& 2.0122y_{k-1} - 0.96973y_{k-2} - 0.042851y_{k-1}^3 \\
        &+ 0.044832u_{k-1} - 0.0020161u_{k-2} + 0.00031973y_{k-2}^3.
\end{aligned}
$$

To find the equilibria, we set the input to zero and replace both lagged outputs by $\bar y$. This gives

$$
0.04247\bar y - 0.04253127\bar y^3 = 0,
\qquad \bar y \in \{0,\ \pm\sqrt{0.04247/0.04253127}\}.
$$

When we linearize the model, the order of operations matters. First, we differentiate the model equation with respect to each lagged output. Then we evaluate both derivatives at $\bar y$. With the state vector $(\delta y_k,\delta y_{k-1})$, we obtain the following companion matrix and characteristic equation.

$$
\begin{aligned}
a_1 &= 2.0122 - 3(0.042851)\bar y^2,\\
a_2 &= -0.96973 + 3(0.00031973)\bar y^2,\\
A &= \begin{bmatrix}a_1 & a_2\\1 & 0\end{bmatrix},
\qquad \lambda^2-a_1\lambda-a_2=0.
\end{aligned}
$$

The characteristic equation is the same as Eq. (30) in the report. Differentiating the equilibrium polynomial directly would give us only $a_1+a_2-1$. This value alone is insufficient to determine the two poles.

Since we already know the model structure and parameters, we'll use `SimulateNARMAX` with `estimate_parameter=False`. The codes `1001` and `1002` represent the two output lags, and `2001` and `2002` represent the input lags. To specify a cubic term, we repeat the corresponding code three times.

Let's simulate the model with two sets of initial conditions, $(0.02,0.02)$ and $(-0.02,-0.02)$.

```python
codes = np.array(
    [
        [1001, 0, 0],
        [1002, 0, 0],
        [1001, 1001, 1001],
        [2001, 0, 0],
        [2002, 0, 0],
        [1002, 1002, 1002],
    ]
)
theta = np.array([2.0122, -0.96973, -0.042851, 0.044832, -0.0020161, 0.00031973])
duffing = SimulateNARMAX(basis_function=Polynomial(degree=3), estimate_parameter=False)
forcing = np.zeros((240, 1))
positive = duffing.simulate(
    X_test=forcing,
    y_test=np.full((2, 1), 0.02),
    model_code=codes,
    theta=theta.reshape(-1, 1),
)
negative = duffing.predict(X=forcing, y=np.full((2, 1), -0.02))
```

```python
duffing_points = find_equilibria(duffing, input_value=0)
duffing_models = []

for root in duffing_points.values:
    local = linearize(duffing, equilibrium=root, input_value=0)
    duffing_models.append(local)
    print(f"{root:+.6f}  {classify_stability(local).status}")
    print(np.round(local.poles, 6))
```

```text
-0.999279  asymptotically_stable
[0.941916+0.285598j 0.941916-0.285598j]
+0.000000  unstable
[1.212273 0.799927]
+0.999279  asymptotically_stable
[0.941916+0.285598j 0.941916-0.285598j]
```

At the origin, one pole lies inside the unit circle and the other lies outside, so the origin is a saddle point. The other two equilibria share the same pair of poles because both derivatives depend on $\bar y^2$.

The complex conjugate poles have a magnitude of about $0.984$. This explains why the oscillations in the following simulation decay so slowly.

```python
_, origin, right = duffing_models
fig, (ax, plane) = plt.subplots(
    1,
    2,
    figsize=(10, 4),
    gridspec_kw={"width_ratios": [1.5, 1]},
    constrained_layout=True,
)
for point in duffing_points.values:
    ax.axhline(point, linestyle="--", color="0.6", linewidth=1)
ax.plot(positive, color="#147d70", label=r"$y_0=y_1=+0.02$")
ax.plot(negative, color="#435c99", label=r"$y_0=y_1=-0.02$")
ax.set(xlabel="$k$", ylabel="$y_k$", xlim=(0, len(forcing) - 1))
ax.legend(loc="center right")

plot_poles(origin.poles, ax=plane, color="#b33e46", label=r"$\bar y=0$")
plane.scatter(
    right.poles.real, right.poles.imag, color="#147d70", label=r"$\bar y=\pm 0.99928$"
)
plane.set(xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$")
plane.legend(loc="center", bbox_to_anchor=(0.43, 0.5), frameon=False)
plane.grid(alpha=0.2)
plt.show()
```

![Trajectories starting on either side of the origin approach different equilibria. The origin has one pole outside the unit circle.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-04.png?raw=true)

Notice how a small change in the initial conditions leads the trajectory to a different equilibrium. Since both stable equilibria have the same poles, we plot this pair only once on the right. The three equilibria agree with the values in Table 2 of the [original report](https://eprints.whiterose.ac.uk/id/eprint/79659/) to the precision shown there.

Keep in mind that we analyzed the local stability of the equilibria of the discrete model with zero input. Assessing the stability of a periodically forced orbit requires a separate analysis.

See the [Model Analysis API](../API/model-analysis.md) for the tolerances, return values and supported models.
