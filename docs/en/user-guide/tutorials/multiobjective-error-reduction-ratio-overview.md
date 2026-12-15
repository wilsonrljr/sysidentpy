# Multiobjective Error Reduction Ratio - An Overview

Example created by Samir Angelo Milani Martins

> **Looking for more details on NARMAX models?**
> For comprehensive information on models, methods, and a wide range of examples and benchmarks implemented in SysIdentPy, check out our book:
> [*Nonlinear System Identification and Forecasting: Theory and Practice With SysIdentPy*](https://sysidentpy.org/book/0%20-%20Preface/)
>
> This book provides in-depth guidance to support your work with SysIdentPy.

MERR combines dynamic and static information to select a model structure. The parameters are fitted using dynamic data only.

## Reference

MARTINS, Samir Angelo Milani. **Application of multi-objective optimization to polynomial NARMAX model structure detection** [Title translated from Portuguese]. 2012. Master's thesis (Electrical Engineering) – Federal University of São João del-Rei, São João del-Rei, 2012. Available at: [PDF](https://www.ufsj.edu.br/portal2-repositorio/File/ppgel/018-2012-03-09-DissertacaoSamir.pdf). Accessed on: 15 Dec. 2026.


```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sysidentpy.basis_function import Polynomial
from sysidentpy.metrics import root_relative_squared_error as rrse
from sysidentpy.model_structure_selection import FROLS, MERR
from sysidentpy.multiobjective_parameter_estimation import AILS
from sysidentpy.parameter_estimation import LeastSquares
from sysidentpy.utils.display_results import results
```


```python
common = dict(ylag=2, xlag=2, basis_function=Polynomial(degree=2),
              estimator=LeastSquares())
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
    ax.set(xlabel="Sample", ylabel=col)
axes[0].legend()
axes[2].plot(U, Y)
axes[2].set(xlabel="Static input", ylabel="Static output (V)")
plt.show()
```


    
![png](multiobjective-error-reduction-ratio-overview_files/multiobjective-error-reduction-ratio-overview_5_0.png)
    


## Model structure and parameters


```python
weights = [0.35, 0.7, 0.9, 1.0]
models = {}
for w in weights:
    models[w] = MERR(weights=(w, 1-w), order_selection=False, n_terms=9, **common).fit(
        X=X, y=y, X_static=U, y_static=Y, include_initial_samples=True)
tables = {w: pd.DataFrame(results(m.final_model, m.theta, 100*m.err, 9),
                         columns=["Regressor", "Parameter", "MERR (%)"])
          for w, m in models.items()}
pd.concat(tables, axis=1).rename_axis("Iteration").set_axis(range(1, 10))
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead tr th {
        text-align: left;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="3" halign="left">0.35</th>
      <th colspan="3" halign="left">0.70</th>
      <th colspan="3" halign="left">0.90</th>
      <th colspan="3" halign="left">1.00</th>
    </tr>
    <tr>
      <th></th>
      <th>Regressor</th>
      <th>Parameter</th>
      <th>MERR (%)</th>
      <th>Regressor</th>
      <th>Parameter</th>
      <th>MERR (%)</th>
      <th>Regressor</th>
      <th>Parameter</th>
      <th>MERR (%)</th>
      <th>Regressor</th>
      <th>Parameter</th>
      <th>MERR (%)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>y(k-1)</td>
      <td>1.6168</td>
      <td>99.82073697</td>
      <td>y(k-1)</td>
      <td>-0.4849</td>
      <td>99.89977043</td>
      <td>y(k-1)</td>
      <td>-0.0396</td>
      <td>99.91306937</td>
      <td>y(k-1)</td>
      <td>-0.6867</td>
      <td>99.91860151</td>
    </tr>
    <tr>
      <th>2</th>
      <td>y(k-2)</td>
      <td>-1.1554</td>
      <td>0.17474143</td>
      <td>y(k-2)</td>
      <td>0.1546</td>
      <td>0.06428471</td>
      <td>y(k-2)</td>
      <td>-1.0472</td>
      <td>0.04293292</td>
      <td>y(k-2)</td>
      <td>-0.3253</td>
      <td>0.04046581</td>
    </tr>
    <tr>
      <th>3</th>
      <td>x1(k-1)</td>
      <td>-2.1340</td>
      <td>0.00085652</td>
      <td>x1(k-1)^2</td>
      <td>-3.0944</td>
      <td>0.00133752</td>
      <td>1</td>
      <td>14.0005</td>
      <td>0.00231383</td>
      <td>y(k-1)^2</td>
      <td>-0.0081</td>
      <td>0.00567966</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1</td>
      <td>13.9972</td>
      <td>0.00160375</td>
      <td>x1(k-2)^2</td>
      <td>0.3150</td>
      <td>0.00535831</td>
      <td>x1(k-1)</td>
      <td>-5.6780</td>
      <td>0.01790424</td>
      <td>x1(k-1)^2</td>
      <td>-2.8685</td>
      <td>0.01410132</td>
    </tr>
    <tr>
      <th>5</th>
      <td>x1(k-2)</td>
      <td>-2.8396</td>
      <td>0.00001024</td>
      <td>x1(k-2)x1(k-1)</td>
      <td>1.2441</td>
      <td>0.00106122</td>
      <td>x1(k-2)</td>
      <td>9.3834</td>
      <td>0.00010369</td>
      <td>y(k-2)^2</td>
      <td>-0.0404</td>
      <td>0.00006527</td>
    </tr>
    <tr>
      <th>6</th>
      <td>y(k-2)^2</td>
      <td>-0.0744</td>
      <td>0.00000829</td>
      <td>1</td>
      <td>14.0006</td>
      <td>0.00080738</td>
      <td>x1(k-2)^2</td>
      <td>-2.0313</td>
      <td>0.00005777</td>
      <td>y(k-2)y(k-1)</td>
      <td>0.0593</td>
      <td>0.00107340</td>
    </tr>
    <tr>
      <th>7</th>
      <td>y(k-2)y(k-1)</td>
      <td>0.1519</td>
      <td>0.00003709</td>
      <td>x1(k-1)</td>
      <td>-0.7677</td>
      <td>0.00926699</td>
      <td>x1(k-1)y(k-1)</td>
      <td>0.5945</td>
      <td>0.00106290</td>
      <td>1</td>
      <td>14.0007</td>
      <td>0.00021849</td>
    </tr>
    <tr>
      <th>8</th>
      <td>y(k-1)^2</td>
      <td>-0.0863</td>
      <td>0.00007627</td>
      <td>x1(k-1)y(k-1)</td>
      <td>0.7952</td>
      <td>0.00011554</td>
      <td>y(k-2)^2</td>
      <td>0.0152</td>
      <td>0.00031479</td>
      <td>x1(k-1)y(k-1)</td>
      <td>0.6153</td>
      <td>0.00060479</td>
    </tr>
    <tr>
      <th>9</th>
      <td>x1(k-2)y(k-2)</td>
      <td>0.2078</td>
      <td>0.00004463</td>
      <td>x1(k-2)y(k-2)</td>
      <td>-0.3438</td>
      <td>0.00032277</td>
      <td>x1(k-1)^2</td>
      <td>-0.8788</td>
      <td>0.00029090</td>
      <td>x1(k-1)</td>
      <td>3.2458</td>
      <td>0.00059699</td>
    </tr>
  </tbody>
</table>
</div>



## Validation


```python
def evaluate_models(models, X, y, Xv, yv, U, Y, true_model=None,
                    static_xlim=None, static_ylim=None):
    _, (ax_d, ax_s, ax_j) = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    ax_d.plot(yv[:150], "k", lw=2, label="System")
    ax_s.plot(U, Y, "k", lw=2, label="System")
    rows, costs = [], {}

    for w, m in models.items():
        label = "FROLS" if w == 1 else f"{w:g}"
        pred = m.predict(X=Xv, y=yv)
        QR = AILS(final_model=m.final_model).build_static_function_information(U, Y)[0]
        static = QR @ m.theta
        error = (y - m.predict(X=X, y=y, steps_ahead=1))[2:]
        costs[label] = {"Js": np.sum((Y - static)**2), "Jd": np.sum(error**2)}
        ax_d.plot(pred[:150], label=label)
        ax_s.plot(U, static, label=label)

        row = {"wd": w}
        if true_model is not None:
            recovered = set(true_model).intersection(map(tuple, m.final_model))
            row["Recovered terms"] = f"{len(recovered)}/{len(true_model)}"
        row["Dynamic RRSE"] = rrse(yv[2:], pred[2:])
        row["Static RRSE"] = rrse(Y, static)
        rows.append(row)

    J = pd.DataFrame.from_dict(costs, orient="index")
    J = (J - J.min()) / (J.max() - J.min()).replace(0, 1)

    for label, (js, jd) in J.iterrows():
        ax_j.plot(js, jd, "o", label=label)

    ax_d.set(title="Free run (validation)", xlabel="Sample", ylabel="Output")
    ax_s.set(title="Static curve (QRθ)", xlabel="Input", ylabel="Output",
             xlim=static_xlim, ylim=static_ylim)
    ax_j.set(title="Normalized costs", xlabel="Js", ylabel="Jd")

    for ax in (ax_d, ax_s, ax_j):
        ax.legend(fontsize=8, title="Dynamic weight")

    plt.show()
    return pd.DataFrame(rows).set_index("wd").round(4)


evaluate_models(models, X, y, Xv, yv, U, Y,
                static_xlim=(0, 4), static_ylim=(-25, 40))
```


    
![png](multiobjective-error-reduction-ratio-overview_files/multiobjective-error-reduction-ratio-overview_9_0.png)
    





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Dynamic RRSE</th>
      <th>Static RRSE</th>
    </tr>
    <tr>
      <th>wd</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0.35</th>
      <td>0.4802</td>
      <td>2.2061</td>
    </tr>
    <tr>
      <th>0.70</th>
      <td>0.3545</td>
      <td>5.0912</td>
    </tr>
    <tr>
      <th>0.90</th>
      <td>0.2935</td>
      <td>6.6192</td>
    </tr>
    <tr>
      <th>1.00</th>
      <td>0.3004</td>
      <td>7.0314</td>
    </tr>
  </tbody>
</table>
</div>



## Simulated systems
1,000 identification and 1,000 validation samples. The AIC selects the model size once, up to the number of genuine terms.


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
    y_sim[k] = (0.5*y_sim[k-1] + 0.8*u[k-2] + u[k-1]**2
                - 0.05*y_sim[k-2]**2 + 0.5 + e[k])

U_sim = np.linspace(0, 1, len(u)//2)[:, None]
Y_sim = 10 * (np.sqrt(0.25 + 0.2*(U_sim**2 + 0.8*U_sim + 0.5)) - 0.5)
true_model = [(1001, 0), (2002, 0), (2001, 2001), (1002, 1002), (0, 0)]
X, Xv = np.split(u[:, None], 2)
y, yv = np.split(y_sim[:, None], 2)
n_terms = int(FROLS(n_info_values=len(true_model), **common).fit(X=X, y=y).n_terms)
models = {}
for w in sim_weights:
    models[w] = MERR(weights=(w, 1-w), order_selection=False, n_terms=n_terms, **common).fit(
        X=X, y=y, X_static=U_sim, y_static=Y_sim)
evaluate_models(models, X, y, Xv, yv, U_sim, Y_sim, true_model)
```


    
![png](multiobjective-error-reduction-ratio-overview_files/multiobjective-error-reduction-ratio-overview_13_0.png)
    





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Recovered terms</th>
      <th>Dynamic RRSE</th>
      <th>Static RRSE</th>
    </tr>
    <tr>
      <th>wd</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0.35</th>
      <td>4/5</td>
      <td>0.4376</td>
      <td>0.2835</td>
    </tr>
    <tr>
      <th>0.70</th>
      <td>4/5</td>
      <td>0.3464</td>
      <td>0.5600</td>
    </tr>
    <tr>
      <th>0.90</th>
      <td>5/5</td>
      <td>0.1401</td>
      <td>0.0071</td>
    </tr>
    <tr>
      <th>0.95</th>
      <td>5/5</td>
      <td>0.1401</td>
      <td>0.0071</td>
    </tr>
    <tr>
      <th>0.99</th>
      <td>5/5</td>
      <td>0.1401</td>
      <td>0.0071</td>
    </tr>
    <tr>
      <th>1.00</th>
      <td>5/5</td>
      <td>0.1401</td>
      <td>0.0071</td>
    </tr>
  </tbody>
</table>
</div>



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
    y_sim[k] = (0.5*y_sim[k-1] + 0.3*u[k-1]
                + 0.4*(u[k-1]**2 - u[k-2]**2) + 0.1 + e[k])

U_sim = np.linspace(-3, 3, len(u)//2)[:, None]
Y_sim = 0.6*U_sim + 0.2
true_model = [(1001, 0), (2001, 0), (2001, 2001), (2002, 2002), (0, 0)]
X, Xv = np.split(u[:, None], 2)
y, yv = np.split(y_sim[:, None], 2)
n_terms = int(FROLS(n_info_values=len(true_model), **common).fit(X=X, y=y).n_terms)
models = {}
for w in sim_weights:
    models[w] = MERR(weights=(w, 1-w), order_selection=False, n_terms=n_terms, **common).fit(
        X=X, y=y, X_static=U_sim, y_static=Y_sim)
evaluate_models(models, X, y, Xv, yv, U_sim, Y_sim, true_model)
```


    
![png](multiobjective-error-reduction-ratio-overview_files/multiobjective-error-reduction-ratio-overview_15_0.png)
    





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Recovered terms</th>
      <th>Dynamic RRSE</th>
      <th>Static RRSE</th>
    </tr>
    <tr>
      <th>wd</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0.35</th>
      <td>3/5</td>
      <td>0.6317</td>
      <td>0.0961</td>
    </tr>
    <tr>
      <th>0.70</th>
      <td>3/5</td>
      <td>0.6317</td>
      <td>0.0961</td>
    </tr>
    <tr>
      <th>0.90</th>
      <td>4/5</td>
      <td>0.3496</td>
      <td>0.8057</td>
    </tr>
    <tr>
      <th>0.95</th>
      <td>5/5</td>
      <td>0.2438</td>
      <td>0.0221</td>
    </tr>
    <tr>
      <th>0.99</th>
      <td>3/5</td>
      <td>0.4107</td>
      <td>1.4213</td>
    </tr>
    <tr>
      <th>1.00</th>
      <td>3/5</td>
      <td>0.4107</td>
      <td>1.4213</td>
    </tr>
  </tbody>
</table>
</div>


