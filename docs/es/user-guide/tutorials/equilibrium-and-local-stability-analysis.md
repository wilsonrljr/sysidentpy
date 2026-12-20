# Análisis de equilibrios y estabilidad local

Al identificar un sistema, solemos comparar la salida simulada con la salida medida para evaluar el modelo. Pero ¿podemos recuperar también los puntos de equilibrio del sistema y determinar la estabilidad de cada uno de ellos?

En este ejemplo vamos a identificar un modelo NARX polinómico con FROLS. Los valores de la salida que usamos para la identificación varían entre $-0{,}342$ y $0{,}380$, pero uno de los puntos de equilibrio del sistema está en $5$. Veamos qué resultado obtenemos en este caso. Después aplicaremos el mismo análisis al oscilador de Duffing–Holmes.

Usa una versión de SysIdentPy que incluya `sysidentpy.model_analysis`. Si trabajas con el código fuente, ejecuta `pip install -e .` en la raíz del repositorio. Para instalar una versión publicada, usa el siguiente comando.

```bash
pip install sysidentpy
```

Si ya tienes un modelo polinómico identificado con una entrada y una salida, importa las funciones que aparecen a continuación y ve a la [ecuación de equilibrio](#equilibrium).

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

## Identificación de un modelo NARX polinómico

Generamos 4000 muestras del siguiente sistema.

$$
y_k = 0.5y_{k-1} + 0.1y_{k-1}^2 + 0.2u_{k-1} + e_k.
$$

La entrada tiene distribución uniforme en $[-1,1]$. El ruido de proceso $e_k$ es gaussiano e independiente, con media cero y desviación estándar $0{,}005$. La salida con ruido realimenta el sistema en la muestra siguiente. Reservamos las últimas 1000 muestras para la validación.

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

Vamos a considerar un retardo para la entrada y otro para la salida. Con una base polinómica de segundo grado tenemos seis regresores candidatos, incluido el término constante.

Aunque conocemos la ecuación que generó los datos, no le indicamos a FROLS qué tres términos debe seleccionar. FROLS ordena los regresores y usamos el criterio de información bayesiano (BIC) para seleccionar el número de términos. Estimamos los parámetros por mínimos cuadrados.

Como el modelo tiene un solo retardo en la salida, usamos la primera muestra de la salida de validación como condición inicial. En la simulación libre, el modelo utiliza su propia salida simulada en los pasos siguientes. Calculamos la raíz del error cuadrático medio (RMSE) a partir de la segunda muestra.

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

Observa que FROLS seleccionó los tres términos de la ecuación que usamos para generar los datos. En los resultados de SysIdentPy, `x1(k-1)` corresponde a $u_{k-1}$.

## Ecuación de equilibrio { #equilibrium }

Mantenemos la entrada constante en $\bar u$ y consideramos el sistema sin ruido. En equilibrio, la salida se mantiene en $\bar y$ de una muestra a la siguiente. Al sustituir todas las salidas retardadas por $\bar y$ en la ecuación que generó los datos, obtenemos

$$
P(\bar y;\bar u) = F(\bar y,\bar u)-\bar y
= 0.1\bar y^2 - 0.5\bar y + 0.2\bar u = 0.
$$

$$
\bar y_\pm(\bar u) = \frac{0.5 \pm \sqrt{0.25 - 0.08\bar u}}{0.2}.
$$

Para $\bar u=0$, las raíces son $0$ y $5$. Calculemos ahora el polinomio del **modelo identificado**. La función `equilibrium_polynomial` devuelve coeficientes racionales en orden creciente de las potencias de $\bar y$. Redondeamos los valores solo para mostrarlos.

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

En este caso tenemos dos puntos de equilibrio, ambos de multiplicidad 1. La función `find_equilibria` devuelve cada raíz real distinta una sola vez.

Si el arreglo de raíces está vacío, fíjate en `points.status`. Si el valor es `empty`, no hay equilibrio real para la entrada elegida. Si es `continuum`, cualquier valor constante de la salida satisface la ecuación de equilibrio.

## Linealización y estabilidad local

Mantenemos la entrada fija y escribimos $y_k=\bar y+\delta y_k$. Al desarrollar la ecuación original alrededor de $\bar y$, obtenemos

$$
\delta y_k = \lambda\,\delta y_{k-1} + O(\delta y_{k-1}^2),
\qquad
\lambda = \left.\frac{\partial F}{\partial y_{k-1}}\right|_{\bar y,\bar u}.
$$

Observa que, para obtener el multiplicador, derivamos $F$ con respecto a la salida retardada. Si deriváramos el polinomio de equilibrio $P$, obtendríamos $\lambda-1$. Para el sistema que generó los datos, $\lambda=0{,}5+0{,}2\bar y$.

¿Qué ocurre si perturbamos ligeramente la salida? Si $|\lambda|<1$, la perturbación disminuye en cada paso. Si $|\lambda|>1$, crece mientras la trayectoria se mantiene cerca del equilibrio.

Vamos a linealizar el modelo identificado en ambos puntos de equilibrio y a comparar los resultados con los valores analíticos.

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

| Rama | $\bar y$ | $\bar y$ (FROLS) | $\lambda$ | $\lambda$ (FROLS) | Estabilidad local |
| --- | ---: | ---: | ---: | ---: | --- |
| Inferior | 0 | 0 | 0,5 | 0,500550 | Asintóticamente estable |
| Superior | 5 | 5,007122 | 1,5 | 1,499450 | Inestable |

El modelo identificado también tiene un equilibrio asintóticamente estable en el origen y otro inestable cerca de 5. En este ejemplo hay un solo polo por equilibrio. Si el modelo tiene varios retardos en la salida, tenemos que analizar todos los polos. Si todos están dentro del círculo unitario, el equilibrio es localmente asintóticamente estable. Basta con que uno esté fuera para que el equilibrio sea inestable.

Los valores de `local.poles` son aproximaciones numéricas. Para clasificar la estabilidad, `classify_stability` aplica pruebas de Schur y tiene en cuenta el intervalo que contiene la raíz. La función puede devolver `inconclusive` si hay un polo sobre el círculo unitario o muy cerca de él, o si la precisión disponible es insuficiente para determinar la estabilidad.

## Equilibrios en función de la entrada

Hasta ahora hemos usado una entrada nula. ¿Cómo cambian los puntos de equilibrio al variar la entrada? Repitamos el cálculo para 25 valores de entrada, manteniendo la entrada constante en cada caso.

En este ejemplo, ambos modelos tienen dos raíces reales distintas para cada valor de la entrada. Podemos comparar las raíces menores de ambos modelos y luego las mayores. Si cambia el número de raíces, ordenarlas no basta para seguir cada rama.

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

![Los equilibrios estimados siguen las dos curvas analíticas. La rama estable pasa por el intervalo de entrenamiento y la inestable queda muy por encima.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-01.png?raw=true)

Las líneas representan las soluciones analíticas. Los círculos indican los equilibrios estables del modelo identificado y las cruces, los inestables.

Fíjate en la franja sombreada del gráfico de la izquierda. Corresponde al intervalo de salidas que usamos para identificar el modelo. Toda la rama superior, que se muestra a la derecha, queda fuera de ese intervalo. Como conocemos la ecuación que generó los datos, podemos comprobar si el modelo recuperó esa rama. Con datos experimentales, un RMSE bajo cerca de la rama inferior no bastaría para validar la extrapolación.

## Polos con entrada nula

Volvemos a las dos linealizaciones en $\bar u=0$. El círculo discontinuo tiene radio uno. El polo del equilibrio inferior queda dentro del círculo y el del equilibrio superior queda fuera.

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

![Polos reales en 0,5006 y 1,4994, uno dentro y otro fuera del círculo unitario.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-02.png?raw=true)

## Simulación de una pequeña perturbación

Iniciamos cada simulación $0{,}01$ por encima del equilibrio correspondiente y mantenemos la entrada en cero. Para este modelo de primer orden, la aproximación lineal es $\delta y_k \approx \lambda^k\delta y_0$. La comparamos con la respuesta en simulación libre del modelo no lineal identificado durante 12 pasos.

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

![La perturbación decae cerca de cero y crece cerca de 5,0071, donde la respuesta no lineal acaba superando la aproximación lineal.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-03.png?raw=true)

Observa la diferencia de escala entre los dos gráficos. Cerca del origen, la desviación respecto al equilibrio se reduce prácticamente a la mitad en cada paso. Cerca de $5{,}0071$, la desviación se multiplica aproximadamente por $1{,}5$ en cada uno de los primeros pasos.

Fíjate también en cómo se separan las dos curvas del gráfico de la derecha. En el paso 12, la desviación es de $1{,}546$ para el modelo no lineal y de $1{,}292$ para la aproximación lineal. Cuanto más se aleja la salida del equilibrio, mayor es la contribución del término cuadrático.

## Dos retardos de la salida en el oscilador de Duffing–Holmes

[Aguirre y Billings (1994), informe 506, p. 29](https://eprints.whiterose.ac.uk/id/eprint/79659/1/acse%20research%20report%20506.pdf#page=29) presentan un modelo identificado a partir de un oscilador con excitación periódica. Usamos la parte determinista de la ec. (29) con los coeficientes impresos.

$$
\begin{aligned}
y_k ={}& 2.0122y_{k-1} - 0.96973y_{k-2} - 0.042851y_{k-1}^3 \\
        &+ 0.044832u_{k-1} - 0.0020161u_{k-2} + 0.00031973y_{k-2}^3.
\end{aligned}
$$

Para calcular los puntos de equilibrio, fijamos la entrada en cero y sustituimos las dos salidas retardadas por $\bar y$. Así obtenemos

$$
0.04247\bar y - 0.04253127\bar y^3 = 0,
\qquad \bar y \in \{0,\ \pm\sqrt{0.04247/0.04253127}\}.
$$

Al linealizar el modelo, el orden de las operaciones es importante. Primero derivamos la ecuación del modelo con respecto a cada salida retardada. Después evaluamos ambas derivadas en $\bar y$. Para el vector de estado $(\delta y_k,\delta y_{k-1})$, obtenemos la siguiente matriz compañera y su ecuación característica.

$$
\begin{aligned}
a_1 &= 2.0122 - 3(0.042851)\bar y^2,\\
a_2 &= -0.96973 + 3(0.00031973)\bar y^2,\\
A &= \begin{bmatrix}a_1 & a_2\\1 & 0\end{bmatrix},
\qquad \lambda^2-a_1\lambda-a_2=0.
\end{aligned}
$$

La ecuación característica coincide con la ec. (30) del informe. Si hubiéramos derivado directamente el polinomio de equilibrio, solo habríamos obtenido $a_1+a_2-1$. Con ese valor no podríamos determinar los dos polos.

Como ya conocemos la estructura y los parámetros del modelo, vamos a usar `SimulateNARMAX` con `estimate_parameter=False`. Los códigos `1001` y `1002` representan los dos retardos de la salida y `2001` y `2002`, los de la entrada. Para representar un término cúbico, repetimos tres veces el código correspondiente.

Vamos a simular el modelo con dos conjuntos de condiciones iniciales, $(0{,}02,\,0{,}02)$ y $(-0{,}02,\,-0{,}02)$.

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

En el origen, un polo está dentro del círculo unitario y el otro está fuera. Por lo tanto, el origen es un punto de silla. Los otros dos puntos de equilibrio tienen los mismos polos porque ambas derivadas dependen de $\bar y^2$.

El módulo de los polos complejos conjugados es de aproximadamente $0{,}984$. Esto explica por qué las oscilaciones se atenúan tan lentamente en la siguiente simulación.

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

![Con condiciones iniciales de signos opuestos, las trayectorias se acercan a equilibrios distintos. El origen tiene un polo fuera del círculo unitario.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-04.png?raw=true)

Observa cómo un pequeño cambio en las condiciones iniciales lleva la trayectoria a otro punto de equilibrio. Como ambos equilibrios estables tienen los mismos polos, representamos ese par una sola vez en el gráfico de la derecha. Los tres valores obtenidos coinciden con los de la Tabla 2 del [informe original](https://eprints.whiterose.ac.uk/id/eprint/79659/).

Recuerda que hemos analizado la estabilidad local de los puntos de equilibrio del modelo discreto con entrada nula. La estabilidad de una órbita con excitación periódica requiere otro análisis.

Consulta la [API de análisis de modelos](../API/model-analysis.md) para conocer las tolerancias, los valores de retorno y los modelos compatibles.
