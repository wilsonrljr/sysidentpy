# Análise de equilíbrios e estabilidade local

Na identificação de um sistema, é comum avaliar o modelo comparando a saída simulada com a saída medida. Mas será que o modelo também consegue recuperar os pontos de equilíbrio do sistema e indicar quais deles são estáveis?

Neste exemplo, vamos identificar um modelo NARX polinomial com o FROLS. Os valores da saída usados na identificação variam entre $-0{,}342$ e $0{,}380$, mas um dos pontos de equilíbrio do sistema está em $5$. Vamos verificar se o modelo recupera esse ponto e, em seguida, aplicar a mesma análise ao oscilador de Duffing–Holmes.

Use uma versão do SysIdentPy que inclua `sysidentpy.model_analysis`. Se estiver trabalhando com o código-fonte, execute `pip install -e .` na raiz do repositório. Para instalar uma versão publicada, use o comando abaixo.

```bash
pip install sysidentpy
```

Se você já tem um modelo polinomial identificado com uma entrada e uma saída, importe as funções abaixo e vá para a [equação de equilíbrio](#equilibrium).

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

## Identificação de um modelo NARX polinomial

Vamos gerar 4.000 amostras do seguinte sistema.

$$
y_k = 0.5y_{k-1} + 0.1y_{k-1}^2 + 0.2u_{k-1} + e_k.
$$

A entrada tem distribuição uniforme em $[-1,1]$. O ruído de processo $e_k$ é gaussiano, independente, com média zero e desvio padrão $0{,}005$. A saída com ruído realimenta o sistema na amostra seguinte. Reservamos as últimas 1.000 amostras para validação.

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

Vamos considerar um atraso para a entrada e um para a saída. Com uma base polinomial de grau dois, temos seis regressores candidatos, incluindo o termo constante.

Observe que, apesar de conhecermos a equação que gerou os dados, não informamos ao FROLS quais são os três termos do modelo. O FROLS ordena os regressores e usamos o critério de informação bayesiano (BIC) para selecionar o número de termos. Os parâmetros são estimados pelo método dos mínimos quadrados.

Como o modelo tem apenas um atraso, usamos a primeira amostra da saída de validação como condição inicial. Na simulação livre, o modelo usa a própria saída simulada nos passos seguintes. Calculamos a raiz do erro quadrático médio (RMSE) a partir da segunda amostra.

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

Veja que o FROLS selecionou os três termos da equação que usamos para gerar os dados. Na saída do SysIdentPy, `x1(k-1)` corresponde a $u_{k-1}$.

## Equação de equilíbrio { #equilibrium }

Vamos manter a entrada constante em $\bar u$ e considerar o sistema sem ruído. Se a saída estiver em equilíbrio, ela se mantém em $\bar y$ a cada instante de amostragem. Substituindo todos os atrasos da saída por $\bar y$ na equação que gerou os dados, temos

$$
P(\bar y;\bar u) = F(\bar y,\bar u)-\bar y
= 0.1\bar y^2 - 0.5\bar y + 0.2\bar u = 0.
$$

$$
\bar y_\pm(\bar u) = \frac{0.5 \pm \sqrt{0.25 - 0.08\bar u}}{0.2}.
$$

Para $\bar u=0$, as raízes são $0$ e $5$. Vamos calcular agora o polinômio do **modelo identificado**. A função `equilibrium_polynomial` retorna coeficientes racionais em ordem crescente das potências de $\bar y$. Arredondamos os valores apenas para exibição.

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

Nesse caso, temos dois pontos de equilíbrio, ambos com multiplicidade 1. A função `find_equilibria` retorna cada raiz real distinta uma única vez.

Vale a pena conferir o valor de `points.status`. Se for `empty`, não há equilíbrio real para a entrada escolhida. Se for `continuum`, qualquer valor constante da saída satisfaz a equação de equilíbrio.

## Linearização e estabilidade local

Mantemos a entrada fixa e escrevemos $y_k=\bar y+\delta y_k$. Expandindo a equação original em torno de $\bar y$, obtemos

$$
\delta y_k = \lambda\,\delta y_{k-1} + O(\delta y_{k-1}^2),
\qquad
\lambda = \left.\frac{\partial F}{\partial y_{k-1}}\right|_{\bar y,\bar u}.
$$

Observe que, para calcular o multiplicador, derivamos a função $F$ em relação à saída atrasada. Se derivássemos o polinômio de equilíbrio $P$, obteríamos $\lambda-1$. Para o sistema que gerou os dados, temos $\lambda=0{,}5+0{,}2\bar y$.

O que acontece se perturbarmos um pouco a saída? Se $|\lambda|<1$, a perturbação diminui a cada passo. Se $|\lambda|>1$, ela cresce enquanto a trajetória permanece próxima do equilíbrio.

Vamos linearizar o modelo identificado em cada um dos dois pontos e comparar os resultados com os valores que calculamos para o sistema gerador.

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

| Ramo | $\bar y$ | $\bar y$ (FROLS) | $\lambda$ | $\lambda$ (FROLS) | Estabilidade local |
| --- | ---: | ---: | ---: | ---: | --- |
| Inferior | 0 | 0 | 0,5 | 0,500550 | Assintoticamente estável |
| Superior | 5 | 5,007122 | 1,5 | 1,499450 | Instável |

O modelo identificado também apresenta um equilíbrio assintoticamente estável na origem e um equilíbrio instável próximo de 5. Neste exemplo, temos apenas um polo para cada equilíbrio. Quando o modelo tem mais de um atraso na saída, precisamos analisar todos os polos. Se todos estiverem dentro do círculo unitário, o equilíbrio é localmente assintoticamente estável. Basta um polo fora do círculo para que o equilíbrio seja instável.

Os valores em `local.poles` são aproximações numéricas. Para classificar a estabilidade, `classify_stability` usa testes de Schur e leva em conta o intervalo que contém a raiz. Se houver um polo sobre o círculo unitário ou muito próximo dele, a função pode retornar `inconclusive`. Isso também pode ocorrer quando a precisão é insuficiente para concluir a análise.

## Equilíbrios em função da entrada

Até aqui, consideramos a entrada nula. Vamos repetir a análise para 25 valores constantes de entrada e verificar como os pontos de equilíbrio variam.

Neste exemplo, sempre obtemos duas raízes reais distintas. Assim, podemos comparar a menor raiz de cada modelo e, em seguida, a maior. Se o número de raízes mudar, apenas ordená-las não é suficiente para acompanhar cada ramo.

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

![Os equilíbrios estimados acompanham as duas curvas analíticas. O ramo estável passa pela faixa de treinamento e o instável fica muito acima dela.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-01.png?raw=true)

As linhas representam as soluções analíticas. Os círculos indicam os equilíbrios estáveis do modelo identificado e as cruzes, os instáveis.

A faixa sombreada no gráfico à esquerda corresponde ao intervalo de valores da saída usado na identificação. O ramo superior, mostrado à direita, está inteiramente fora dessa faixa. Como conhecemos a equação que gerou os dados, podemos verificar se o modelo recuperou esse ramo. Se tivéssemos apenas dados experimentais próximos ao ramo inferior, um RMSE baixo nessa região não seria suficiente para validar o ramo superior.

## Polos para entrada nula

Voltamos às duas linearizações em $\bar u=0$. O círculo tracejado tem raio unitário. O polo do equilíbrio inferior fica dentro do círculo e o do equilíbrio superior fica fora.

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

![Polos reais em 0,5006 e 1,4994, um dentro e outro fora do círculo unitário.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-02.png?raw=true)

## Simulação de uma pequena perturbação

Iniciamos cada simulação $0{,}01$ acima do respectivo equilíbrio e mantemos a entrada nula. Para esse modelo de primeira ordem, a aproximação linear é $\delta y_k \approx \lambda^k\delta y_0$. Vamos compará-la com a resposta em simulação livre do modelo não linear identificado ao longo de 12 passos.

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

![A perturbação decai perto de zero e cresce perto de 5,0071, onde a resposta não linear acaba superando a aproximação linear.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-03.png?raw=true)

Os dois gráficos têm escalas diferentes no eixo vertical. Perto da origem, o desvio em relação ao equilíbrio cai praticamente pela metade a cada passo. Perto de $5{,}0071$, o desvio cresce inicialmente por um fator de aproximadamente $1{,}5$ a cada passo.

No gráfico à direita, observe como as duas curvas começam a se afastar. No passo 12, o desvio é de $1{,}546$ para o modelo não linear e de $1{,}292$ para a aproximação linear. Quanto mais a saída se afasta do equilíbrio, maior a contribuição do termo quadrático.

## Dois atrasos da saída no oscilador de Duffing–Holmes

[Aguirre e Billings (1994), relatório 506, p. 29](https://eprints.whiterose.ac.uk/id/eprint/79659/1/acse%20research%20report%20506.pdf#page=29) apresentam um modelo identificado a partir de um oscilador com excitação periódica. Usamos a parte determinística da Eq. (29) com os coeficientes impressos.

$$
\begin{aligned}
y_k ={}& 2.0122y_{k-1} - 0.96973y_{k-2} - 0.042851y_{k-1}^3 \\
        &+ 0.044832u_{k-1} - 0.0020161u_{k-2} + 0.00031973y_{k-2}^3.
\end{aligned}
$$

Para calcular os pontos de equilíbrio, fazemos a entrada igual a zero e substituímos os dois atrasos da saída por $\bar y$. Assim, obtemos

$$
0.04247\bar y - 0.04253127\bar y^3 = 0,
\qquad \bar y \in \{0,\ \pm\sqrt{0.04247/0.04253127}\}.
$$

Na linearização, a ordem das operações faz diferença. Primeiro, derivamos a equação do modelo em relação a cada saída atrasada. Em seguida, avaliamos as duas derivadas em $\bar y$. Para o vetor de estado $(\delta y_k,\delta y_{k-1})$, temos a seguinte matriz companheira e a respectiva equação característica.

$$
\begin{aligned}
a_1 &= 2.0122 - 3(0.042851)\bar y^2,\\
a_2 &= -0.96973 + 3(0.00031973)\bar y^2,\\
A &= \begin{bmatrix}a_1 & a_2\\1 & 0\end{bmatrix},
\qquad \lambda^2-a_1\lambda-a_2=0.
\end{aligned}
$$

A equação característica é a mesma da Eq. (30) do relatório. Se tivéssemos derivado diretamente o polinômio de equilíbrio, teríamos apenas $a_1+a_2-1$. Com esse valor, não seria possível determinar os dois polos.

Como já conhecemos a estrutura e os parâmetros do modelo, vamos usar `SimulateNARMAX` com `estimate_parameter=False`. Os códigos `1001` e `1002` representam os dois atrasos da saída e `2001` e `2002`, os da entrada. Para representar um termo cúbico, repetimos o código correspondente três vezes.

Vamos simular o modelo com dois conjuntos de condições iniciais, $(0{,}02,\,0{,}02)$ e $(-0{,}02,\,-0{,}02)$.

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

Na origem, um dos polos está dentro do círculo unitário e o outro está fora. Temos, portanto, um ponto de sela. Nos outros dois pontos de equilíbrio, os polos são os mesmos. Isso ocorre porque as duas derivadas dependem de $\bar y^2$.

Os polos complexos conjugados têm módulo de aproximadamente $0{,}984$. Isso explica por que as oscilações decaem tão lentamente na simulação a seguir.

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

![Condições iniciais de sinais opostos levam a trajetórias que se aproximam de equilíbrios diferentes. A origem tem um polo fora do círculo unitário.](https://github.com/wilsonrljr/sysidentpy-data/blob/d1d8d978f0f8bccf9ff79fa2f84a7a68f9df71da/book/assets/equilibrium-analysis-04.png?raw=true)

Veja como uma pequena mudança nas condições iniciais leva a trajetória a outro ponto de equilíbrio. Como os dois equilíbrios estáveis têm os mesmos polos, mostramos esse par apenas uma vez no gráfico à direita. Os três valores obtidos coincidem com os apresentados na Tabela 2 do [relatório original](https://eprints.whiterose.ac.uk/id/eprint/79659/).

Vale lembrar que analisamos a estabilidade local dos pontos de equilíbrio do modelo discreto com entrada nula. A estabilidade de uma órbita com excitação periódica exige outra análise.

Consulte a [API de análise de modelos](../API/model-analysis.md) para conferir as tolerâncias, os valores de retorno e os modelos compatíveis.
