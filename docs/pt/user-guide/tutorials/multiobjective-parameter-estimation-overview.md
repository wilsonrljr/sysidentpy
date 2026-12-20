# Estimação Multiobjetivo de Parâmetros - Visão Geral

Exemplo criado por Gabriel Bueno Leandro, Samir Milani Martins e Wilson Rocha Lacerda Junior

> **Procurando mais detalhes sobre modelos NARMAX?**
> Para informações abrangentes sobre modelos, métodos e uma grande variedade de exemplos e benchmarks implementados no SysIdentPy, confira nosso livro:
> [*Nonlinear System Identification and Forecasting: Theory and Practice With SysIdentPy*](https://sysidentpy.org/book/0%20-%20Preface/)
>
> Este livro oferece uma orientação aprofundada para apoiar o seu trabalho com o SysIdentPy.

A estimação multiobjetivo de parâmetros representa uma mudança de paradigma fundamental na forma como abordamos o problema de ajuste de parâmetros para modelos NARMAX. Em vez de buscar um único conjunto de valores de parâmetros que ajuste o modelo de forma ótima aos dados, abordagens multiobjetivo visam identificar um conjunto de soluções de parâmetros, conhecido como frente de Pareto, que fornece um compromisso entre objetivos conflitantes. Esses objetivos frequentemente abrangem um espectro de critérios de desempenho do modelo, como qualidade de ajuste, complexidade do modelo e robustez.

## Referência

**Para mais informações, consulte a referência: https://doi.org/10.1080/00207170601185053**.


## Caso de uso: Conversor Buck

<div style="text-align: justify"> Um conversor buck é um tipo de conversor CC/CC que reduz a tensão (enquanto aumenta a corrente) de sua entrada (fonte) para sua saída (carga). Ele é semelhante a um conversor boost (elevador) e é um tipo de fonte de alimentação chaveada (SMPS) que tipicamente contém pelo menos dois semicondutores (um diodo e um transistor, embora conversores buck modernos substituam o diodo por um segundo transistor usado para retificação síncrona) e pelo menos um elemento de armazenamento de energia, um capacitor, um indutor ou ambos combinados. </div>


```python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.multiobjective_parameter_estimation import AILS
from sysidentpy.model_analysis import find_equilibria, linearize
from sysidentpy.basis_function import Polynomial
from sysidentpy.parameter_estimation import LeastSquares
from sysidentpy.utils import get_index_from_regressor_code, results_general
from sysidentpy.utils.plotting import plot_results
from sysidentpy.metrics import root_relative_squared_error
from sysidentpy.utils.narmax_tools import set_weights
```

## Comportamento Dinâmico


```python
df_train = pd.read_csv(
    r"https://raw.githubusercontent.com/wilsonrljr/sysidentpy-data/refs/heads/main/datasets/buck/buck_id.csv"
)
df_valid = pd.read_csv(
    r"https://raw.githubusercontent.com/wilsonrljr/sysidentpy-data/refs/heads/main/datasets/buck/buck_valid.csv"
)

# Plotting the measured output (identification and validation data)
plt.figure(1)
plt.title("Output")
plt.plot(df_train.sampling_time, df_train.y, label="Identification", linewidth=1.5)
plt.plot(df_valid.sampling_time, df_valid.y, label="Validation", linewidth=1.5)
plt.xlabel("Samples")
plt.ylabel("Voltage")
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_data.png?raw=true)


```python
# Plotando a entrada medida (dados de identificação e validação)
plt.figure(2)
plt.title("Input")
plt.plot(df_train.sampling_time, df_train.input, label="Identification", linewidth=1.5)
plt.plot(df_valid.sampling_time, df_valid.input, label="Validation", linewidth=1.5)
plt.ylim(2.1, 2.6)
plt.ylabel("u")
plt.xlabel("Samples")
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_input_data.png?raw=true)


## Função Estática do Conversor Buck

O ciclo de trabalho, representado pelo símbolo $D$, é definido como a razão entre o tempo em que o sistema permanece ligado ($T_{on}$) e o tempo total do ciclo de operação ($T$). Matematicamente, isso pode ser expresso como $D=\frac{T_{on}}{T}$. O complemento do ciclo de trabalho, representado por $D'$, é definido como a razão entre o tempo em que o sistema permanece desligado ($T_{off}$) e o tempo total do ciclo de operação ($T$), podendo ser expresso como $D'=\frac{T_{off}}{T}$.

A tensão de carga ($V_o$) está relacionada à tensão da fonte ($V_d$) pela equação $V_o = D\cdot V_d = (1 - D')\cdot V_d$. Para este conversor em particular, sabe-se que $D' = \frac{\bar{u} - 1}{3}$, o que significa que a função estática deste sistema pode ser derivada teoricamente como:

$V_o = \frac{4V_d}{3} - \frac{V_d}{3}\cdot \bar{u}$

Se assumirmos que a tensão da fonte $V_d$ é igual a 24 V, podemos reescrever a expressão acima como:

$V_o = (4 - \bar{u})\cdot 8$


```python
# Dados estáticos
Vd = 24
Uo = np.linspace(0, 4, 50)
Yo = (4 - Uo) * Vd / 3
Uo = Uo.reshape(-1, 1)
Yo = Yo.reshape(-1, 1)
plt.figure(3)
plt.title("Buck Converter Static Curve")
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{y}$")
plt.plot(Uo, Yo, linewidth=1.5, linestyle="-", marker="o")
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_static_data.png?raw=true)


## Ganho Estático do Conversor Buck

O ganho de um conversor Buck é uma medida de como sua tensão de saída varia em resposta a alterações na tensão de entrada. Matematicamente, o ganho pode ser calculado como a derivada da função estática do conversor, que descreve a relação entre suas tensões de entrada e saída.

Neste caso, a função estática do conversor Buck é dada pela equação:

$V_o = (4 - \bar{u})\cdot 8$

Tomando a derivada dessa equação em relação a $\hat{u}$, obtemos que o ganho do conversor Buck é igual a −8. Em outras palavras, para cada unidade de aumento na tensão de entrada $\hat{u}$, a tensão de saída $V_o$ diminuirá em 8 unidades.

Assim, $gain = V_o' = -8$.


```python
# Definindo o ganho
gain = -8 * np.ones(len(Uo)).reshape(-1, 1)
plt.figure(3)
plt.title("Buck Converter Static Gain")
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{gain}$")
plt.plot(Uo, gain, linewidth=1.5, label="gain", linestyle="-", marker="o")
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_static_gain.png?raw=true)


## Construindo um modelo dinâmico usando a abordagem mono-objetivo


```python
x_train = df_train.input.values.reshape(-1, 1)
y_train = df_train.y.values.reshape(-1, 1)
x_valid = df_valid.input.values.reshape(-1, 1)
y_valid = df_valid.y.values.reshape(-1, 1)

basis_function = Polynomial(degree=2)
estimator = LeastSquares()
model = FROLS(
    order_selection=True,
    n_info_values=8,
    ylag=2,
    xlag=2,
    info_criteria="aic",
    estimator=estimator,
    basis_function=basis_function,
)

model.fit(X=x_train, y=y_train)
```


## Algoritmo Affine Information Least Squares (AILS)

O AILS é um algoritmo de estimação multiobjetivo de parâmetros, baseado em um conjunto de pares de informação afim. A abordagem multiobjetivo proposta no artigo mencionado e implementada no SysIdentPy leva a um problema de otimização multiobjetivo convexo, que pode ser resolvido pelo AILS. O AILS é um esquema do tipo LeastSquares, não iterativo, para encontrar as soluções de conjunto de Pareto para o problema multiobjetivo.

Assim, com a estrutura do modelo definida (usaremos a obtida acima com os dados dinâmicos), é possível estimar os parâmetros utilizando a abordagem multiobjetivo.

As informações sobre função estática e ganho estático, além dos habituais dados dinâmicos de entrada/saída, podem ser usadas para construir o par de informações afins para estimar os parâmetros do modelo. Podemos modelar a função de custo como:

$$
\gamma(\hat\theta) = w_1\cdot J_{LS}(\hat{\theta}) + w_2\cdot J_{SF}(\hat{\theta}) + w_3\cdot J_{SG}(\hat{\theta})
$$


## Estimação multiobjetivo de parâmetros considerando 3 objetivos diferentes: erro de predição, função estática e ganho estático


```python
mo_estimator = AILS(final_model=model.final_model)
w = set_weights(static_function=True, static_gain=True)
```

Cada coluna de `w` define um candidato. As linhas de pesos correspondem ao erro dinâmico, à função estática e ao ganho estático. As linhas de `J` apresentam o erro dinâmico, o ganho estático e a função estática. Os rótulos abaixo seguem essas duas ordens.

```python
J, E, theta, HR, QR, position = mo_estimator.estimate(
    X=x_train, y=y_train, gain=gain, y_static=Yo, X_static=Uo, weighing_matrix=w
)
result = {
    "w_ls": w[0],
    "w_sf": w[1],
    "w_sg": w[2],
    "J_ls": J[0],
    "J_sg": J[1],
    "J_sf": J[2],
    "norm": E,
}
pd.DataFrame(result)
```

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
      <th>w_ls</th>
      <th>w_sf</th>
      <th>w_sg</th>
      <th>J_ls</th>
      <th>J_sg</th>
      <th>J_sf</th>
      <th>norm</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.006842</td>
      <td>0.990080</td>
      <td>0.003078</td>
      <td>1.000000</td>
      <td>0.000221</td>
      <td>0.000192</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.007573</td>
      <td>0.990080</td>
      <td>0.002347</td>
      <td>0.999994</td>
      <td>0.000260</td>
      <td>0.000227</td>
      <td>0.999994</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.008382</td>
      <td>0.990080</td>
      <td>0.001538</td>
      <td>0.999989</td>
      <td>0.000305</td>
      <td>0.000267</td>
      <td>0.999989</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.009277</td>
      <td>0.990080</td>
      <td>0.000642</td>
      <td>0.999983</td>
      <td>0.000357</td>
      <td>0.000313</td>
      <td>0.999983</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.006842</td>
      <td>0.894495</td>
      <td>0.098663</td>
      <td>1.000000</td>
      <td>0.000151</td>
      <td>0.000194</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>2290</th>
      <td>0.659632</td>
      <td>0.006842</td>
      <td>0.333527</td>
      <td>0.999591</td>
      <td>0.148367</td>
      <td>0.227220</td>
      <td>0.999591</td>
    </tr>
    <tr>
      <th>2291</th>
      <td>0.730119</td>
      <td>0.006842</td>
      <td>0.263039</td>
      <td>0.999556</td>
      <td>0.210169</td>
      <td>0.320997</td>
      <td>0.999556</td>
    </tr>
    <tr>
      <th>2292</th>
      <td>0.808139</td>
      <td>0.006842</td>
      <td>0.185020</td>
      <td>0.999518</td>
      <td>0.306480</td>
      <td>0.467090</td>
      <td>0.999519</td>
    </tr>
    <tr>
      <th>2293</th>
      <td>0.894495</td>
      <td>0.006842</td>
      <td>0.098663</td>
      <td>0.999483</td>
      <td>0.464688</td>
      <td>0.703347</td>
      <td>0.999483</td>
    </tr>
    <tr>
      <th>2294</th>
      <td>0.990080</td>
      <td>0.006842</td>
      <td>0.003078</td>
      <td>0.999461</td>
      <td>0.886286</td>
      <td>0.996664</td>
      <td>0.999462</td>
    </tr>
  </tbody>
</table>
<p>2295 rows × 7 columns</p>
</div>

Comece pela última combinação de pesos. O AILS devolve os coeficientes na ordem do espaço de regressores. Alinhe os códigos e índices do modelo antes de prever ou exibir os termos. Os valores originais de ERR pertencem à ordem de seleção do FROLS.

```python
model.theta = theta[-1].reshape(-1, 1)
model.final_model = mo_estimator.final_model
model.pivv = get_index_from_regressor_code(model.regressor_code, model.final_model)
yhat = model.predict(X=x_valid, y=y_valid)
rrse = root_relative_squared_error(y_valid, yhat)
r = pd.DataFrame(results_general(model, input_names=["u"]))
r
```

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
      <th>name</th>
      <th>coef</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>8.889340</td>
    </tr>
    <tr>
      <th>1</th>
      <td>y(k-1)</td>
      <td>-0.351993</td>
    </tr>
    <tr>
      <th>2</th>
      <td>y(k-2)</td>
      <td>0.526703</td>
    </tr>
    <tr>
      <th>3</th>
      <td>u(k-1)</td>
      <td>-2.233941</td>
    </tr>
    <tr>
      <th>4</th>
      <td>y(k-1)^2</td>
      <td>0.282325</td>
    </tr>
    <tr>
      <th>5</th>
      <td>y(k-1)y(k-2)</td>
      <td>-0.521134</td>
    </tr>
    <tr>
      <th>6</th>
      <td>y(k-1)u(k-1)</td>
      <td>0.137639</td>
    </tr>
    <tr>
      <th>7</th>
      <td>y(k-2)^2</td>
      <td>0.255931</td>
    </tr>
  </tbody>
</table>
</div>

### Os resultados dinâmicos para esse $\theta$ escolhido são

```python
plot_results(y=y_valid, yhat=yhat, n=1000)
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_dynamic_results.png?raw=true)

### Restrição afim de ganho

Em cada ponto de referência, `QR @ model.theta` avalia o modelo na saída fornecida. De modo semelhante, `HR @ model.theta` usa o ganho fornecido. A comparação com as referências mede quanto o ajuste satisfaz as duas restrições. Para obter a curva de equilíbrios e sua inclinação, é preciso resolver a equação de ponto fixo.

```python
plt.figure(4)
plt.title("Gain")
plt.plot(
    Uo,
    gain,
    linewidth=1.5,
    linestyle="-",
    marker="o",
    label="Buck converter static gain",
)
plt.plot(
    Uo,
    HR @ model.theta,
    linestyle="-",
    marker="^",
    linewidth=1.5,
    label="Affine gain constraint",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{g}$")
plt.ylim(-16, 0)
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_static_gain_results.png?raw=true)

### Restrição afim da função estática

```python
plt.figure(5)
plt.title("Static Curve")
plt.plot(Uo, Yo, linewidth=1.5, label="Static curve", linestyle="-", marker="o")
plt.plot(
    Uo,
    QR @ model.theta,
    linewidth=1.5,
    label="Affine static constraint",
    linestyle="-",
    marker="^",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{y}$")
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_static_function_results.png?raw=true)

### Seleção do candidato de menor norma

Para estes dados, `position` vale 2144. O AILS calcula a norma euclidiana dos custos antes de normalizar cada linha de `J`. O índice corresponde a uma linha de `theta` e a uma coluna de `w`.

```python
model.theta = theta[position].reshape(-1, 1)
model.final_model = mo_estimator.final_model
model.pivv = get_index_from_regressor_code(model.regressor_code, model.final_model)
yhat = model.predict(X=x_valid, y=y_valid)
rrse = root_relative_squared_error(y_valid, yhat)
r = pd.DataFrame(results_general(model, input_names=["u"]))
print(r)

plot_results(y=y_valid, yhat=yhat, n=1000)
plt.figure(4)
plt.title("Gain")
plt.plot(
    Uo,
    gain,
    linewidth=1.5,
    linestyle="-",
    marker="o",
    label="Buck converter static gain",
)
plt.plot(
    Uo,
    HR @ model.theta,
    linestyle="-",
    marker="^",
    linewidth=1.5,
    label="Affine gain constraint",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{g}$")
plt.ylim(-16, 0)
plt.legend()
plt.show()
plt.figure(5)
plt.title("Static Curve")
plt.plot(Uo, Yo, linewidth=1.5, label="Static curve", linestyle="-", marker="o")
plt.plot(
    Uo,
    QR @ model.theta,
    linewidth=1.5,
    label="Affine static constraint",
    linestyle="-",
    marker="^",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{y}$")
plt.legend()
plt.show()
```

    name      coef
    0             1  8.894447
    1        y(k-1) -0.352500
    2        y(k-2)  0.526795
    3        u(k-1) -2.235951
    4      y(k-1)^2  0.282324
    5  y(k-1)y(k-2) -0.521122
    6  y(k-1)u(k-1)  0.137792
    7      y(k-2)^2  0.255922

![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_result_mo_1.png?raw=true)


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_mo_static_gain_1.png?raw=true)


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_static_curve_mo_1.png?raw=true)


Você também pode plotar as soluções de Pareto-set

```python
plt.figure(6)
ax = plt.axes(projection="3d")
ax.plot3D(J[0, :], J[1, :], J[2, :], "o", linewidth=0.1)
ax.set_title("Pareto-set solutions", fontsize=15)
ax.set_xlabel("$J_{ls}$", fontsize=10)
ax.set_ylabel("$J_{sg}$", fontsize=10)
ax.set_zlabel("$J_{sf}$", fontsize=10)
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/pareto_set_solutions_1.png?raw=true)


## Detalhando o AILS

O modelo NARX polinomial construído usando a abordagem mono-objetivo possui a seguinte estrutura:

$$
y(k) = \theta_1 y(k-1) + \theta_2 y(k-2) + \theta_3 u(k-1) y(k-1) + \theta_4 + \theta_5 y(k-1)^2 + \theta_6 u(k-1) + \theta_7 y(k-2)y(k-1) + \theta_8 y(k-2)^2
$$

O objetivo ao usar a informação de função estática e ganho estático no cenário multiobjetivo é estimar o vetor $\hat{\theta}$ com base em:

$$
[w_{LS}\Psi^T\Psi + w_{SF}(QR)^T(QR) + w_{SG}(HR)^T(HR)]\hat\theta = w_{LS}\Psi^T y + w_{SF}(QR)^T\overline{y} + w_{SG}(HR)^T\overline{g}
$$

A matriz $\Psi$ é construída usando a abordagem usual de modelagem dinâmica mono-objetivo no SysIdentPy. Entretanto, ainda é necessário encontrar as matrizes Q, H e R. O AILS possui métodos para calcular todas essas matrizes. Basicamente, para isso, $q_i^T$ é primeiro estimado:

$$
q_i^T =
\begin{bmatrix}
1 & \overline{y_i} & \overline{u_i} & \overline{y_i}^2 & \cdots & \overline{y_i}^l &  F_{yu} & \overline{u_i}^2 & \cdots & \overline{u_i}^l
\end{bmatrix}
$$

onde $F_{yu}$ representa todos os monômios não lineares no modelo que estão relacionados a $y(k)$ e $u(k)$, e $l$ é o maior grau de não linearidade no modelo para termos de entrada e saída. Para um modelo com grau de não linearidade igual a 2, podemos obter:

$$
q_i^T =
\begin{bmatrix}
1 & \overline{y_i} & \overline{u_i} & \overline{y_i}^2 & \overline{u_i}\:\overline{y_i} & \overline{u_i}^2
\end{bmatrix}
$$

É possível codificar a matriz $q_i^T$ de forma que ela siga a codificação de modelo definida no SysIdentPy. Para isso, 0 é considerado como constante, $y_i$ igual a 1 e $u_i$ igual a 2. O número de colunas indica o grau de não linearidade do sistema e o número de linhas reflete o número de termos:

$$
q_i =
\begin{bmatrix}
0 & 0\\
1 & 0\\
2 & 0\\
1 & 1\\
2 & 1\\
2 & 2\\
\end{bmatrix}
=
\begin{bmatrix}
1 \\
\overline{y_i}\\
\overline{u_i}\\
\overline{y_i}^2\\
\overline{u_i}\:\overline{y_i}\\
\overline{u_i}^2\\
\end{bmatrix}
$$

Por fim, o resultado pode ser facilmente obtido usando o método `regressor_space` do SysIdentPy.


```python
from sysidentpy.narmax_base import RegressorDictionary

object_qit = RegressorDictionary(xlag=1, ylag=1)
codes = object_qit.regressor_space(n_inputs=1) // 1000
print(codes)
```

    [[0 0]
     [1 0]
     [2 0]
     [1 1]
     [2 1]
     [2 2]]

Cada linha lista os fatores de um possível monômio. Para a estrutura ajustada, `build_linear_mapping` devolve o mapeamento $R$ e os expoentes dos monômios presentes no modelo. Em um ponto de referência $(\bar y_i,\bar u_i)$ com ganho $g_i$, as linhas de $Q$ e $H$ são

$$
Q_i = q_i^T,\qquad H_i = \frac{\partial q_i^T}{\partial u} + g_i \frac{\partial q_i^T}{\partial y}.
$$

Para o termo $yu$, essas entradas valem $\bar y_i\bar u_i$ e $\bar y_i+\bar u_i g_i$, respectivamente. Os resíduos estáticos são $\bar y_i-Q_iR\theta$ e $g_i-H_iR\theta$.

```python
R, qit = mo_estimator.build_linear_mapping()
print("R matrix:")
print(R)
print("qit matrix:")
print(qit)
```

    R matrix:
    [[1 0 0 0 0 0 0 0]
     [0 1 1 0 0 0 0 0]
     [0 0 0 1 0 0 0 0]
     [0 0 0 0 1 1 0 1]
     [0 0 0 0 0 0 1 0]]
    qit matrix:
    [[0 0]
     [1 0]
     [0 1]
     [2 0]
     [1 1]]

As colunas de `R` seguem a ordem de `final_model` após a estimação. Cada linha de `qit` contém os expoentes da saída e da entrada, respectivamente.

## Validação

A seguinte estrutura de modelo será usada para validar a abordagem:

$$
y(k) = \theta_1 y(k-1) + \theta_2 y(k-2) + \theta_3 + \theta_4 u(k-1) + \theta_5 u(k-1)^2 + \theta_6 u(k-2)u(k-1)+\theta_7 u(k-2) + \theta_8 u(k-2)^2
$$

$$
\therefore
$$

$$
final\_model =
\begin{bmatrix}
1001 & 0\\
1002 & 0\\
0 & 0\\
2001 & 0\\
2001 & 2001\\
2002 & 2001\\
2002 & 0\\
2002 & 2002
\end{bmatrix}
$$

Definindo em código:


```python
final_model = np.array(
    [
        [1001, 0],
        [1002, 0],
        [0, 0],
        [2001, 0],
        [2001, 2001],
        [2002, 2001],
        [2002, 0],
        [2002, 2002],
    ]
)
final_model
```


    array([[1001,    0],
           [1002,    0],
           [   0,    0],
           [2001,    0],
           [2001, 2001],
           [2002, 2001],
           [2002,    0],
           [2002, 2002]])


```python
mult2 = AILS(final_model=final_model)
```

Use um único candidato com pesos de 0,3612343 para o erro dinâmico, 0,2838959 para a função estática e 0,3548699 para o ganho estático. Com a normalização habilitada, cada custo não nulo e a norma são divididos pelo próprio máximo. Por isso, os quatro valores exibidos são iguais a um.

```python
w = np.array([[0.3612343], [0.2838959], [0.3548699]])
J, E, theta, HR, QR, position = mult2.estimate(
    y=y_train, X=x_train, gain=gain, y_static=Yo, X_static=Uo, weighing_matrix=w
)
result = {
    "w_ls": w[0],
    "w_sf": w[1],
    "w_sg": w[2],
    "J_ls": J[0],
    "J_sg": J[1],
    "J_sf": J[2],
    "norm": E,
}
pd.DataFrame(result)
```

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
      <th>w_ls</th>
      <th>w_sf</th>
      <th>w_sg</th>
      <th>J_ls</th>
      <th>J_sg</th>
      <th>J_sf</th>
      <th>norm</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.361234</td>
      <td>0.283896</td>
      <td>0.35487</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>

Resultados dinâmicos

```python
model.theta = theta[position].reshape(-1, 1)
model.final_model = mult2.final_model
model.pivv = get_index_from_regressor_code(model.regressor_code, model.final_model)
yhat = model.predict(X=x_valid, y=y_valid)
rrse = root_relative_squared_error(y_valid, yhat)
r = pd.DataFrame(results_general(model, input_names=["u"]))
r
```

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
      <th>name</th>
      <th>coef</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>1.428678</td>
    </tr>
    <tr>
      <th>1</th>
      <td>y(k-1)</td>
      <td>0.551472</td>
    </tr>
    <tr>
      <th>2</th>
      <td>y(k-2)</td>
      <td>0.404490</td>
    </tr>
    <tr>
      <th>3</th>
      <td>u(k-1)</td>
      <td>-12.605489</td>
    </tr>
    <tr>
      <th>4</th>
      <td>u(k-2)</td>
      <td>12.257300</td>
    </tr>
    <tr>
      <th>5</th>
      <td>u(k-1)^2</td>
      <td>8.327401</td>
    </tr>
    <tr>
      <th>6</th>
      <td>u(k-1)u(k-2)</td>
      <td>-11.415741</td>
    </tr>
    <tr>
      <th>7</th>
      <td>u(k-2)^2</td>
      <td>3.084612</td>
    </tr>
  </tbody>
</table>
</div>


```python
plot_results(y=y_valid, yhat=yhat, n=1000)
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_mo_results_2.png?raw=true)


Ganho estático


Nesta estrutura de validação, $F(y,u)$ é linear em $y$ e cada entrada da malha tem um único equilíbrio. Em $y^*=F(y^*,u)$, a diferenciação implícita fornece o ganho local quando $1-F_y\ne0$.

$$
\frac{dy^*}{du}=\frac{F_u}{1-F_y}
=\frac{\sum_j b_j}{1-\sum_j a_j}.
$$

Os coeficientes $a_j$ e $b_j$ são as derivadas em relação a cada atraso da saída e da entrada. Em 4 V, a restrição afim vale −8,026 V/V e a inclinação da curva de equilíbrios vale −8,584 V/V. Esse ponto está fora da faixa de identificação dinâmica de 2,19 a 2,52 V. Em modelos com vários equilíbrios, selecione o ramo explicitamente.

```python
def buck_incremental_gain(model, commands):
    slopes = []
    for command in commands.ravel():
        root = find_equilibria(model, input_value=command).values.item()
        local = linearize(model, equilibrium=root, input_value=command)
        slopes.append(
            local.input_coefficients[0].sum() / (1 - local.output_coefficients.sum())
        )
    return np.array(slopes)


plt.figure(7)
plt.title("Gain")
plt.plot(
    Uo,
    gain,
    linewidth=1.5,
    linestyle="-",
    marker="o",
    label="Buck converter static gain",
)
plt.plot(
    Uo,
    HR @ model.theta,
    linestyle="-",
    marker="^",
    linewidth=1.5,
    label="Affine gain constraint",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{g}$")
plt.plot(Uo, buck_incremental_gain(model, Uo), label="Equilibrium slope", linewidth=2)
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_static_gain_mo_2.png?raw=true)


Função estática


```python
plt.figure(8)
plt.title("Static Curve")
plt.plot(Uo, Yo, linewidth=1.5, label="Static curve", linestyle="-", marker="o")
plt.plot(
    Uo,
    QR @ model.theta,
    linewidth=1.5,
    label="Affine static constraint",
    linestyle="-",
    marker="^",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{y}$")
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_static_curve_mo_2.png?raw=true)


Soluções Pareto-set


```python
plt.figure(9)
ax = plt.axes(projection="3d")
ax.plot3D(J[0, :], J[1, :], J[2, :], "o", linewidth=0.1)
ax.set_title("Optimum pareto-curve", fontsize=15)
ax.set_xlabel("$J_{ls}$", fontsize=10)
ax.set_ylabel("$J_{sg}$", fontsize=10)
ax.set_zlabel("$J_{sf}$", fontsize=10)
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_pareto_2.png?raw=true)


```python
theta[position, :]
```


    array([  1.42867821,   0.5514725 ,   0.40449005, -12.60548864,
            12.25729956,   8.3274006 , -11.41574122,   3.08461198])


A tabela a seguir mostra os resultados reportados em `IniciacaoCientifica2007` e aqueles obtidos com a implementação do SysIdentPy:

| Theta       | SysIdentPy   | IniciacaoCientifica2007       |
|-------------|--------------|-------------------------------|
| $\theta_1$  | 0.55147250    | 0.549144                      |
| $\theta_2$  | 0.40449005   | 0.408028                      |
| $\theta_3$  | 1.42867821   | 1.45097                       |
| $\theta_4$  | -12.60548864 | -12.55788                     |
| $\theta_5$  | 8.32740060   | 8.1516315                     |
| $\theta_6$  | -11.41574122 | -11.09728                     |
| $\theta_7$  | 12.25729956  | 12.215782                     |
| $\theta_8$  | 3.08461198   | 2.9319577                     |

onde:

$$
E_{Scilab} = 17.426613
$$

e:

$$
E_{Python} = 17.474866
$$

As tabelas de comparação seguem a ordem dos termos da equação de validação. Os coeficientes ajustados seguem `model.final_model`. As normas apresentadas para o Python usam os custos antes da normalização.


```python
R, qit = mult2.build_linear_mapping()
print("R matrix:")
print(R)
print("qit matrix:")
print(qit)
```

    R matrix:
    [[1 0 0 0 0 0 0 0]
     [0 1 1 0 0 0 0 0]
     [0 0 0 1 1 0 0 0]
     [0 0 0 0 0 1 1 1]]
    qit matrix:
    [[0 0]
     [1 0]
     [0 1]
     [0 2]]

O modelo de validação tem quatro monômios estáticos, $1$, $y$, $u$ e $u^2$.

## Otimização biobjetivo

### Caso de uso aplicado ao conversor Buck CC-CC usando como objetivos a informação da curva estática e o erro de predição (dinâmico)


```python
bi_objective = AILS(
    static_function=True, static_gain=False, final_model=final_model, normalize=True
)
```

O valor de $\theta$ com o menor erro quadrático médio obtido através da rotina em Scilab foi:

$$
W_{LS} = 0.9931126
$$

e:

$$
W_{SF} = 0.0068874
$$


```python
w = np.zeros((2, 2000))
w[0, :] = np.logspace(-0.01, -6, num=2000, base=2.71)
w[1, :] = np.ones(2000) - w[0, :]
J, E, theta, HR, QR, position = bi_objective.estimate(
    y=y_train, X=x_train, y_static=Yo, X_static=Uo, weighing_matrix=w
)
result = {"w_ls": w[0], "w_sf": w[1], "J_ls": J[0], "J_sf": J[1], "norm": E}
pd.DataFrame(result)
```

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
      <th>w_ls</th>
      <th>w_sf</th>
      <th>J_ls</th>
      <th>J_sf</th>
      <th>norm</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.990080</td>
      <td>0.009920</td>
      <td>0.990863</td>
      <td>1.000000</td>
      <td>0.990939</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.987127</td>
      <td>0.012873</td>
      <td>0.990865</td>
      <td>0.987032</td>
      <td>0.990939</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.984182</td>
      <td>0.015818</td>
      <td>0.990867</td>
      <td>0.974307</td>
      <td>0.990939</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.981247</td>
      <td>0.018753</td>
      <td>0.990870</td>
      <td>0.961803</td>
      <td>0.990940</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.978320</td>
      <td>0.021680</td>
      <td>0.990873</td>
      <td>0.949509</td>
      <td>0.990941</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>1995</th>
      <td>0.002555</td>
      <td>0.997445</td>
      <td>0.999993</td>
      <td>0.000072</td>
      <td>0.999993</td>
    </tr>
    <tr>
      <th>1996</th>
      <td>0.002547</td>
      <td>0.997453</td>
      <td>0.999994</td>
      <td>0.000072</td>
      <td>0.999994</td>
    </tr>
    <tr>
      <th>1997</th>
      <td>0.002540</td>
      <td>0.997460</td>
      <td>0.999996</td>
      <td>0.000071</td>
      <td>0.999996</td>
    </tr>
    <tr>
      <th>1998</th>
      <td>0.002532</td>
      <td>0.997468</td>
      <td>0.999998</td>
      <td>0.000071</td>
      <td>0.999998</td>
    </tr>
    <tr>
      <th>1999</th>
      <td>0.002525</td>
      <td>0.997475</td>
      <td>1.000000</td>
      <td>0.000070</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
<p>2000 rows × 5 columns</p>
</div>


```python
model.theta = theta[position].reshape(-1, 1)
model.final_model = bi_objective.final_model
model.pivv = get_index_from_regressor_code(model.regressor_code, model.final_model)
yhat = model.predict(X=x_valid, y=y_valid)
rrse = root_relative_squared_error(y_valid, yhat)
r = pd.DataFrame(results_general(model, input_names=["u"]))
r
```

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
      <th>name</th>
      <th>coef</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>1.387257</td>
    </tr>
    <tr>
      <th>1</th>
      <td>y(k-1)</td>
      <td>0.549409</td>
    </tr>
    <tr>
      <th>2</th>
      <td>y(k-2)</td>
      <td>0.408040</td>
    </tr>
    <tr>
      <th>3</th>
      <td>u(k-1)</td>
      <td>-12.514664</td>
    </tr>
    <tr>
      <th>4</th>
      <td>u(k-2)</td>
      <td>12.226939</td>
    </tr>
    <tr>
      <th>5</th>
      <td>u(k-1)^2</td>
      <td>8.117129</td>
    </tr>
    <tr>
      <th>6</th>
      <td>u(k-1)u(k-2)</td>
      <td>-11.046648</td>
    </tr>
    <tr>
      <th>7</th>
      <td>u(k-2)^2</td>
      <td>2.904258</td>
    </tr>
  </tbody>
</table>
</div>


```python
plot_results(y=y_valid, yhat=yhat, n=1000)
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_mo_3.png?raw=true)


```python
plt.figure(10)
plt.title("Static Curve")
plt.plot(Uo, Yo, linewidth=1.5, label="Static curve", linestyle="-", marker="o")
plt.plot(
    Uo,
    QR @ model.theta,
    linewidth=1.5,
    label="Affine static constraint",
    linestyle="-",
    marker="^",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{y}$")
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_static_curve_mo_3.png?raw=true)


```python
plt.figure(11)
plt.title("Costs Functions")
plt.plot(J[1, :], J[0, :], "o")
plt.xlabel("Static Curve Information")
plt.ylabel("Prediction Error")
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_pareto_mo_3.png?raw=true)


onde o melhor $\theta$ estimado é

| Theta       | SysIdentPy   | IniciacaoCientifica2007  |
|-------------|--------------|--------------------------|
| $\theta_1$  | 0.54940883   | 0.5494135                |
| $\theta_2$  | 0.40803995   | 0.4080312                |
| $\theta_3$  | 1.38725684   | 3.3857601                |
| $\theta_4$  | -12.51466377 | -12.513688               |
| $\theta_5$  | 8.11712898   | 8.116575                 |
| $\theta_6$  | -11.04664791 | -11.04592                |
| $\theta_7$  | 12.22693907  | 12.227184                |
| $\theta_8$  | 2.90425844   | 2.9038468                |

onde:

$$
E_{Scilab} = 17.408934
$$

e:

$$
E_{Python} = 17.408933
$$

## Estimação multiobjetivo de parâmetros

### Caso de uso considerando 2 objetivos diferentes: erro de predição e ganho estático


```python
bi_objective_gain = AILS(
    static_function=False, static_gain=True, final_model=final_model, normalize=False
)
```

O valor de $\theta$ com o menor erro quadrático médio obtido através da rotina em Scilab foi:

$$
W_{LS} = 0.9931126
$$

e:

$$
W_{SG} = 0.0068874
$$


```python
w = np.zeros((2, 2000))
w[0, :] = np.logspace(0, -6, num=2000, base=2.71)
w[1, :] = np.ones(2000) - w[0, :]
J, E, theta, HR, QR, position = bi_objective_gain.estimate(
    X=x_train, y=y_train, gain=gain, y_static=Yo, X_static=Uo, weighing_matrix=w
)
result = {"w_ls": w[0], "w_sg": w[1], "J_ls": J[0], "J_sg": J[1], "norm": E}
pd.DataFrame(result)
```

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
      <th>w_ls</th>
      <th>w_sg</th>
      <th>J_ls</th>
      <th>J_sg</th>
      <th>norm</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>17.407256</td>
      <td>3.579463e+01</td>
      <td>39.802865</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.997012</td>
      <td>0.002988</td>
      <td>17.407528</td>
      <td>2.109260e-01</td>
      <td>17.408806</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.994033</td>
      <td>0.005967</td>
      <td>17.407540</td>
      <td>2.082067e-01</td>
      <td>17.408785</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.991063</td>
      <td>0.008937</td>
      <td>17.407559</td>
      <td>2.056636e-01</td>
      <td>17.408774</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.988102</td>
      <td>0.011898</td>
      <td>17.407585</td>
      <td>2.031788e-01</td>
      <td>17.408771</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>1995</th>
      <td>0.002555</td>
      <td>0.997445</td>
      <td>17.511596</td>
      <td>3.340081e-07</td>
      <td>17.511596</td>
    </tr>
    <tr>
      <th>1996</th>
      <td>0.002547</td>
      <td>0.997453</td>
      <td>17.511596</td>
      <td>3.320125e-07</td>
      <td>17.511596</td>
    </tr>
    <tr>
      <th>1997</th>
      <td>0.002540</td>
      <td>0.997460</td>
      <td>17.511597</td>
      <td>3.300289e-07</td>
      <td>17.511597</td>
    </tr>
    <tr>
      <th>1998</th>
      <td>0.002532</td>
      <td>0.997468</td>
      <td>17.511598</td>
      <td>3.280571e-07</td>
      <td>17.511598</td>
    </tr>
    <tr>
      <th>1999</th>
      <td>0.002525</td>
      <td>0.997475</td>
      <td>17.511599</td>
      <td>3.260972e-07</td>
      <td>17.511599</td>
    </tr>
  </tbody>
</table>
<p>2000 rows × 5 columns</p>
</div>


```python
model.theta = theta[position].reshape(-1, 1)
model.final_model = bi_objective_gain.final_model
model.pivv = get_index_from_regressor_code(model.regressor_code, model.final_model)
yhat = model.predict(X=x_valid, y=y_valid)
rrse = root_relative_squared_error(y_valid, yhat)
r = pd.DataFrame(results_general(model, input_names=["u"]))
r
```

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
      <th>name</th>
      <th>coef</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>1.485252</td>
    </tr>
    <tr>
      <th>1</th>
      <td>y(k-1)</td>
      <td>0.549398</td>
    </tr>
    <tr>
      <th>2</th>
      <td>y(k-2)</td>
      <td>0.408056</td>
    </tr>
    <tr>
      <th>3</th>
      <td>u(k-1)</td>
      <td>-12.580661</td>
    </tr>
    <tr>
      <th>4</th>
      <td>u(k-2)</td>
      <td>12.209548</td>
    </tr>
    <tr>
      <th>5</th>
      <td>u(k-1)^2</td>
      <td>8.168626</td>
    </tr>
    <tr>
      <th>6</th>
      <td>u(k-1)u(k-2)</td>
      <td>-11.121719</td>
    </tr>
    <tr>
      <th>7</th>
      <td>u(k-2)^2</td>
      <td>2.945485</td>
    </tr>
  </tbody>
</table>
</div>


```python
plot_results(y=y_valid, yhat=yhat, n=1000)
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_mo_4.png?raw=true)


```python
plt.figure(12)
plt.title("Gain")
plt.plot(
    Uo,
    gain,
    linewidth=1.5,
    linestyle="-",
    marker="o",
    label="Buck converter static gain",
)
plt.plot(
    Uo,
    HR @ model.theta,
    linestyle="-",
    marker="^",
    linewidth=1.5,
    label="Affine gain constraint",
)
plt.xlabel("$\\bar{u}$")
plt.ylabel("$\\bar{g}$")
plt.plot(Uo, buck_incremental_gain(model, Uo), label="Equilibrium slope", linewidth=2)
plt.legend()
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/6e7178e93806d195f9eb82e6e3afb2ff422b9900/book/assets/buck_static_gain_mo_4.png?raw=true)


```python
plt.figure(11)
plt.title("Costs Functions")
plt.plot(J[1, :], J[0, :], "o")
plt.xlabel("Gain Information")
plt.ylabel("Prediction Error")
plt.show()
```


![png](https://github.com/wilsonrljr/sysidentpy-data/blob/4085901293ba5ed5674bb2911ef4d1fa20f3438d/book/assets/buck_pareto_mo_4.png?raw=true)


sendo o $\theta$ selecionado:

| Theta       | SysIdentPy    | IniciacaoCientifica2007   |
|-------------|---------------|---------------------------|
| $\theta_1$  | 0.54939785    | 0.54937289                |
| $\theta_2$  | 0.40805603    | 0.40810168                |
| $\theta_3$  | 1.48525191    | 1.48663719                |
| $\theta_4$  | -12.58066075  | -12.58127183              |
| $\theta_5$  | 8.16862622    | 8.16780294                |
| $\theta_6$  | -11.12171900  | -11.11998621              |
| $\theta_7$  | 12.20954840   | 12.20927355               |
| $\theta_8$  | 2.94548504    | 2.9446532                 |

onde:

$$
E_{Scilab} =  17.408997
$$

e:

$$
E_{Python} = 17.408771
$$

## Informações adicionais

Os métodos de informação estática devolvem a matriz de regressores, sua matriz de Gram e o produto da transposta pelo vetor de referência. O índice 0 retorna `QR` ou `HR`. O índice 1 retorna a matriz de Gram correspondente.

$(QR)^T(QR)$

```python
bi_objective_gain.build_static_function_information(Uo, Yo)[1]
```


    array([[   50.        ,   800.        ,   800.        ,   100.        ,
              100.        ,   269.3877551 ,   269.3877551 ,   269.3877551 ],
           [  800.        , 17240.81632653, 17240.81632653,  1044.89795918,
             1044.89795918,  2089.79591837,  2089.79591837,  2089.79591837],
           [  800.        , 17240.81632653, 17240.81632653,  1044.89795918,
             1044.89795918,  2089.79591837,  2089.79591837,  2089.79591837],
           [  100.        ,  1044.89795918,  1044.89795918,   269.3877551 ,
              269.3877551 ,   816.32653061,   816.32653061,   816.32653061],
           [  100.        ,  1044.89795918,  1044.89795918,   269.3877551 ,
              269.3877551 ,   816.32653061,   816.32653061,   816.32653061],
           [  269.3877551 ,  2089.79591837,  2089.79591837,   816.32653061,
              816.32653061,  2638.54142407,  2638.54142407,  2638.54142407],
           [  269.3877551 ,  2089.79591837,  2089.79591837,   816.32653061,
              816.32653061,  2638.54142407,  2638.54142407,  2638.54142407],
           [  269.3877551 ,  2089.79591837,  2089.79591837,   816.32653061,
              816.32653061,  2638.54142407,  2638.54142407,  2638.54142407]])


$(HR)^T(HR)$


```python
bi_objective_gain.build_static_gain_information(Uo, Yo, gain)[1]
```


    array([[    0.        ,     0.        ,     0.        ,     0.        ,
                0.        ,     0.        ,     0.        ,     0.        ],
           [    0.        ,  3200.        ,  3200.        ,  -400.        ,
             -400.        , -1600.        , -1600.        , -1600.        ],
           [    0.        ,  3200.        ,  3200.        ,  -400.        ,
             -400.        , -1600.        , -1600.        , -1600.        ],
           [    0.        ,  -400.        ,  -400.        ,    50.        ,
               50.        ,   200.        ,   200.        ,   200.        ],
           [    0.        ,  -400.        ,  -400.        ,    50.        ,
               50.        ,   200.        ,   200.        ,   200.        ],
           [    0.        , -1600.        , -1600.        ,   200.        ,
              200.        ,  1077.55102041,  1077.55102041,  1077.55102041],
           [    0.        , -1600.        , -1600.        ,   200.        ,
              200.        ,  1077.55102041,  1077.55102041,  1077.55102041],
           [    0.        , -1600.        , -1600.        ,   200.        ,
              200.        ,  1077.55102041,  1077.55102041,  1077.55102041]])
