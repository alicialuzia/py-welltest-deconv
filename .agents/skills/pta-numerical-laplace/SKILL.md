---
name: pta-numerical-laplace
description: >-
  Procedimentos e formulações para cálculo das integrais de Laplace I1, I2 e I3 (SPE 36554, SPE 18157)
  e inversão numérica de Stehfest na análise de testes de poços. Use esta skill ao implementar,
  refatorar ou testar os módulos matemáticos e físicos em src/core/math e src/core/physics.
---

# Transformada Numérica de Laplace & Deconvolução PTA

Esta skill consolida os passos de implementação das equações dos artigos **SPE 36554** e **SPE 18157**.

## 1. Decomposição no Espaço de Laplace (SPE 36554, Eq. 2)

A transformada de uma série temporal amostrada $f(t)$ para a variável complexa $s$ é particionada em:
$$\bar{f}(s) = I_1(s) + I_2(s) + I_3(s)$$

### 1.1 Integral Precoce $I_1(s)$ (Eq. 13 e 14)
Para o intervalo inicial $t \in [0, t_1]$, assume-se $f(t) = \alpha_0 t^{\beta_0}$:
- Inclinação logarítmica: $\beta_0 = \frac{\ln(f_2 / f_1)}{\ln(t_2 / t_1)}$
- Coeficiente: $\alpha_0 = \frac{f_1}{t_1^{\beta_0}}$
- Integral analítica:
  $$I_1(s) = \frac{\alpha_0}{s^{\beta_0 + 1}} \Gamma(\beta_0 + 1) \cdot P(\beta_0 + 1, \, s t_1)$$
- **Implementação:** Usar `scipy.special.gammainc(beta0 + 1, s * t1) * scipy.special.gamma(beta0 + 1)`.

### 1.2 Integral Intermediária $I_2(s)$ (Eq. 5)
Interpolação linear por segmentos entre cada ponto $i$ e $i+1$:
$$I_2(s) = \sum_{i=1}^{N-1} \left[ \frac{f_i e^{-s t_i}}{s} + \frac{d_i (e^{-s t_i} - e^{-s t_{i+1}})}{s^2} - \frac{f_{i+1} e^{-s t_{i+1}}}{s} \right]$$
onde $d_i = \frac{f_{i+1} - f_i}{t_{i+1} - t_i}$.

### 1.3 Extrapolação Tardia $I_3(s)$ (SPE 18157, Eq. 17 e 18 - Solução 2 Linear)
Para evitar quebras com inclinação negativa na cauda ($m \le 0$), adota-se a extrapolação linear:
$$f_{ext}(t) = f_N + m(t - t_N), \quad m = \frac{f_N - f_{N-1}}{t_N - t_{N-1}}$$
$$I_3(s) = e^{-s t_N} \left( \frac{f_N}{s} + \frac{m}{s^2} \right)$$
*Imune a erros numéricos (`#NUM!`) e não requer funções gama complexas na cauda.*

---

## 2. Inversão Numérica de Stehfest

Dada uma função no espaço de Laplace $\bar{F}(s)$, a função no tempo é calculada por:
$$F(t) \approx \frac{\ln(2)}{t} \sum_{k=1}^N V_k \bar{F}\left( k \frac{\ln(2)}{t} \right)$$

### Coeficientes de Stehfest $V_k$
Para $N$ par (típico $N=8$):
$$V_k = (-1)^{\frac{N}{2} + k} \sum_{j=\lfloor \frac{k+1}{2} \rfloor}^{\min(k, \frac{N}{2})} \frac{j^{\frac{N}{2}} (2j)!}{\left(\frac{N}{2} - j\right)! \, j! \, (j - 1)! \, (k - j)! \, (2j - k)!}$$

---

## 3. Deconvolução de Duhamel (SPE 36554, Eq. 35 e 36)

- **Pressão Unitária:**
  $$\bar{\Delta p}_u(s) = \frac{\bar{\Delta p}(s)}{s \cdot \bar{q}(s)}$$
  $$\Delta p_u(t) = \mathcal{L}^{-1}\left\{ \bar{\Delta p}_u(s) \right\}$$

- **Derivada da Pressão Unitária:**
  $$\mathcal{L}\left\{ \frac{d\Delta p_u}{dt} \right\} = \frac{\bar{\Delta p}(s)}{\bar{q}(s)}$$
  $$\Delta p_{u,\text{Bourdet}}'(t) = t \cdot \mathcal{L}^{-1}\left\{ \frac{\bar{\Delta p}(s)}{\bar{q}(s)} \right\}$$
