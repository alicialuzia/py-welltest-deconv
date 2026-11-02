"""Módulo de Transformada Numérica de Laplace para Análise de Testes de Poços.

Implementa as integrais I1, I2 e I3 conforme a teoria seminal de:
- Mustafa Onur & A. C. Reynolds (SPE 36554, 1998)
- A. Roumboutsos & G. Stewart (SPE 18157, 1988)
"""

import math
from typing import overload

import numpy as np
import numpy.typing as npt
from scipy.special import exp1, gamma, gammainc, gammaincc

__all__ = [
    "calculate_i1",
    "calculate_i2",
    "calculate_i3_linear",
    "calculate_i3_log_linear",
    "calculate_i3_loglinear",
    "numerical_laplace",
    "upper_incomplete_gamma",
]


def calculate_i1(
    t1: float,
    f1: float,
    t2: float,
    f2: float,
    s: float | npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]:
    r"""Calcula a integral de Laplace precoce $I_1(s)$ para o intervalo $t \in [0, t_1]$.

    Assume um modelo de potência $f(t) = \alpha_0 t^{\beta_0}$ (SPE 36554, Eq. 13-14):
    .. math::
        \beta_0 = \frac{\ln(f_2 / f_1)}{\ln(t_2 / t_1)}, \quad \alpha_0 = \frac{f_1}{t_1^{\beta_0}}
        I_1(s) = \frac{\alpha_0}{s^{\beta_0 + 1}} \Gamma(\beta_0 + 1) P(\beta_0 + 1, \, s t_1)

    onde $P(a, x)$ é a função gama incompleta regularizada inferior (`scipy.special.gammainc`).

    Args:
        t1: Primeiro ponto de tempo ($t_1 > 0$).
        f1: Primeiro valor da função ($f(t_1)$).
        t2: Segundo ponto de tempo ($t_2 > t_1$).
        f2: Segundo valor da função ($f(t_2)$).
        s: Variável da transformada de Laplace (escalar ou array).

    Returns:
        Valor de $I_1(s)$.
    """
    s_arr = np.asarray(s, dtype=np.float64)
    is_scalar = np.isscalar(s)

    # Casos limites de valores nulos ou negativos
    if f1 <= 0.0 or f2 <= 0.0 or t1 <= 0.0 or t2 <= t1:
        if f1 == 0.0 and f2 == 0.0:
            return 0.0 if is_scalar else np.zeros_like(s_arr)
        # Se for constante f1 == f2
        if f1 == f2 and f1 > 0.0:
            res = (f1 / s_arr) * (1.0 - np.exp(-s_arr * t1))
            return float(res) if is_scalar else res
        return 0.0 if is_scalar else np.zeros_like(s_arr)

    # Caso f1 == f2 (ex: constante)
    if math.isclose(f1, f2, rel_tol=1e-12):
        res = (f1 / s_arr) * (1.0 - np.exp(-s_arr * t1))
        return float(res) if is_scalar else res

    # Cálculo dos expoentes alfa0 e beta0
    beta0 = math.log(f2 / f1) / math.log(t2 / t1)
    alpha0 = f1 / (t1**beta0)

    # Se beta0 + 1 <= 0, gama pode ser indefinida ou negativa
    if beta0 + 1.0 <= 0.0:
        return 0.0 if is_scalar else np.zeros_like(s_arr)

    # I1(s) = (alpha0 / s^(beta0 + 1)) * Gamma(beta0 + 1) * gammainc(beta0 + 1, s * t1)
    # Note: gammainc do SciPy já é regularizado: gammainc(a, x) = gamma_inc(a, x) / Gamma(a)
    gamma_factor = gamma(beta0 + 1.0)
    inc_gamma = gammainc(beta0 + 1.0, s_arr * t1)

    result = (alpha0 / (s_arr ** (beta0 + 1.0))) * gamma_factor * inc_gamma

    if is_scalar:
        return float(result)
    return result


def calculate_i2(
    t: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    s: float | npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]:
    r"""Calcula a integral intermediária $I_2(s)$ por interpolação linear por partes.

    Implementa a Eq. 5 do artigo SPE 36554 (Mustafa Onur & Reynolds, 1998):
    .. math::
        I_2(s) = \sum_{i=1}^{N-1} \left[ \frac{f_i e^{-s t_i}}{s}
        + \frac{d_i (e^{-s t_i} - e^{-s t_{i+1}})}{s^2} - \frac{f_{i+1} e^{-s t_{i+1}}}{s} \right]

    onde $d_i = \frac{f_{i+1} - f_i}{t_{i+1} - t_i}$.

    Args:
        t: Array de tempos amostrados de $t_1$ a $t_N$ (estritamente crescente).
        f: Array de valores da função $f_1$ a $f_N$.
        s: Variável de Laplace (escalar ou array).

    Returns:
        Valor de $I_2(s)$.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    is_scalar = np.isscalar(s)

    n_points = len(t_arr)
    if n_points < 2:
        return 0.0 if is_scalar else np.zeros_like(s_arr)

    ti = t_arr[:-1]
    tip1 = t_arr[1:]
    fi = f_arr[:-1]
    fip1 = f_arr[1:]

    dt = tip1 - ti
    df = fip1 - fi
    d = df / dt

    # Vetorização sobre s:
    # Se s for 1D com M elementos, geramos matrizes para operar broadcast
    if s_arr.ndim == 0:
        s_val = float(s_arr)
        exp_ti = np.exp(-s_val * ti)
        exp_tip1 = np.exp(-s_val * tip1)

        term1 = (fi * exp_ti) / s_val
        term2 = (d * (exp_ti - exp_tip1)) / (s_val**2)
        term3 = (fip1 * exp_tip1) / s_val

        return float(np.sum(term1 + term2 - term3))

    # Caso s seja array de dimensão >= 1:
    # ti, tip1, fi, fip1 têm shape (N-1,)
    # s_arr tem shape (M,)
    # Usamos broadcasting: ti shape (1, N-1), s_arr shape (M, 1)
    s_col = s_arr[:, np.newaxis]
    ti_row = ti[np.newaxis, :]
    tip1_row = tip1[np.newaxis, :]
    fi_row = fi[np.newaxis, :]
    fip1_row = fip1[np.newaxis, :]
    d_row = d[np.newaxis, :]

    exp_ti = np.exp(-s_col * ti_row)
    exp_tip1 = np.exp(-s_col * tip1_row)

    term1 = (fi_row * exp_ti) / s_col
    term2 = (d_row * (exp_ti - exp_tip1)) / (s_col**2)
    term3 = (fip1_row * exp_tip1) / s_col

    result = np.sum(term1 + term2 - term3, axis=1)
    return result


def upper_incomplete_gamma(
    a: float,
    x: float | npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]:
    r"""Calcula a função gama incompleta superior $\Gamma(a, x) = \int_x^\infty t^{a-1} e^{-t} dt$.

    Suporta $x > 0$ e qualquer $a \in \mathbb{R}$ (incluindo $a \le 0$), necessária para
    a equação log-linear (22) do artigo SPE 36554 (Mustafa Onur & A. C. Reynolds, 1998, p. 270).

    Para $a > 0$:
    .. math::
        \Gamma(a, x) = \Gamma(a) \cdot Q(a, x) = \text{gamma}(a) \cdot \text{gammaincc}(a, x)

    Para $a = 0$:
    .. math::
        \Gamma(0, x) = E_1(x) = \int_x^\infty \frac{e^{-t}}{t} dt = \text{exp1}(x)

    Para $a < 0$, aplica a relação de recorrência exata da função gama:
    .. math::
        \Gamma(a, x) = \frac{\Gamma(a+1, x) - x^a e^{-x}}{a}

    Args:
        a: Parâmetro de forma da função gama (qualquer número real).
        x: Limite inferior de integração ($x \ge 0$).

    Returns:
        Valor de $\Gamma(a, x)$ (escalar ou array correspondente ao formato de x).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    is_scalar = np.isscalar(x)

    # Proteção de underflow para x grande (x > 700 => e^(-x) underflows em float64)
    x_safe = np.where(x_arr > 700.0, 700.0, np.maximum(x_arr, 0.0))

    if a > 0.0:
        res = gammaincc(a, x_safe) * gamma(a)
    elif abs(a) < 1e-15:
        res = exp1(x_safe)
    else:
        # Translação inteira de a até o intervalo [0, 1)
        k = int(np.ceil(-a))
        a_target = a + k
        if abs(a_target) < 1e-15:
            curr = exp1(x_safe)
        else:
            curr = gammaincc(a_target, x_safe) * gamma(a_target)

        exp_neg_x = np.exp(-x_safe)
        for j in range(k, 0, -1):
            z_minus_1 = a + j - 1.0
            term = np.exp(z_minus_1 * np.log(np.maximum(x_safe, 1e-300))) * exp_neg_x
            curr = (curr - term) / z_minus_1
        res = curr

    # Máscara de underflow para x > 700 e casos limite x <= 0
    res = np.where(
        (x_arr > 700.0) | (x_arr <= 0.0),
        np.where(x_arr <= 0.0, gamma(a) if a > 0.0 else np.nan, 0.0),
        res,
    )
    res = np.where(np.isnan(res) & (x_arr > 700.0), 0.0, res)

    if is_scalar:
        return float(res)
    return res


def calculate_i3_loglinear(
    t: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    s: float | npt.NDArray[np.float64],
    n_points_tail: int = 5,
) -> float | npt.NDArray[np.float64]:
    r"""Calcula a cauda assintótica tardia $I_3(s)$ via extrapolação log-linear (SPE 36554, Eq. 21-22).

    Implementa a solução log-linear com função gama de Mustafa Onur & A. C. Reynolds (1998, p. 270, Eq. 21-22):
    .. math::
        \ln[f_{\text{ext}}(t)] = b \ln(t) + \ln(a) \quad \text{para } t \ge t_N \quad \text{(Eq. 21)}
        I_3(s) = \frac{a}{s^{b+1}} \Gamma(b+1, \, s t_N) \quad \text{(Eq. 22)}

    onde os coeficientes $a$ e $b$ são obtidos por regressão linear de mínimos quadrados
    sobre os últimos pontos do teste $(\ln t_i, \ln f_i)$ no intervalo $[t_{N-4}, t_N]$.

    Args:
        t: Array de tempos amostrados de $t_1$ a $t_N$.
        f: Array de valores amostrados da função $f_1$ a $f_N$.
        s: Variável da transformada de Laplace (escalar ou array).
        n_points_tail: Quantidade de pontos finais para regressão (padrão 5, conforme artigo e planilha).

    Returns:
        Valor(es) de $I_3(s)$.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    is_scalar = np.isscalar(s)

    n_tail = min(len(t_arr), n_points_tail)
    t_tail = t_arr[-n_tail:]
    f_tail = f_arr[-n_tail:]
    t_n = float(t_arr[-1])

    # Se todos os pontos finais forem nulos ou negativos (ex: vazão no fechamento/buildup)
    if np.all(f_tail <= 0.0):
        return 0.0 if is_scalar else np.zeros_like(s_arr)

    # Filtrar pontos positivos
    pos_mask = (f_tail > 0.0) & (t_tail > 0.0)
    if np.count_nonzero(pos_mask) < 2:
        f_n = float(f_arr[-1])
        if f_n > 0.0:
            res = (f_n / s_arr) * np.exp(-s_arr * t_n)
            return float(res) if is_scalar else res
        return 0.0 if is_scalar else np.zeros_like(s_arr)

    x_log = np.log(t_tail[pos_mask])
    y_log = np.log(f_tail[pos_mask])

    slope, intercept = np.polyfit(x_log, y_log, 1)
    b = float(slope)
    a = float(np.exp(intercept))

    alpha = b + 1.0
    x_val = s_arr * t_n

    # I3(s) = (a / s^(b+1)) * Gamma(b+1, s * t_N)
    gamma_part = upper_incomplete_gamma(alpha, x_val)
    result = (a / (s_arr ** alpha)) * gamma_part
    result = np.where(np.isnan(result) | (x_val > 700.0), 0.0, result)

    if is_scalar:
        return float(result)
    return result


# Alias para maior comodidade e compatibilidade de nomenclatura
calculate_i3_log_linear = calculate_i3_loglinear


def calculate_i3_linear(
    t_prev: float,
    f_prev: float,
    t_n: float,
    f_n: float,
    s: float | npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]:
    r"""Calcula a cauda tardia $I_3(s)$ via Solução 2 Linear (Roumboutsos & Stewart, 1988).

    Implementa a extrapolação linear no final do teste (SPE 18157, Eq. 17-18):
    .. math::
        f_{ext}(t) = f_N + m(t - t_N), \quad m = \frac{f_N - f_{N-1}}{t_N - t_{N-1}}
        I_3(s) = e^{-s t_N} \left( \frac{f_N}{s} + \frac{m}{s^2} \right)

    Garante imunidade total a erros de função gama quando a inclinação $m \le 0$.

    Args:
        t_prev: Penúltimo tempo amostrado ($t_{N-1}$).
        f_prev: Penúltimo valor amostrado ($f_{N-1}$).
        t_n: Último tempo amostrado ($t_N$).
        f_n: Último valor amostrado ($f_N$).
        s: Variável de Laplace (escalar ou array).

    Returns:
        Valor de $I_3(s)$.
    """
    s_arr = np.asarray(s, dtype=np.float64)
    is_scalar = np.isscalar(s)

    dt = t_n - t_prev
    m = (f_n - f_prev) / dt if dt > 0.0 else 0.0

    exp_st = np.exp(-s_arr * t_n)
    result = exp_st * ((f_n / s_arr) + (m / (s_arr**2)))

    if is_scalar:
        return float(result)
    return result


@overload
def numerical_laplace(
    t: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    s: float,
    i3_method: str = "log_linear",
) -> float: ...


@overload
def numerical_laplace(
    t: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    s: npt.NDArray[np.float64],
    i3_method: str = "log_linear",
) -> npt.NDArray[np.float64]: ...


def numerical_laplace(
    t: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    s: float | npt.NDArray[np.float64],
    i3_method: str = "log_linear",
) -> float | npt.NDArray[np.float64]:
    r"""Executa a Transformada Numérica de Laplace completa $\bar{f}(s) = I_1(s) + I_2(s) + I_3(s)$.

    Args:
        t: Vetor de tempos amostrados (ordenado crescente).
        f: Vetor de valores amostrados da função.
        s: Ponto(s) no espaço de Laplace em que a transformada será calculada.
        i3_method: Método de cauda tardia ("log_linear" para Eq. 22 com gama [padrão] ou "linear" para Roumboutsos & Stewart).

    Returns:
        Valor(es) de $\bar{f}(s)$ correspondente(s).
    """
    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    is_scalar = np.isscalar(s)

    if len(t_arr) < 2:
        raise ValueError("São necessários pelo menos 2 pontos temporais para a transformada.")

    # 1. Integral precoce I1(s)
    t1, f1 = t_arr[0], f_arr[0]
    t2, f2 = t_arr[1], f_arr[1]
    i1 = calculate_i1(t1, f1, t2, f2, s_arr)

    # 2. Integral intermediária I2(s)
    i2 = calculate_i2(t_arr, f_arr, s_arr)

    # 3. Integral tardia I3(s)
    method = i3_method.lower().strip()
    if method in ("log_linear", "loglinear", "gamma", "gama", "log_linear_gamma", "eq22", "eq_22"):
        i3 = calculate_i3_loglinear(t_arr, f_arr, s_arr)
    elif method in ("linear", "roumboutsos_stewart"):
        t_prev, f_prev = t_arr[-2], f_arr[-2]
        t_n, f_n = t_arr[-1], f_arr[-1]
        i3 = calculate_i3_linear(t_prev, f_prev, t_n, f_n, s_arr)
    else:
        raise ValueError(
            f"Método de cauda tardia I3 '{i3_method}' não reconhecido. "
            f"Opções disponíveis: 'log_linear' (Eq. 22 com gama - padrão) ou 'linear' (Roumboutsos & Stewart)."
        )

    total = i1 + i2 + i3

    if is_scalar:
        return float(total)
    return total
