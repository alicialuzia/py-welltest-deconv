"""Módulo de Inversão Numérica de Laplace pelo Algoritmo de Stehfest.

Implementa a fórmula de Stehfest (1970) para inversão numérica da transformada
de Laplace no domínio real, essencial para o cálculo da pressão unitária e derivada
na análise de testes de poços (PTA).
"""

import math
from collections.abc import Callable
from typing import overload

import numpy as np
import numpy.typing as npt


def stehfest_coefficients(n: int = 8) -> npt.NDArray[np.float64]:
    r"""Calcula os coeficientes exatos $V_k$ para o algoritmo de Stehfest.

    A fórmula para os coeficientes com $N$ par e $k \in [1, N]$ é dada por:
    .. math::
        V_k = (-1)^{\frac{N}{2} + k} \sum_{j=\lfloor \frac{k+1}{2} \rfloor}^{\min(k, \frac{N}{2})}
        \frac{j^{\frac{N}{2}} (2j)!}{\left(\frac{N}{2} - j\right)! \, j! \, (j - 1)! \, (k - j)! \, (2j - k)!}

    Args:
        n: Ordem de Stehfest (deve ser um inteiro par positivo, tipicamente entre 4 e 16).

    Returns:
        Array numpy de dimensão (n,) contendo os pesos $V_1, V_2, \dots, V_n$.

    Raises:
        ValueError: Se $n$ for ímpar ou menor que 2.
    """
    if n <= 0 or n % 2 != 0:
        raise ValueError(f"A ordem de Stehfest N deve ser um inteiro par positivo. Recebido: {n}")

    half_n = n // 2
    v = np.zeros(n, dtype=np.float64)

    for k in range(1, n + 1):
        j_min = (k + 1) // 2
        j_max = min(k, half_n)
        sum_val = 0.0

        for j in range(j_min, j_max + 1):
            num = (j**half_n) * math.factorial(2 * j)
            den = (
                math.factorial(half_n - j)
                * math.factorial(j)
                * math.factorial(j - 1)
                * math.factorial(k - j)
                * math.factorial(2 * j - k)
            )
            sum_val += num / den

        sign = -1.0 if (half_n + k) % 2 != 0 else 1.0
        v[k - 1] = sign * sum_val

    return v


@overload
def stehfest_invert(
    f_laplace: Callable[[npt.NDArray[np.float64] | float], npt.NDArray[np.float64] | float],
    t: float,
    n: int = 8,
) -> float: ...


@overload
def stehfest_invert(
    f_laplace: Callable[[npt.NDArray[np.float64] | float], npt.NDArray[np.float64] | float],
    t: npt.NDArray[np.float64],
    n: int = 8,
) -> npt.NDArray[np.float64]: ...


def stehfest_invert(
    f_laplace: Callable[[npt.NDArray[np.float64] | float], npt.NDArray[np.float64] | float],
    t: float | npt.NDArray[np.float64],
    n: int = 8,
) -> float | npt.NDArray[np.float64]:
    r"""Inverte numericamente uma função no espaço de Laplace para o domínio do tempo.

    A aproximação no tempo é calculada por:
    .. math::
        f(t) \approx \frac{\ln(2)}{t} \sum_{k=1}^N V_k \bar{f}\left( k \frac{\ln(2)}{t} \right)

    Args:
        f_laplace: Função que recebe $s$ (escalar ou array) e retorna $\bar{f}(s)$.
        t: Tempo(s) $t > 0$ em que se deseja avaliar $f(t)$. Pode ser float ou array.
        n: Parâmetro de Stehfest (padrão $N=8$).

    Returns:
        Valor(es) de $f(t)$ invertido(s), no mesmo formato de entrada de $t$.

    Raises:
        ValueError: Se qualquer valor de $t$ for menor ou igual a zero.
    """
    v = stehfest_coefficients(n)
    ln2 = math.log(2.0)

    is_scalar = np.isscalar(t)
    t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))

    if np.any(t_arr <= 0.0):
        raise ValueError("O algoritmo de Stehfest requer tempos estritamente positivos (t > 0).")

    # Matriz de pontos s_k: shape (N, len(t_arr))
    # Para cada k in [1, N]: s_k = k * ln(2) / t
    k_vec = np.arange(1, n + 1, dtype=np.float64)[:, np.newaxis]
    s_matrix = k_vec * (ln2 / t_arr)

    # Avalia f_laplace de forma vetorizada ou iterativa
    try:
        f_vals = np.asarray(f_laplace(s_matrix), dtype=np.float64)
        if f_vals.shape != s_matrix.shape:
            # Fallback caso a função não suporte matriz 2D diretamente
            f_vals = np.zeros_like(s_matrix)
            for i in range(n):
                f_vals[i, :] = f_laplace(s_matrix[i, :])
    except Exception:
        f_vals = np.zeros_like(s_matrix)
        for i in range(n):
            f_vals[i, :] = f_laplace(s_matrix[i, :])

    # Multiplica pelos pesos V_k e soma sobre k
    # v shape: (N,), f_vals shape: (N, len(t))
    sum_terms = np.tensordot(v, f_vals, axes=(0, 0))  # shape: (len(t),)
    result = (ln2 / t_arr) * sum_terms

    if is_scalar:
        return float(result[0])
    return result
