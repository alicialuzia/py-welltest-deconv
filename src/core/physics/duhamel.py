"""Módulo de Deconvolução de Duhamel no Espaço de Laplace.

Implementa a deconvolução baseada na formulação clássica de:
- Mustafa Onur & A. C. Reynolds (SPE 36554, 1998, Eq. 35 e 36)
- A. Roumboutsos & G. Stewart (SPE 18157, 1988)
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.core.math.laplace import numerical_laplace
from src.core.math.stehfest import stehfest_coefficients
from src.core.physics.bourdet import calculate_bourdet_derivative


@dataclass(frozen=True)
class DeconvolutionResult:
    """Estrutura imutável contendo os resultados da deconvolução de Duhamel."""

    t: npt.NDArray[np.float64]
    delta_p: npt.NDArray[np.float64]
    q: npt.NDArray[np.float64]
    dp_u: npt.NDArray[np.float64]
    dp_u_prime: npt.NDArray[np.float64]
    bourdet_derivative: npt.NDArray[np.float64]


def duhamel_laplace_h(
    dp_bar: float | npt.NDArray[np.float64],
    q_bar: float | npt.NDArray[np.float64],
    s: float | npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]:
    r"""Calcula a Transformada de Laplace da Pressão Unitária $\bar{H}(s)$.

    .. math::
        \bar{H}(s) = \bar{\Delta p}_u(s) = \frac{\bar{\Delta p}(s)}{s \cdot \bar{q}(s)}

    Args:
        dp_bar: Transformada de Laplace da variação de pressão $\bar{\Delta p}(s)$.
        q_bar: Transformada de Laplace da vazão $\bar{q}(s)$.
        s: Variável de Laplace.

    Returns:
        Valor de $\bar{H}(s)$.
    """
    return dp_bar / (s * q_bar)


def duhamel_laplace_h_prime(
    dp_bar: float | npt.NDArray[np.float64],
    q_bar: float | npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]:
    r"""Calcula a Transformada de Laplace da Derivada da Pressão Unitária $\bar{H}'(s)$.

    .. math::
        \bar{H}'(s) = \mathcal{L}\left\{ \frac{d\Delta p_u}{dt} \right\} = \frac{\bar{\Delta p}(s)}{\bar{q}(s)}

    Args:
        dp_bar: Transformada de Laplace da variação de pressão $\bar{\Delta p}(s)$.
        q_bar: Transformada de Laplace da vazão $\bar{q}(s)$.

    Returns:
        Valor de $\bar{H}'(s)$.
    """
    return dp_bar / q_bar


def deconvolve(
    t: npt.NDArray[np.float64],
    delta_p: npt.NDArray[np.float64],
    q: npt.NDArray[np.float64],
    n_stehfest: int = 8,
    i3_method: str = "log_linear",
) -> DeconvolutionResult:
    r"""Executa a deconvolução de Duhamel completa no espaço de Laplace com inversão de Stehfest.

    Calcula ponto a ponto para cada tempo $t_m \in t$:
    1. Os valores de Laplace $s_{j,m} = j \frac{\ln 2}{t_m}$ para $j = 1, \dots, N$.
    2. As transformadas $\bar{\Delta p}(s)$ e $\bar{q}(s)$.
    3. As razões $\bar{H}(s) = \frac{\bar{\Delta p}(s)}{s \bar{q}(s)}$ e
       $\bar{H}'(s) = \frac{\bar{\Delta p}(s)}{\bar{q}(s)}$.
    4. A inversão de Stehfest de $\Delta p_u(t)$ e $\Delta p_u'(t)$.
    5. A derivada diagnóstica de Bourdet $\Delta p_{u,\text{Bourdet}}'(t) = t \cdot \Delta p_u'(t)$.

    Args:
        t: Vetor de tempos (ordenado estritamente crescente, $t > 0$).
        delta_p: Vetor de queda de pressão $\Delta p(t) = p_i - p_{wf}(t)$.
        q: Vetor de vazões de produção $q(t)$ (stb/d).
        n_stehfest: Ordem de inversão de Stehfest (padrão $N=8$).
        i3_method: Método da cauda tardia ("log_linear" para Eq. 22 com gama [padrão], ou "linear" para Roumboutsos & Stewart).

    Returns:
        Instância de `DeconvolutionResult` com os vetores deconvolvidos.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    dp_arr = np.asarray(delta_p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)

    if len(t_arr) != len(dp_arr) or len(t_arr) != len(q_arr):
        raise ValueError("Os vetores t, delta_p e q devem ter o mesmo comprimento.")

    n = n_stehfest
    v = stehfest_coefficients(n)
    ln2 = math.log(2.0)
    m_pts = len(t_arr)

    # Matriz s de dimensões (N, M): para cada j in [1, N] e m in [1, M]
    j_vec = np.arange(1, n + 1, dtype=np.float64)[:, np.newaxis]
    s_matrix = j_vec * (ln2 / t_arr)  # shape: (N, M)
    s_flat = s_matrix.ravel()  # shape: (N * M,)

    # Transformadas de Laplace vetorizadas de alta velocidade
    dp_bar_flat = numerical_laplace(t_arr, dp_arr, s_flat, i3_method=i3_method)
    q_bar_flat = numerical_laplace(t_arr, q_arr, s_flat, i3_method=i3_method)

    dp_bar = dp_bar_flat.reshape(n, m_pts)
    q_bar = q_bar_flat.reshape(n, m_pts)

    # Razões no espaço de Laplace
    h_bar = duhamel_laplace_h(dp_bar, q_bar, s_matrix)
    h_prime_bar = duhamel_laplace_h_prime(dp_bar, q_bar)

    # Inversão de Stehfest vetorizada
    sum_h = np.tensordot(v, h_bar, axes=(0, 0))  # shape: (M,)
    sum_h_prime = np.tensordot(v, h_prime_bar, axes=(0, 0))  # shape: (M,)

    dp_u = (ln2 / t_arr) * sum_h
    dp_u_prime = (ln2 / t_arr) * sum_h_prime

    bourdet = calculate_bourdet_derivative(t_arr, dp_u_prime)

    return DeconvolutionResult(
        t=t_arr,
        delta_p=dp_arr,
        q=q_arr,
        dp_u=dp_u,
        dp_u_prime=dp_u_prime,
        bourdet_derivative=bourdet,
    )
