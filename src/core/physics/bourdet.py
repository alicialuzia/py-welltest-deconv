"""Módulo da Derivada Logarítmica Diagnóstica de Bourdet.

Implementa o cálculo da derivada diagnóstica para identificação de regimes de fluxo
em poços de petróleo (estocagem, transição, escoamento radial infinito - IARF),
conforme D. Bourdet et al. (SPE 12777, 1989).
"""

import numpy as np
import numpy.typing as npt


def calculate_bourdet_derivative(
    t: npt.NDArray[np.float64],
    dp_u_prime: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""Calcula a derivada diagnóstica de Bourdet a partir da derivada temporal.

    .. math::
        \Delta p_{u,\text{Bourdet}}'(t) = t \cdot \frac{d\Delta p_u}{dt}(t)

    Args:
        t: Array de tempos $t > 0$.
        dp_u_prime: Array da derivada da pressão unitária $d\Delta p_u / dt$.

    Returns:
        Array com os valores da derivada de Bourdet.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    prime_arr = np.asarray(dp_u_prime, dtype=np.float64)
    return t_arr * prime_arr


def bourdet_direct_differentiation(
    t: npt.NDArray[np.float64],
    dp: npt.NDArray[np.float64],
    l_factor: float = 0.0,
) -> npt.NDArray[np.float64]:
    r"""Calcula a derivada de Bourdet por diferenciação direta com suavização $L$.

    Para cada ponto $i$, busca o ponto à esquerda ($t_{left}$) e à direita ($t_{right}$)
    tais que $\Delta \ln t_1 = \ln(t_i / t_{left}) \ge L$ e $\Delta \ln t_2 = \ln(t_{right} / t_i) \ge L$.
    Aplica a média ponderada pelas distâncias logarítmicas:
    .. math::
        \left( t \frac{d\Delta p}{dt} \right)_i =
        \frac{ \frac{\Delta p_i - \Delta p_{left}}{\Delta \ln t_1} \Delta \ln t_2
        + \frac{\Delta p_{right} - \Delta p_i}{\Delta \ln t_2} \Delta \ln t_1 }{\Delta \ln t_1 + \Delta \ln t_2}

    Args:
        t: Array de tempos estritamente positivos (ordenado crescente).
        dp: Array de variação de pressão $\Delta p(t)$.
        l_factor: Fator de suavização logarítmica $L \in [0.0, 0.5]$ (padrão 0.0 sem suavização).

    Returns:
        Array da derivada de Bourdet diferenciada.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    dp_arr = np.asarray(dp, dtype=np.float64)
    n = len(t_arr)

    deriv = np.zeros(n, dtype=np.float64)
    ln_t = np.log(t_arr)

    for i in range(n):
        # Ponto à esquerda
        left_idx = i - 1
        while left_idx > 0 and (ln_t[i] - ln_t[left_idx]) < l_factor:
            left_idx -= 1
        left_idx = max(0, left_idx)

        # Ponto à direita
        right_idx = i + 1
        while right_idx < n - 1 and (ln_t[right_idx] - ln_t[i]) < l_factor:
            right_idx += 1
        right_idx = min(n - 1, right_idx)

        if left_idx == i and right_idx > i:
            # Ponto inicial (diferença avançada)
            dln = ln_t[right_idx] - ln_t[i]
            deriv[i] = (dp_arr[right_idx] - dp_arr[i]) / dln if dln > 0 else 0.0
        elif right_idx == i and left_idx < i:
            # Ponto final (diferença atrasada)
            dln = ln_t[i] - ln_t[left_idx]
            deriv[i] = (dp_arr[i] - dp_arr[left_idx]) / dln if dln > 0 else 0.0
        elif left_idx < i < right_idx:
            # Ponto intermediário (algoritmo de Bourdet ponderado)
            dln1 = ln_t[i] - ln_t[left_idx]
            dln2 = ln_t[right_idx] - ln_t[i]

            m1 = (dp_arr[i] - dp_arr[left_idx]) / dln1
            m2 = (dp_arr[right_idx] - dp_arr[i]) / dln2

            deriv[i] = (m1 * dln2 + m2 * dln1) / (dln1 + dln2)
        else:
            deriv[i] = 0.0

    return deriv
