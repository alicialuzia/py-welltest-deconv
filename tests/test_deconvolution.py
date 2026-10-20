"""Testes unitários para o Motor de Deconvolução de Duhamel e Derivada de Bourdet.

Baseado em:
- Mustafa Onur & A. C. Reynolds (SPE 36554, 1998, Eq. 35-36)
- A. Roumboutsos & G. Stewart (SPE 18157, 1988)
- D. Bourdet et al. (SPE 12777, 1989)
"""

import numpy as np

from src.core.physics.bourdet import calculate_bourdet_derivative
from src.core.physics.duhamel import (
    deconvolve,
    duhamel_laplace_h,
    duhamel_laplace_h_prime,
)


def test_analytical_constant_rate_deconvolution():
    """Teste 1 Obrigatório: Para vazão constante q = 800, dp_u(t) = dp(t) / 800 analiticamente."""
    q_constant = 800.0
    t_arr = np.geomspace(0.001, 24.0, 50)

    # Pressão com comportamento típico de poço (estocagem + transição + IARF)
    # Delta p(t) = 800 * (0.05 * ln(1 + 100 * t) + 0.1 * t / (1 + 10 * t))
    dp_u_exact = 0.05 * np.log(1.0 + 100.0 * t_arr) + 0.1 * t_arr / (1.0 + 10.0 * t_arr)
    dp_arr = q_constant * dp_u_exact
    q_arr = np.full_like(t_arr, q_constant)

    # Executa a deconvolução numérica
    result = deconvolve(t=t_arr, delta_p=dp_arr, q=q_arr, n_stehfest=8)

    # A pressão unitária deconvolvida dp_u(t) deve coincidir com dp(t) / 800
    # com erro relativo < 1.0% nos pontos intermediários
    np.testing.assert_allclose(result.dp_u, dp_u_exact, rtol=0.01)


def test_duhamel_laplace_functions():
    """Valida as fórmulas H_bar(s) = dp_bar / (s * q_bar) e H'_bar(s) = dp_bar / q_bar."""
    dp_bar = 100.0
    q_bar = 50.0
    s = 2.0

    # H_bar(s) = dp_bar / (s * q_bar) = 100 / (2 * 50) = 1.0
    h_val = duhamel_laplace_h(dp_bar, q_bar, s)
    assert h_val == 1.0

    # H'_bar(s) = dp_bar / q_bar = 100 / 50 = 2.0
    h_prime_val = duhamel_laplace_h_prime(dp_bar, q_bar)
    assert h_prime_val == 2.0


def test_bourdet_derivative_scaling():
    """Valida que a derivada de Bourdet é o produto do tempo pela derivada temporal."""
    t_arr = np.array([0.1, 1.0, 10.0])
    dp_u_prime = np.array([5.0, 0.5, 0.05])

    bourdet = calculate_bourdet_derivative(t=t_arr, dp_u_prime=dp_u_prime)
    expected = t_arr * dp_u_prime  # [0.5, 0.5, 0.5]

    np.testing.assert_allclose(bourdet, expected, rtol=1e-12)
