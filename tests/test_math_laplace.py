"""Testes unitários para a Transformada Numérica de Laplace (I1, I2 e I3).

Baseado no artigo SPE 36554 (Mustafa Onur & A. C. Reynolds, 1998)
e SPE 18157 (Roumboutsos & Stewart, 1988).
"""

import math

import numpy as np
from scipy.integrate import quad

from src.core.math.laplace import (
    calculate_i1,
    calculate_i2,
    calculate_i3_linear,
    calculate_i3_loglinear,
    numerical_laplace,
    upper_incomplete_gamma,
)


def test_i1_analytical_quad():
    """Valida I1(s) comparando diretamente com integração de alta precisão (scipy quad)."""
    t1 = 0.1
    f1 = 0.01  # f(t) = t^2 ==> f1 = 0.01 em t1 = 0.1
    t2 = 0.6
    f2 = 0.36

    # beta0 = ln(0.36/0.01) / ln(0.6/0.1) = ln(36) / ln(6) = 2.0
    # alpha0 = 0.01 / (0.1^2) = 1.0
    s_val = 6.9314718056  # ln(2)/0.1

    i1_calc = calculate_i1(t1, f1, t2, f2, s_val)

    # Integral de referência: int_0^0.1 t^2 * exp(-s * t) dt
    i1_ref, _ = quad(lambda t: (t**2) * math.exp(-s_val * t), 0, t1)

    np.testing.assert_allclose(i1_calc, i1_ref, rtol=1e-6)


def test_i1_against_reference_spreadsheet():
    """Valida I1(s1) contra a planilha validada Cenário C (aba 'Calculo com stehfest', linha 6, col 16)."""
    t1 = 0.1
    f1 = 0.010000000000000002
    t2 = 0.6
    f2 = 0.36
    s1 = 6.931471805599452

    i1_calc = calculate_i1(t1, f1, t2, f2, s1)
    expected_excel = 0.00020006420570681602

    np.testing.assert_allclose(i1_calc, expected_excel, rtol=1e-8)


def test_i2_linear_segment_analytical():
    """Valida I2(s) para um segmento linear exato f(t) = 2*t + 3."""
    t_arr = np.array([1.0, 2.5, 4.0])
    f_arr = 2.0 * t_arr + 3.0
    s = 1.5

    i2_calc = calculate_i2(t_arr, f_arr, s)

    # Integral exata: int_1^4 (2t + 3) * exp(-1.5 * t) dt
    expected_quad, _ = quad(lambda t: (2.0 * t + 3.0) * math.exp(-s * t), 1.0, 4.0)

    np.testing.assert_allclose(i2_calc, expected_quad, rtol=1e-7)


def test_i3_linear_extrapolation():
    """Valida I3(s) linear (Solução 2 de Roumboutsos & Stewart, Eq. 17-18)."""
    t_prev = 40.0
    f_prev = 20.0
    t_n = 48.0
    f_n = 18.0  # m = (18 - 20) / (48 - 40) = -2 / 8 = -0.25 (inclinação negativa)
    s = 0.5

    # Formula analitica Eq. 18: exp(-s * tN) * (fN / s + m / s^2)
    m = (f_n - f_prev) / (t_n - t_prev)
    expected = math.exp(-s * t_n) * (f_n / s + m / (s**2))

    i3_calc = calculate_i3_linear(t_prev, f_prev, t_n, f_n, s)

    # Garante que não é NaN, não é infinito, e bate exatamente com a Eq. 18
    assert not math.isnan(i3_calc)
    assert not math.isinf(i3_calc)
    np.testing.assert_allclose(i3_calc, expected, rtol=1e-10)


def test_numerical_laplace_constant_function():
    """Valida a decomposição completa f_bar(s) = I1 + I2 + I3 para f(t) = C."""
    c = 10.0
    t_arr = np.linspace(0.1, 50.0, 100)
    f_arr = np.full_like(t_arr, c)

    s_values = np.array([0.1, 0.5, 1.0, 2.0])

    for s in s_values:
        f_bar = numerical_laplace(t_arr, f_arr, s)
        expected = c / s  # Transformada analítica de uma constante
        # Para constante particionada, o erro numérico total é tipicamente < 0.1%
        assert math.isclose(f_bar, expected, rel_tol=1e-3)


def test_upper_incomplete_gamma():
    """Valida a função gama incompleta superior para valores positivos, zero e negativos de a."""
    # Para a = 1.0: Gamma(1, x) = exp(-x)
    for x_val in [0.5, 2.0, 5.0]:
        val = upper_incomplete_gamma(1.0, x_val)
        np.testing.assert_allclose(val, math.exp(-x_val), rtol=1e-10)

    # Para a = -0.47005382, x = 10.0 (conforme planilha validada com Gamma)
    a_neg = -0.4700538213377365
    val_neg = upper_incomplete_gamma(a_neg, 10.0)
    # Integral numérica de referência
    ref_quad, _ = quad(lambda t: (t ** (a_neg - 1.0)) * math.exp(-t), 10.0, np.inf)
    np.testing.assert_allclose(val_neg, ref_quad, rtol=1e-5)

    # Teste de array vetorizado e underflow
    x_vec = np.array([0.1, 1.0, 10.0, 800.0])
    res_vec = upper_incomplete_gamma(a_neg, x_vec)
    assert len(res_vec) == 4
    assert res_vec[3] == 0.0  # underflow seguro


def test_i3_loglinear_against_spreadsheet_benchmark():
    """Valida I3(s) log-linear contra os valores exatos da planilha Cenário C com Gamma."""
    # Últimos 5 pontos do Cenário C
    t_tail = np.array([46.442564, 46.922564, 47.402564, 47.882564, 48.0])
    dp_tail = np.array([19.205367, 18.915225, 18.634080, 18.361506, 18.296077])

    # Ponto s1 no tempo t = 23.76256442 h (linha 68)
    # s1 = ln(2) / 23.76256442 = 0.029169712843642035
    s1_row68 = math.log(2.0) / 23.76256442
    # Valor exato na célula AK68 da planilha 'Dados de pressão': 86.72081059593744
    i3_calc = calculate_i3_loglinear(t_tail, dp_tail, s1_row68)
    expected_excel_row68 = 86.72081059593744
    np.testing.assert_allclose(i3_calc, expected_excel_row68, rtol=1e-6)

    # Teste para vazão nula (buildup): deve retornar zero
    q_tail_zeros = np.zeros(5)
    i3_q = calculate_i3_loglinear(t_tail, q_tail_zeros, s1_row68)
    assert i3_q == 0.0


def test_numerical_laplace_both_methods():
    """Valida numerical_laplace com os dois métodos I3 ('log_linear' e 'linear')."""
    t_arr = np.linspace(0.1, 48.0, 50)
    f_arr = 100.0 * np.exp(-0.05 * t_arr)
    s = 0.2

    f_bar_gamma = numerical_laplace(t_arr, f_arr, s, i3_method="log_linear")
    f_bar_linear = numerical_laplace(t_arr, f_arr, s, i3_method="linear")

    assert np.isfinite(f_bar_gamma)
    assert np.isfinite(f_bar_linear)
    assert f_bar_gamma > 0.0
    assert f_bar_linear > 0.0

