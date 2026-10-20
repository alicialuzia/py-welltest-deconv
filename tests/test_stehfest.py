"""Testes unitários para o Inversor Numérico de Stehfest."""

import math

import numpy as np
import pytest

from src.core.math.stehfest import stehfest_coefficients, stehfest_invert


def test_stehfest_coefficients_n8():
    """Valida os coeficientes de Stehfest para N=8 contra valores analíticos exatos e da planilha de referência."""
    v = stehfest_coefficients(8)
    assert len(v) == 8

    # Coeficientes analíticos exatos para N=8 (idênticos à aba 'Calculo com stehfest'):
    # V1 = -1/3, V2 = 145/3, V3 = -906, V4 = 16394/3,
    # V5 = -43130/3, V6 = 18730, V7 = -35840/3, V8 = 8960/3
    expected_v = np.array([
        -1.0 / 3.0,
        145.0 / 3.0,
        -906.0,
        16394.0 / 3.0,
        -43130.0 / 3.0,
        18730.0,
        -35840.0 / 3.0,
        8960.0 / 3.0,
    ])
    np.testing.assert_allclose(v, expected_v, rtol=1e-12)

    # A soma de todos os coeficientes Vk para qualquer N par deve ser identicamente zero
    assert abs(np.sum(v)) < 1e-10


def test_stehfest_coefficients_invalid_n():
    """Garante que N ímpar ou menor que 2 levanta ValueError."""
    with pytest.raises(ValueError):
        stehfest_coefficients(7)
    with pytest.raises(ValueError):
        stehfest_coefficients(0)
    with pytest.raises(ValueError):
        stehfest_coefficients(-4)


def test_invert_constant_function():
    """Inversão de f(t) = C <==> F(s) = C / s."""
    c = 42.0

    def f_bar(s: float | np.ndarray) -> float | np.ndarray:
        return c / s

    t_values = np.array([0.01, 0.1, 1.0, 10.0, 50.0])
    result = stehfest_invert(f_bar, t_values, n=8)

    np.testing.assert_allclose(result, c, rtol=1e-10)


def test_invert_exponential_decay():
    """Inversão de f(t) = exp(-t) com N=8 e convergência de alta precisão com N=12."""
    def f_bar(s: float | np.ndarray) -> float | np.ndarray:
        return 1.0 / (s + 1.0)

    t_val = 1.0
    expected = math.exp(-1.0)

    # Com N=8 a precisão é em torno de 0.2%
    res_n8 = stehfest_invert(f_bar, t_val, n=8)
    assert math.isclose(res_n8, expected, rel_tol=2e-3)

    # Com N=12 a precisão atinge < 0.003%
    res_n12 = stehfest_invert(f_bar, t_val, n=12)
    assert math.isclose(res_n12, expected, rel_tol=3e-5)


def test_invert_scalar_and_array_consistency():
    """Garante que stehfest_invert aceita tanto float quanto array e retorna tipo consistente."""
    def f_bar(s: float | np.ndarray) -> float | np.ndarray:
        return 1.0 / (s + 1.0)

    res_scalar = stehfest_invert(f_bar, 1.0, n=8)
    assert isinstance(res_scalar, (float, np.floating))

    res_array = stehfest_invert(f_bar, np.array([1.0, 2.0]), n=8)
    assert isinstance(res_array, np.ndarray)
    assert len(res_array) == 2


def test_invert_invalid_time():
    """Garante que tempos t <= 0 levantam ValueError."""
    def f_bar(s: float | np.ndarray) -> float | np.ndarray:
        return 1.0 / s

    with pytest.raises(ValueError):
        stehfest_invert(f_bar, 0.0, n=8)
    with pytest.raises(ValueError):
        stehfest_invert(f_bar, -1.0, n=8)
