"""Testes unitários para o módulo de Interpretação e Análise de Reservatório."""

import math

import numpy as np

from src.core.reservoir.analysis import (
    ReservoirProperties,
    calculate_reservoir_parameters,
    calculate_wellbore_storage,
    semilog_regression,
)
from src.core.reservoir.regimes import (
    detect_frt_regime,
    detect_iarf_regime,
    detect_storage_regime,
)


def test_semilog_regression_synthetic():
    """Valida a regressão semilog para uma reta teórica exata."""
    # dp_u = 0.08 * log10(t) + 0.5 ==> m_u = 0.08, dpu_1h = 0.5
    t_arr = np.geomspace(1.0, 20.0, 20)
    dp_u = 0.08 * np.log10(t_arr) + 0.5

    result = semilog_regression(t_arr, dp_u)

    assert math.isclose(result.slope_mu, 0.08, rel_tol=1e-5)
    assert math.isclose(result.dpu_1h, 0.5, rel_tol=1e-5)
    assert math.isclose(result.r_squared, 1.0, rel_tol=1e-5)


def test_reservoir_parameters_calculation():
    """Valida o cálculo de permeabilidade k e dano S usando parâmetros de referência do Cenário C."""
    props = ReservoirProperties(
        h=30.0,
        mu=1.1,
        bo=1.2,
        phi=0.1,
        ct=3.2e-6,
        rw=0.365,
        pi=3500.0,
    )

    # m_u correspondente ao patamar de 0.0364: m_u = 0.0364 * ln(10) ≈ 0.08381
    # Para m_u = 0.08381, k = 162.6 * 1.2 * 1.1 / (0.08381 * 30) ≈ 85.35 md
    m_u = 0.08381
    dpu_1h = 0.65

    params = calculate_reservoir_parameters(props, slope_mu=m_u, dpu_1h=dpu_1h)

    assert 80.0 <= params["k_md"] <= 95.0
    assert isinstance(params["skin"], float)
    assert not math.isnan(params["skin"])


def test_calculate_wellbore_storage():
    """Valida o coeficiente de estocagem C a partir da linha unitária inicial."""
    props = ReservoirProperties(bo=1.2)
    # t = 0.001 h, dp_u = 0.005 psi/(stb/d) ==> dp_u / t = 5.0
    # C = 1.2 / (24 * 5.0) = 0.01 bbl/psi
    c_val = calculate_wellbore_storage(props, t_early=0.001, dpu_early=0.005)
    assert math.isclose(c_val, 0.01, rel_tol=1e-4)


def test_detect_iarf_regime():
    """Valida a detecção do patamar horizontal de IARF/FRT na derivada de Bourdet."""
    t_arr = np.geomspace(0.01, 48.0, 100)
    # Derivada começa subindo (estocagem), estabiliza em 0.036 (FRT) entre 3h e 24h, depois cai
    bourdet = np.full_like(t_arr, 0.036)
    # Simula não-patamar antes de 3h e depois de 30h
    bourdet[t_arr < 3.0] = 0.2 * np.exp(-((np.log10(t_arr[t_arr < 3.0]) + 1) ** 2))
    bourdet[t_arr > 30.0] = 0.02

    regime = detect_iarf_regime(t_arr, bourdet, rel_tol=0.08)

    assert regime.detected
    assert regime.regime_name == "FRT"
    assert regime.t_start <= 4.0
    assert regime.t_end >= 20.0
    assert math.isclose(regime.plateau_value, 0.036, rel_tol=0.05)


def test_detect_frt_regime_and_manual_window():
    """Valida a detecção com a nova nomenclatura FRT e a regressão com janela manual."""
    t_arr = np.geomspace(0.1, 50.0, 60)
    bourdet = np.full_like(t_arr, 0.04)
    regime = detect_frt_regime(t_arr, bourdet)
    assert regime.detected
    assert regime.regime_name == "FRT"

    # Simula regressão semilog com janela manual restrita [5.0, 15.0]
    dp_u = 0.09 * np.log10(t_arr) + 0.65
    res_manual = semilog_regression(t_arr, dp_u, t_start=5.0, t_end=15.0)
    assert res_manual.t_min >= 4.9
    assert res_manual.t_max <= 15.1
    assert math.isclose(res_manual.slope_mu, 0.09, rel_tol=1e-4)


def test_detect_storage_regime():
    """Valida a detecção do regime de estocagem (inclinação 1:1 no início)."""
    t_arr = np.geomspace(0.001, 10.0, 50)
    # No início, dp_u é proporcional a t (unit slope)
    dp_u = 5.0 * t_arr
    dp_u[t_arr > 0.1] = 0.5 + 0.1 * np.log10(t_arr[t_arr > 0.1])
    bourdet = dp_u.copy()

    regime = detect_storage_regime(t_arr, dp_u, bourdet)
    assert regime.detected
    assert regime.t_end > 0.01
