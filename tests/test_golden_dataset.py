"""Testes de Regressão de Ouro (Golden Suite) contra o Cenário C validado.

Valida os 128 pontos e a exatidão numérica ponto a ponto nas linhas críticas:
- Linha 6 (Início)
- Linha 16 (Pico Hump)
- Linha 26 (Início IARF)
- Linha 68 (Fim Drawdown)
- Linha 69 (Fechamento)
- Linha 100 (Buildup)
- Linha 133 (Final 48h)
"""

import math

import numpy as np
import pytest

from src.core.physics.duhamel import deconvolve
from src.io.demo_loader import get_golden_benchmarks, load_reference_cenario_c


@pytest.fixture(scope="module")
def deconvolution_result_gamma():
    """Executa a deconvolução com o novo padrão log-linear com função gama (SPE 36554, Eq. 22)."""
    df = load_reference_cenario_c()
    t = df["tempo_h"].to_numpy()
    dp = df["delta_p_psi"].to_numpy()
    q = df["vazao_stb_d"].to_numpy()

    # Chama sem especificar i3_method para garantir que log_linear é o padrão
    result = deconvolve(t=t, delta_p=dp, q=q, n_stehfest=8)
    return df, result


@pytest.fixture(scope="module")
def deconvolution_result_linear():
    """Executa a deconvolução com a extrapolação linear clássica de Roumboutsos & Stewart."""
    df = load_reference_cenario_c()
    t = df["tempo_h"].to_numpy()
    dp = df["delta_p_psi"].to_numpy()
    q = df["vazao_stb_d"].to_numpy()

    result = deconvolve(t=t, delta_p=dp, q=q, n_stehfest=8, i3_method="linear")
    return df, result


def test_golden_dataset_sanity(deconvolution_result_gamma):
    """Garante que todos os 128 pontos foram calculados sem NaN ou infinitos."""
    df, result = deconvolution_result_gamma

    assert len(result.t) == 128
    assert len(result.dp_u) == 128
    assert len(result.bourdet_derivative) == 128

    assert np.all(np.isfinite(result.dp_u))
    assert np.all(np.isfinite(result.bourdet_derivative))

    # A pressão unitária deconvolvida deve ser sempre positiva
    assert np.all(result.dp_u > 0.0)


@pytest.mark.parametrize("row_num", [6, 16, 26, 68, 69, 100, 133])
def test_golden_benchmarks_gamma_default(deconvolution_result_gamma, row_num):
    """Valida a precisão numérica contra a planilha validada com Gamma (SPE 36554, Eq. 22)."""
    df, result = deconvolution_result_gamma
    benchmarks = get_golden_benchmarks(i3_method="log_linear")
    target = benchmarks[row_num]

    idx = row_num - 6

    t_calc = result.t[idx]
    dp_u_calc = result.dp_u[idx]
    bourdet_calc = result.bourdet_derivative[idx]

    # Verifica tempo com alta precisão
    assert math.isclose(t_calc, target["tempo_h"], rel_tol=1e-4)

    # Verifica Pressão Unitária Deconvolvida dp_u(t)
    rel_error_dpu = abs(dp_u_calc - target["dp_u_target"]) / target["dp_u_target"]
    assert rel_error_dpu <= target["tol"], (
        f"Linha {row_num} ({target['descricao']}): Erro relativo em dp_u excedeu tolerância: "
        f"calc={dp_u_calc:.5f}, target={target['dp_u_target']:.5f}, erro={rel_error_dpu:.4%}"
    )

    # Verifica Derivada de Bourdet Deconvolvida t * dp_u'(t)
    rel_error_bourdet = abs(bourdet_calc - target["bourdet_target"]) / target["bourdet_target"]
    assert rel_error_bourdet <= target["tol"], (
        f"Linha {row_num} ({target['descricao']}): Erro relativo em Bourdet excedeu tolerância: "
        f"calc={bourdet_calc:.5f}, target={target['bourdet_target']:.5f}, erro={rel_error_bourdet:.4%}"
    )


@pytest.mark.parametrize("row_num", [6, 16, 26, 68, 69, 100, 133])
def test_golden_benchmarks_linear_backward_compat(deconvolution_result_linear, row_num):
    """Valida que a opção linear continua exata e compatível com os benchmarks anteriores."""
    df, result = deconvolution_result_linear
    benchmarks = get_golden_benchmarks(i3_method="linear")
    target = benchmarks[row_num]

    idx = row_num - 6

    t_calc = result.t[idx]
    dp_u_calc = result.dp_u[idx]
    bourdet_calc = result.bourdet_derivative[idx]

    assert math.isclose(t_calc, target["tempo_h"], rel_tol=1e-4)

    rel_error_dpu = abs(dp_u_calc - target["dp_u_target"]) / target["dp_u_target"]
    assert rel_error_dpu <= target["tol"], (
        f"Linha {row_num} Linear: Erro em dp_u excedeu tolerância: calc={dp_u_calc:.5f}, target={target['dp_u_target']:.5f}"
    )

    rel_error_bourdet = abs(bourdet_calc - target["bourdet_target"]) / target["bourdet_target"]
    assert rel_error_bourdet <= target["tol"], (
        f"Linha {row_num} Linear: Erro em Bourdet excedeu tolerância: calc={bourdet_calc:.5f}, target={target['bourdet_target']:.5f}"
    )
