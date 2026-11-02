"""Módulo de Ingestão e Fornecimento dos Dados de Referência (Cenário C).

Fornece a série temporal validada das 48h de teste de poço (Drawdown + Buildup)
para uso como dados iniciais na interface interativa e nos testes de regressão de ouro.
"""

from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

DEFAULT_REFERENCE_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "reference"
    / "v2 - Aplicação Laplace (4) - Cenário C.xlsm"
)


def load_reference_cenario_c(
    file_path: Path | str | None = None,
) -> pd.DataFrame:
    r"""Carrega os 128 pontos do Cenário C da planilha validada de referência.

    Args:
        file_path: Caminho opcional do arquivo `.xlsm`. Se omitido, usa o caminho padrão do repositório.

    Returns:
        DataFrame com colunas `tempo_h`, `delta_p_psi`, `vazao_stb_d` e `p_wf_psi`.
    """
    path = Path(file_path) if file_path else DEFAULT_REFERENCE_PATH
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de referência não encontrado em: {path}")

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws_p = wb["Dados de pressão"]
    ws_q = wb["Dados de vazão"]

    times = []
    delta_ps = []
    qs = []

    # Os dados iniciam na linha 6 e terminam na linha 133 (128 pontos)
    for r in range(6, 134):
        t_val = ws_p.cell(r, 2).value
        dp_val = ws_p.cell(r, 3).value
        q_val = ws_q.cell(r, 3).value

        if t_val is not None and dp_val is not None:
            times.append(float(t_val))
            delta_ps.append(float(dp_val))
            qs.append(float(q_val) if q_val is not None else 0.0)

    wb.close()

    p_initial = 3500.0  # Pressão inicial de referência (compatível com a planilha Cenário C)
    pwf_vals = [p_initial - dp for dp in delta_ps]

    df = pd.DataFrame({
        "tempo_h": times,
        "delta_p_psi": delta_ps,
        "vazao_stb_d": qs,
        "p_wf_psi": pwf_vals,
    })

    return df


def get_golden_benchmarks(i3_method: str = "log_linear") -> dict[int, dict[str, Any]]:
    r"""Retorna a matriz de benchmarks exatos extraídos da planilha validada (Cenário C).

    Suporta os dois métodos de cauda tardia:
    - "log_linear": Planilha `v2 - Aplicação Laplace (4) - Cenário C - com Gamma.xlsm` (SPE 36554, Eq. 22 - padrão).
    - "linear": Planilha clássica com extrapolação linear (SPE 18157).

    Utilizada na suíte de testes de regressão do pytest (`tests/test_golden_dataset.py`).
    """
    method = i3_method.lower().strip()
    if method in ("log_linear", "loglinear", "gamma", "gama"):
        return {
            6: {
                "descricao": "Início do Teste",
                "tempo_h": 0.00096,
                "delta_p_psi": 3.80,
                "vazao_stb_d": 800.0,
                "dp_u_target": 0.00477,
                "bourdet_target": 0.00470,
                "tol": 0.010,  # 1.0% (tolerância de contorno precoce)
            },
            16: {
                "descricao": "Pico Hump (Estocagem)",
                "tempo_h": 0.12147,
                "delta_p_psi": 293.65,
                "vazao_stb_d": 800.0,
                "dp_u_target": 0.36373,
                "bourdet_target": 0.20866,
                "tol": 0.005,  # 0.5%
            },
            26: {
                "descricao": "Início do FRT",
                "tempo_h": 3.60256,
                "delta_p_psi": 556.07,
                "vazao_stb_d": 800.0,
                "dp_u_target": 0.69502,
                "bourdet_target": 0.03642,
                "tol": 0.005,  # 0.5%
            },
            68: {
                "descricao": "Fim do Drawdown",
                "tempo_h": 23.7626,
                "delta_p_psi": 607.25,
                "vazao_stb_d": 800.0,
                "dp_u_target": 0.76362,
                "bourdet_target": 0.03593,
                "tol": 0.005,  # 0.5%
            },
            69: {
                "descricao": "Fechamento (Início Buildup)",
                "tempo_h": 24.0002,
                "delta_p_psi": 606.56,
                "vazao_stb_d": 0.0,
                "dp_u_target": 0.76394,
                "bourdet_target": 0.03572,
                "tol": 0.005,  # 0.5%
            },
            100: {
                "descricao": "Buildup Deconvolvido",
                "tempo_h": 32.5226,
                "delta_p_psi": 35.80,
                "vazao_stb_d": 0.0,
                "dp_u_target": 0.77359,
                "bourdet_target": 0.03150,
                "tol": 0.005,  # 0.5%
            },
            133: {
                "descricao": "Final do Teste (48h - Gama)",
                "tempo_h": 48.0000,
                "delta_p_psi": 18.30,
                "vazao_stb_d": 0.0,
                "dp_u_target": 0.78604,
                "bourdet_target": 0.03094,
                "tol": 0.005,  # 0.5%
            },
        }

    return {
        6: {
            "descricao": "Início do Teste",
            "tempo_h": 0.00096,
            "delta_p_psi": 3.80,
            "vazao_stb_d": 800.0,
            "dp_u_target": 0.00478,
            "bourdet_target": 0.00470,
            "tol": 0.010,  # 1.0%
        },
        16: {
            "descricao": "Pico Hump (Estocagem)",
            "tempo_h": 0.12147,
            "delta_p_psi": 293.65,
            "vazao_stb_d": 800.0,
            "dp_u_target": 0.36373,
            "bourdet_target": 0.20866,
            "tol": 0.005,  # 0.5%
        },
        26: {
            "descricao": "Início do FRT",
            "tempo_h": 3.60256,
            "delta_p_psi": 556.07,
            "vazao_stb_d": 800.0,
            "dp_u_target": 0.69502,
            "bourdet_target": 0.03642,
            "tol": 0.005,  # 0.5%
        },
        68: {
            "descricao": "Fim do Drawdown",
            "tempo_h": 23.7626,
            "delta_p_psi": 607.25,
            "vazao_stb_d": 800.0,
            "dp_u_target": 0.76340,
            "bourdet_target": 0.03618,
            "tol": 0.005,  # 0.5%
        },
        69: {
            "descricao": "Fechamento (Início Buildup)",
            "tempo_h": 24.0002,
            "delta_p_psi": 606.56,
            "vazao_stb_d": 0.0,
            "dp_u_target": 0.76373,
            "bourdet_target": 0.03599,
            "tol": 0.005,  # 0.5%
        },
        100: {
            "descricao": "Buildup Deconvolvido",
            "tempo_h": 32.5226,
            "delta_p_psi": 35.80,
            "vazao_stb_d": 0.0,
            "dp_u_target": 0.77356,
            "bourdet_target": 0.03243,
            "tol": 0.005,  # 0.5%
        },
        133: {
            "descricao": "Final do Teste (48h - Linear)",
            "tempo_h": 48.0000,
            "delta_p_psi": 18.30,
            "vazao_stb_d": 0.0,
            "dp_u_target": 0.78597,
            "bourdet_target": 0.02706,
            "tol": 0.010,  # 1.0%
        },
    }
