"""Testes unitários para validação de dados com Pydantic."""

import pandas as pd
import pytest

from src.io.models import WellTestDataPoint, WellTestInputDataset


def test_valid_point():
    """Valida a instanciação de um ponto individual válido."""
    p = WellTestDataPoint(tempo_h=0.5, p_wf_psi=3200.0, vazao_stb_d=800.0)
    assert p.tempo_h == 0.5
    assert p.p_wf_psi == 3200.0
    assert p.vazao_stb_d == 800.0


def test_invalid_point_negative_time():
    """Garante que tempo <= 0 levanta erro de validação."""
    with pytest.raises(ValueError):
        WellTestDataPoint(tempo_h=-1.0, p_wf_psi=3200.0)
    with pytest.raises(ValueError):
        WellTestDataPoint(tempo_h=0.0, p_wf_psi=3200.0)


def test_dataset_from_dataframe_flexible_columns():
    """Valida a conversão de DataFrame com mapeamento de colunas em português."""
    df = pd.DataFrame({
        "Tempo (horas)": [0.1, 0.5, 2.0],
        "Pwf (psia)": [3450.0, 3400.0, 3300.0],
        "Vazão (stb/d)": [800.0, 800.0, 0.0],
    })

    dataset = WellTestInputDataset.from_dataframe(df, p_initial=3500.0)
    assert len(dataset.points) == 3
    assert dataset.points[0].tempo_h == 0.1
    assert dataset.points[0].delta_p_psi == 50.0  # 3500 - 3450
    assert dataset.points[2].vazao_stb_d == 0.0


def test_dataset_unsorted_times_raises():
    """Garante que tempos não crescentes levantam erro se não puderem ser ordenados."""
    pts = [
        WellTestDataPoint(tempo_h=2.0, p_wf_psi=3000.0),
        WellTestDataPoint(tempo_h=1.0, p_wf_psi=3100.0),
    ]
    with pytest.raises(ValueError):
        WellTestInputDataset(points=pts)
