"""Modelos de Validação de Dados (Pydantic) para Entrada de Testes de Poço.

Valida os dados inseridos manualmente na interface ou colados da área de transferência.
"""

from typing import Self

import pandas as pd
from pydantic import BaseModel, Field, model_validator


class WellTestDataPoint(BaseModel):
    """Ponto de medição temporal individual."""

    tempo_h: float = Field(..., gt=0.0, description="Tempo decorrido de teste em horas")
    p_wf_psi: float = Field(..., ge=0.0, description="Pressão de fundo de fluxo medida em psia")
    vazao_stb_d: float = Field(default=0.0, ge=0.0, description="Vazão de produção medida em stb/d")
    delta_p_psi: float | None = Field(default=None, description="Queda de pressão opcional")


class WellTestInputDataset(BaseModel):
    """Conjunto completo de dados temporais para deconvolução."""

    points: list[WellTestDataPoint]

    @model_validator(mode="after")
    def validate_times_sorted(self) -> Self:
        """Garante que haja pelo menos 2 pontos e que o tempo seja estritamente crescente."""
        if len(self.points) < 2:
            raise ValueError("O teste requer pelo menos 2 pontos de medição.")

        times = [p.tempo_h for p in self.points]
        for i in range(1, len(times)):
            if times[i] <= times[i - 1]:
                raise ValueError(
                    f"A série temporal deve ser estritamente crescente. Ponto {i} (t={times[i]}) <= Ponto {i-1} (t={times[i-1]})."
                )

        return self

    def to_dataframe(self) -> pd.DataFrame:
        """Converte a lista de pontos para um DataFrame do Pandas."""
        data = [
            {
                "tempo_h": p.tempo_h,
                "p_wf_psi": p.p_wf_psi,
                "vazao_stb_d": p.vazao_stb_d,
                "delta_p_psi": p.delta_p_psi,
            }
            for p in self.points
        ]
        return pd.DataFrame(data)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, p_initial: float | None = None) -> Self:
        """Cria e valida o dataset a partir de um DataFrame do Pandas.

        Tenta mapear automaticamente colunas comuns em português ou inglês:
        - Tempo: 'tempo_h', 'tempo', 'time', 't'
        - Pressão: 'p_wf_psi', 'pwf', 'pressao', 'pressure', 'p'
        - Vazão: 'vazao_stb_d', 'vazao', 'q', 'rate'
        - Delta P: 'delta_p_psi', 'deltap', 'dp'
        """
        clean_df = df.dropna(how="all").copy()

        # Normaliza nomes de colunas para busca flexível
        col_map: dict[str, str] = {}
        for col in clean_df.columns:
            c_lower = str(col).strip().lower()
            if c_lower in ["tempo_h", "tempo", "time", "t", "t (h)", "tempo (horas)"]:
                col_map["tempo_h"] = col
            elif c_lower in ["p_wf_psi", "pwf", "pressao", "pressão", "pressure", "p", "pwf (psia)"]:
                col_map["p_wf_psi"] = col
            elif c_lower in ["vazao_stb_d", "vazao", "vazão", "q", "rate", "flow_rate", "q (stb/d)"]:
                col_map["vazao_stb_d"] = col
            elif c_lower in ["delta_p_psi", "deltap", "delta_p", "dp", "deltap (psi)"]:
                col_map["delta_p_psi"] = col

        if "tempo_h" not in col_map:
            raise ValueError("Coluna de tempo não encontrada na tabela.")

        t_col = col_map["tempo_h"]
        p_col = col_map.get("p_wf_psi")
        dp_col = col_map.get("delta_p_psi")
        q_col = col_map.get("vazao_stb_d")

        points = []
        for _, row in clean_df.iterrows():
            t_val = float(row[t_col])
            q_val = float(row[q_col]) if q_col and pd.notna(row[q_col]) else 0.0

            if dp_col and pd.notna(row[dp_col]):
                dp_val = max(0.0, float(row[dp_col]))
                pwf_val = (p_initial - dp_val) if p_initial is not None else float(row.get(p_col, 0.0))
            elif p_col and pd.notna(row[p_col]):
                pwf_val = float(row[p_col])
                dp_val = max(0.0, p_initial - pwf_val) if p_initial is not None else 0.0
            else:
                pwf_val = 0.0
                dp_val = 0.0

            points.append(
                WellTestDataPoint(
                    tempo_h=t_val,
                    p_wf_psi=pwf_val,
                    vazao_stb_d=q_val,
                    delta_p_psi=dp_val,
                )
            )

        # Ordena por tempo caso o usuário tenha colado fora de ordem
        points.sort(key=lambda x: x.tempo_h)
        return cls(points=points)
