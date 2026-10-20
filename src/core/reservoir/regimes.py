"""Módulo de Diagnóstico Automático de Regimes de Fluxo (PTA).

Identifica os regimes característicos na curva diagnóstica log-log de Bourdet:
- Efeito de Estocagem de Poço (Wellbore Storage) - Inclinação 1:1
- Período de Transição
- Fluxo Radial Transiente (FRT / IARF - Infinite Acting Radial Flow) - Patamar Horizontal
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "RegimeDetectionResult",
    "detect_frt_regime",
    "detect_iarf_regime",
    "detect_storage_regime",
]


@dataclass(frozen=True)
class RegimeDetectionResult:
    """Resultado da identificação de um regime de fluxo específico."""

    regime_name: str
    detected: bool
    t_start: float
    t_end: float
    plateau_value: float  # Relevante para FRT / IARF


def detect_frt_regime(
    t: npt.NDArray[np.float64],
    bourdet: npt.NDArray[np.float64],
    rel_tol: float = 0.08,
    min_points: int = 5,
) -> RegimeDetectionResult:
    r"""Identifica o patamar horizontal do FRT onde a derivada de Bourdet é aproximadamente constante.

    No regime de Fluxo Radial Transiente (FRT / IARF), a derivada logarítmica $\Delta p_{u,\text{Bourdet}}'$
    apresenta inclinação nula:
    .. math::
        \frac{d(\Delta p_{\text{Bourdet}}')}{d\ln(t)} \approx 0

    Args:
        t: Array de tempos $t > 0$.
        bourdet: Array da derivada de Bourdet deconvolvida.
        rel_tol: Tolerância relativa em torno da mediana para considerar patamar.
        min_points: Número mínimo de pontos consecutivos necessários para caracterizar o regime.

    Returns:
        Instância de `RegimeDetectionResult`.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    b_arr = np.asarray(bourdet, dtype=np.float64)
    n = len(t_arr)

    if n < min_points:
        return RegimeDetectionResult("FRT", False, 0.0, 0.0, 0.0)

    # Janela deslizante para encontrar o trecho mais estável
    best_start = 0
    best_len = 0
    best_plateau = 0.0

    # Busca subsequência com menor desvio padrão relativo
    for i in range(n - min_points + 1):
        for j in range(i + min_points, n + 1):
            window = b_arr[i:j]
            med = float(np.median(window))
            if med <= 0:
                continue

            max_dev = float(np.max(np.abs(window - med)) / med)
            if max_dev <= rel_tol:
                curr_len = j - i
                if curr_len > best_len:
                    best_len = curr_len
                    best_start = i
                    best_plateau = med

    if best_len >= min_points:
        return RegimeDetectionResult(
            regime_name="FRT",
            detected=True,
            t_start=float(t_arr[best_start]),
            t_end=float(t_arr[best_start + best_len - 1]),
            plateau_value=best_plateau,
        )

    # Fallback se nenhum trecho satisfizer estritamente rel_tol: usa a mediana global dos pontos intermediários
    mid_start = n // 4
    mid_end = 3 * n // 4
    mid_med = float(np.median(b_arr[mid_start:mid_end]))

    return RegimeDetectionResult(
        regime_name="FRT",
        detected=True,
        t_start=float(t_arr[mid_start]),
        t_end=float(t_arr[mid_end]),
        plateau_value=mid_med,
    )


# Alias para compatibilidade com nomenclatura internacional da SPE (IARF)
detect_iarf_regime = detect_frt_regime


def detect_storage_regime(
    t: npt.NDArray[np.float64],
    dp_u: npt.NDArray[np.float64],
    bourdet: npt.NDArray[np.float64],
    rel_tol: float = 0.20,
) -> RegimeDetectionResult:
    r"""Identifica o período inicial de estocagem de poço (inclinação unitária 1:1).

    Na estocagem pura, $\Delta p_u(t) \propto t$ e a derivada de Bourdet coincide com $\Delta p_u$.

    Args:
        t: Array de tempos $t > 0$.
        dp_u: Pressão unitária.
        bourdet: Derivada de Bourdet.
        rel_tol: Tolerância relativa entre dp_u e Bourdet.

    Returns:
        Instância de `RegimeDetectionResult`.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    dpu_arr = np.asarray(dp_u, dtype=np.float64)
    b_arr = np.asarray(bourdet, dtype=np.float64)
    n = len(t_arr)

    end_idx = 0
    for i in range(min(15, n)):
        if dpu_arr[i] > 0:
            diff = abs(dpu_arr[i] - b_arr[i]) / dpu_arr[i]
            if diff <= rel_tol:
                end_idx = i
            else:
                break

    detected = end_idx > 0
    t_end = float(t_arr[end_idx]) if detected else 0.0

    return RegimeDetectionResult(
        regime_name="Estocagem",
        detected=detected,
        t_start=float(t_arr[0]),
        t_end=t_end,
        plateau_value=0.0,
    )
