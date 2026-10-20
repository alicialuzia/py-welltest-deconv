"""Módulo de Análise e Interpretação de Propriedades de Reservatório (PTA).

Implementa os cálculos clássicos de reservatório:
- Regressão linear na reta semilog de Horner / Miller-Dyes-Hutchinson (MDH)
- Cálculo da permeabilidade do meio poroso k (md)
- Cálculo do fator de dano de formação Skin S (adimensional)
- Cálculo do coeficiente de estocagem de poço C (bbl/psi)
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass
class ReservoirProperties:
    """Parâmetros e propriedades físicas da rocha e dos fluidos do reservatório."""

    h: float = 30.0  # Espessura da zona produtora (ft)
    mu: float = 1.1  # Viscosidade do óleo (cP)
    bo: float = 1.2  # Fator volume de formação do óleo (rb/stb)
    phi: float = 0.1  # Porosidade média da formação (fração)
    ct: float = 3.2e-6  # Compressibilidade total do sistema rocha-fluido (psi^-1)
    rw: float = 0.365  # Raio do poço (ft)
    pi: float = 3500.0  # Pressão estática inicial do reservatório (psia)


@dataclass(frozen=True)
class SemilogRegressionResult:
    """Resultado da regressão linear da reta semilog de FRT (Fluxo Radial Transiente / IARF)."""

    slope_mu: float  # Inclinação m_u = d(dp_u) / d(log10(t))
    intercept_b: float  # Intercepto b
    dpu_1h: float  # Queda de pressão unitária em 1 hora (t=1 h ==> log10(1)=0 ==> dp_u_1h = b)
    r_squared: float  # Coeficiente de determinação R²
    t_min: float  # Tempo inicial da reta considerada
    t_max: float  # Tempo final da reta considerada


def semilog_regression(
    t: npt.NDArray[np.float64],
    dp_u: npt.NDArray[np.float64],
    t_start: float | None = None,
    t_end: float | None = None,
) -> SemilogRegressionResult:
    r"""Executa a regressão linear de $\Delta p_u$ versus $\log_{10}(t)$ no intervalo especificado de FRT.

    .. math::
        \Delta p_u(t) = m_u \cdot \log_{10}(t) + b
        \Delta p_{u, 1h} = b \quad (\text{pois } \log_{10}(1) = 0)

    Args:
        t: Array de tempos estritamente positivos.
        dp_u: Array de valores de pressão unitária deconvolvida.
        t_start: Tempo inicial do intervalo de FRT (se None, usa o início do array).
        t_end: Tempo final do intervalo de FRT (se None, usa o fim do array).

    Returns:
        Instância de `SemilogRegressionResult`.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    dpu_arr = np.asarray(dp_u, dtype=np.float64)

    t_min = t_start if t_start is not None else float(t_arr[0])
    t_max = t_end if t_end is not None else float(t_arr[-1])

    mask = (t_arr >= t_min) & (t_arr <= t_max) & (t_arr > 0.0)
    if np.count_nonzero(mask) < 2:
        # Fallback se a máscara retornar menos de 2 pontos
        mask = t_arr > 0.0

    x = np.log10(t_arr[mask])
    y = dpu_arr[mask]

    slope, intercept = np.polyfit(x, y, deg=1)

    # Cálculo do R²
    y_pred = slope * x + intercept
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum((y - y_pred) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    return SemilogRegressionResult(
        slope_mu=float(slope),
        intercept_b=float(intercept),
        dpu_1h=float(intercept),
        r_squared=float(r_squared),
        t_min=float(t_arr[mask][0]),
        t_max=float(t_arr[mask][-1]),
    )


def calculate_reservoir_parameters(
    props: ReservoirProperties,
    slope_mu: float,
    dpu_1h: float,
) -> dict[str, Any]:
    r"""Calcula a permeabilidade $k$ e o fator de dano $S$ a partir da inclinação semilog unitária.

    .. math::
        k = \frac{162.6 \cdot B_o \cdot \mu}{m_u \cdot h}
        S = 1.151 \left[ \frac{\Delta p_{u, 1h}}{m_u} - \log_{10}\left( \frac{k}{\phi \cdot \mu \cdot c_t \cdot r_w^2} \right) + 3.23 \right]

    Args:
        props: Propriedades do reservatório.
        slope_mu: Inclinação semilog unitária $m_u$ (psi/(stb/d)/ciclo).
        dpu_1h: Pressão unitária extrapolada para $t = 1\text{ h}$.

    Returns:
        Dicionário com `k_md`, `skin`, `slope_mu`, `dpu_1h`.
    """
    if slope_mu <= 0.0:
        return {"k_md": 0.0, "skin": 0.0, "slope_mu": slope_mu, "dpu_1h": dpu_1h}

    # Constante de campo de petróleo para permeabilidade
    k = (162.6 * props.bo * props.mu) / (slope_mu * props.h)

    # Argumento do logaritmo para o Dano (Skin)
    diffusivity_arg = (props.phi * props.mu * props.ct * (props.rw**2))
    if diffusivity_arg > 0.0 and k > 0.0:
        log_term = math.log10(k / diffusivity_arg)
        skin = 1.151 * ((dpu_1h / slope_mu) - log_term + 3.23)
    else:
        skin = 0.0

    return {
        "k_md": float(k),
        "skin": float(skin),
        "slope_mu": float(slope_mu),
        "dpu_1h": float(dpu_1h),
    }


def calculate_wellbore_storage(
    props: ReservoirProperties,
    t_early: float,
    dpu_early: float,
) -> float:
    r"""Calcula o coeficiente de estocagem de poço $C$ (bbl/psi) a partir da reta unitária precoce.

    .. math::
        C = \frac{B_o}{24 \cdot \left( \frac{\Delta p_u}{t} \right)_{\text{early}}}

    Args:
        props: Propriedades do reservatório.
        t_early: Tempo no regime de estocagem ($t > 0$).
        dpu_early: Pressão unitária no mesmo instante.

    Returns:
        Coeficiente de estocagem $C$ em bbl/psi.
    """
    if t_early <= 0.0 or dpu_early <= 0.0:
        return 0.0

    ratio = dpu_early / t_early
    c = props.bo / (24.0 * ratio)
    return float(c)
