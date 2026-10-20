"""Subpacote de Análise de Reservatório e Regimes de Fluxo."""

from src.core.reservoir.analysis import (
    ReservoirProperties,
    SemilogRegressionResult,
    calculate_reservoir_parameters,
    calculate_wellbore_storage,
    semilog_regression,
)
from src.core.reservoir.regimes import (
    RegimeDetectionResult,
    detect_frt_regime,
    detect_iarf_regime,
    detect_storage_regime,
)

__all__ = [
    "ReservoirProperties",
    "SemilogRegressionResult",
    "calculate_reservoir_parameters",
    "calculate_wellbore_storage",
    "semilog_regression",
    "RegimeDetectionResult",
    "detect_frt_regime",
    "detect_iarf_regime",
    "detect_storage_regime",
]
