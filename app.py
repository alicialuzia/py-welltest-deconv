"""Aplicação Web Científica: py-welltest-deconv.

Transformada Numérica de Laplace & Deconvolução de Duhamel para Testes de Poços.
Baseado em:
- Mustafa Onur & A. C. Reynolds (SPE 36554, 1998)
- A. Roumboutsos & G. Stewart (SPE 18157, 1988)
- D. Bourdet et al. (SPE 12777, 1989)
"""

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.core.physics.duhamel import deconvolve
from src.core.reservoir.analysis import (
    ReservoirProperties,
    calculate_reservoir_parameters,
    calculate_wellbore_storage,
    semilog_regression,
)
from src.core.reservoir.regimes import detect_storage_regime

try:
    from src.core.reservoir.regimes import detect_frt_regime
except ImportError:
    from src.core.reservoir.regimes import detect_iarf_regime as detect_frt_regime
from src.io.demo_loader import load_reference_cenario_c
from src.io.models import WellTestInputDataset

st.set_page_config(
    page_title="py-welltest-deconv | Análise de Testes de Poços",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilização CSS adicional para interface limpa e moderna
st.markdown(
    """
    <style>
    /* Estilização dos Cards de Métricas: 100% Adaptável para Light e Dark Mode */
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color) !important;
        border-radius: 8px;
        padding: 12px 14px;
        border-left: 4px solid var(--primary-color) !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
        min-height: 105px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        transition: background-color 0.3s ease, border-color 0.3s ease;
    }
    [data-testid="stMetricLabel"] {
        white-space: normal !important;
        word-break: break-word !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        color: var(--text-color) !important;
        opacity: 0.85;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {
        white-space: normal !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        text-overflow: clip !important;
        overflow: visible !important;
        font-size: clamp(1.05rem, 1.3vw, 1.6rem) !important;
        line-height: 1.25 !important;
        color: var(--text-color) !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 4px;
        padding: 8px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_default_df() -> pd.DataFrame:
    """Carrega o dataset inicial de referência (Cenário C)."""
    try:
        ref_df = load_reference_cenario_c()
        return ref_df[["tempo_h", "p_wf_psi", "vazao_stb_d"]].copy()
    except Exception:
        # Fallback sintético mínimo caso o arquivo de referência não esteja acessível
        return pd.DataFrame({
            "tempo_h": [0.1, 0.5, 1.0, 5.0, 10.0, 24.0, 30.0, 48.0],
            "p_wf_psi": [3450.0, 3350.0, 3280.0, 3100.0, 3020.0, 2900.0, 3300.0, 3450.0],
            "vazao_stb_d": [800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 0.0, 0.0],
        })


# Inicializa estado da sessão com dados de referência (ou atualiza se houver resquício da escala 5000)
if (
    "test_data" not in st.session_state
    or (
        isinstance(st.session_state.get("test_data"), pd.DataFrame)
        and "p_wf_psi" in st.session_state["test_data"].columns
        and st.session_state["test_data"]["p_wf_psi"].max() > 4000.0
    )
):
    st.session_state["test_data"] = get_default_df()

# Inicializa chaves de sessão para os checkboxes de I3 garantindo que pelo menos um esteja ativo
if "chk_i3_gamma" not in st.session_state:
    st.session_state["chk_i3_gamma"] = True
if "chk_i3_linear" not in st.session_state:
    st.session_state["chk_i3_linear"] = False


def enforce_i3_at_least_one(toggled_key: str) -> None:
    """Garante que pelo menos um dos métodos de extrapolação I3 permaneça ativo."""
    gamma_active = st.session_state.get("chk_i3_gamma", False)
    linear_active = st.session_state.get("chk_i3_linear", False)
    if not gamma_active and not linear_active:
        st.session_state[toggled_key] = True
        st.toast("⚠️ Pelo menos um método de cálculo de I3 deve permanecer selecionado.", icon="⚠️")

# ==============================================================================
# BARRA LATERAL: PARÂMETROS E CONFIGURAÇÕES
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Parâmetros do Teste")

    with st.expander("🪨 Rocha & Fluido (Reservatório)", expanded=True):
        pi = st.number_input("Pressão Inicial pi (psia)", min_value=100.0, max_value=20000.0, value=3500.0, step=50.0)
        h = st.number_input("Espessura h (ft)", min_value=1.0, max_value=2000.0, value=30.0, step=5.0)
        mu = st.number_input("Viscosidade μ (cP)", min_value=0.01, max_value=500.0, value=1.1, step=0.1)
        bo = st.number_input("Fator Volume Bo (rb/stb)", min_value=0.5, max_value=3.0, value=1.2, step=0.05)
        phi = st.number_input("Porosidade ϕ (fração)", min_value=0.001, max_value=0.5, value=0.10, step=0.01)
        ct = st.number_input("Compressibilidade Total ct (psi⁻¹)", min_value=1e-8, max_value=1e-3, value=3.2e-6, format="%.2e")
        rw = st.number_input("Raio do Poço rw (ft)", min_value=0.05, max_value=5.0, value=0.365, step=0.02)

    with st.expander("🧮 Configurações Numéricas", expanded=False):
        n_stehfest = st.slider("Parâmetro de Stehfest (N)", min_value=4, max_value=16, value=8, step=2)
        st.caption("Padrão N=8 recomendado pela literatura (SPE 36554).")

        st.markdown("**Método de Extrapolação Tardia (I3):**")
        use_i3_gamma = st.checkbox(
            "Função Gama (SPE 36554, Eq. 22 - Padrão)",
            value=st.session_state["chk_i3_gamma"],
            key="chk_i3_gamma",
            on_change=enforce_i3_at_least_one,
            args=("chk_i3_gamma",),
            help="Extrapolação assintótica log-linear ajustada com função gama incompleta superior.",
        )
        use_i3_linear = st.checkbox(
            "Solução Linear (Roumboutsos & Stewart, SPE 18157)",
            value=st.session_state["chk_i3_linear"],
            key="chk_i3_linear",
            on_change=enforce_i3_at_least_one,
            args=("chk_i3_linear",),
            help="Extrapolação linear por dois pontos no final do teste.",
        )

        # Garantia síncrona de que pelo menos um método de I3 está ativo
        if not use_i3_gamma and not use_i3_linear:
            use_i3_gamma = True
            st.session_state["chk_i3_gamma"] = True

        primary_i3 = "log_linear" if use_i3_gamma else "linear"

    props = ReservoirProperties(h=h, mu=mu, bo=bo, phi=phi, ct=ct, rw=rw, pi=pi)

# ==============================================================================
# CABEÇALHO PRINCIPAL
# ==============================================================================
st.title("🛢️ py-welltest-deconv")
st.markdown(
    """
    **Aplicação Científica para Transformada Numérica de Laplace, Inversão de Stehfest e Deconvolução de Duhamel.**
    *Implementação das teorias de Mustafa Onur & A. C. Reynolds (SPE 36554) e Roumboutsos & Stewart (SPE 18157).*
    """
)

# ==============================================================================
# SEÇÃO 1: ENTRADA E EDIÇÃO DIRETA DE DADOS (UI-FIRST)
# ==============================================================================
st.subheader("📋 Entrada e Edição Direta de Dados")

col_btn1, col_btn2, col_info = st.columns([1.5, 1.2, 4])
with col_btn1:
    if st.button("🚀 Carregar Caso de Referência (Cenário C)", use_container_width=True):
        st.session_state["test_data"] = get_default_df()
        st.rerun()

with col_btn2:
    if st.button("🗑️ Limpar Tabela", use_container_width=True):
        st.session_state["test_data"] = pd.DataFrame({
            "tempo_h": [0.1, 1.0],
            "p_wf_psi": [3450.0, 3300.0],
            "vazao_stb_d": [800.0, 800.0],
        })
        st.rerun()

with col_info:
    st.info(
        "💡 **Edição Interativa:** Digite novos pontos diretamente na tabela ou copie dados de qualquer planilha "
        "(Ctrl+C) e cole aqui (Ctrl+V). O cálculo é atualizado automaticamente.",
        icon="ℹ️",
    )

# Editor de tabela interativo
edited_df = st.data_editor(
    st.session_state["test_data"],
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "tempo_h": st.column_config.NumberColumn("Tempo t (horas)", min_value=1e-6, format="%.5f"),
        "p_wf_psi": st.column_config.NumberColumn("Pressão de Fundo Pwf (psia)", min_value=0.0, format="%.2f"),
        "vazao_stb_d": st.column_config.NumberColumn("Vazão q (stb/d)", min_value=0.0, format="%.1f"),
    },
    key="data_editor",
)

st.session_state["test_data"] = edited_df

# ==============================================================================
# PROCESSAMENTO MATEMÁTICO & FÍSICO
# ==============================================================================
error_msg = None
result = None
regime_frt_auto = None
regime_storage = None
c_storage = None

try:
    pwf_raw = (
        pd.to_numeric(edited_df["p_wf_psi"], errors="coerce").dropna().to_numpy()
        if "p_wf_psi" in edited_df.columns
        else np.array([])
    )
    max_pwf = float(np.max(pwf_raw)) if len(pwf_raw) > 0 else pi
    effective_pi = max(pi, max_pwf)

    # Validação rigorosa dos dados via Pydantic
    dataset = WellTestInputDataset.from_dataframe(edited_df, p_initial=effective_pi)
    clean_df = dataset.to_dataframe()

    t_calc = clean_df["tempo_h"].to_numpy()
    pwf_calc = clean_df["p_wf_psi"].to_numpy()
    dp_calc = np.maximum(0.0, effective_pi - pwf_calc)
    q_calc = clean_df["vazao_stb_d"].to_numpy()

    # Executa a deconvolução de Duhamel no espaço de Laplace
    result = deconvolve(
        t=t_calc,
        delta_p=dp_calc,
        q=q_calc,
        n_stehfest=n_stehfest,
        i3_method=primary_i3,
    )

    result_linear = None
    if use_i3_gamma and use_i3_linear:
        result_linear = deconvolve(
            t=t_calc,
            delta_p=dp_calc,
            q=q_calc,
            n_stehfest=n_stehfest,
            i3_method="linear",
        )

    # Identificação automática de regimes
    regime_frt_auto = detect_frt_regime(result.t, result.bourdet_derivative)
    regime_storage = detect_storage_regime(result.t, result.dp_u, result.bourdet_derivative)

    if regime_storage.detected:
        c_storage = calculate_wellbore_storage(
            props,
            t_early=result.t[0],
            dpu_early=result.dp_u[0],
        )
    else:
        c_storage = 0.0

except Exception as e:
    error_msg = str(e)

# ==============================================================================
# SEÇÃO 2: RESULTADOS, CARDS DE MÉTRICAS E GRÁFICOS
# ==============================================================================
if error_msg:
    st.error(f"Erro na validação ou cálculo dos dados: {error_msg}")
elif result is not None and regime_frt_auto is not None:
    st.divider()

    st.subheader("📊 Resultados da Interpretação PTA")

    # ==========================================================================
    # PAINEL DE CONTROLE DO REGIME DE FLUXO RADIAL TRANSIENTE (FRT)
    # ==========================================================================
    with st.container(border=True):
        st.markdown("##### 🎯 Controle do Regime de Fluxo Radial Transiente (FRT)")

        c_mode, c_vals = st.columns([1.3, 2.7])
        with c_mode:
            frt_mode = st.radio(
                "Origem do Intervalo FRT:",
                options=["🤖 Sugestão Automática", "✏️ Ajuste Manual"],
                index=0,
                key="frt_mode_choice",
                horizontal=True,
                help="Alterne entre a detecção algorítmica do patamar de Bourdet e a seleção manual personalizada dos limites de tempo.",
            )

        auto_t_start = round(float(regime_frt_auto.t_start), 4) if regime_frt_auto.detected else float(result.t[0])
        auto_t_end = round(float(regime_frt_auto.t_end), 4) if regime_frt_auto.detected else float(result.t[-1])
        min_time = float(result.t[0])
        max_time = float(result.t[-1])

        # Garante valores válidos no session_state
        if "manual_frt_start_val" not in st.session_state:
            st.session_state["manual_frt_start_val"] = auto_t_start
        if "manual_frt_end_val" not in st.session_state:
            st.session_state["manual_frt_end_val"] = auto_t_end

        def reset_frt_bounds():
            st.session_state["manual_frt_start_val"] = auto_t_start
            st.session_state["manual_frt_end_val"] = auto_t_end

        with c_vals:
            if frt_mode == "🤖 Sugestão Automática":
                active_t_start = auto_t_start
                active_t_end = auto_t_end
                active_plateau = regime_frt_auto.plateau_value
                st.info(
                    f"**Patamar Automático Detectado:** t = **{active_t_start:.4f} h** a **{active_t_end:.4f} h** "
                    f"| Derivada Bourdet: **{active_plateau:.5f} psi/(stb/d)**",
                    icon="🎯",
                )
            else:
                col_inp1, col_inp2, col_btn = st.columns([1.2, 1.2, 1.1])
                with col_inp1:
                    m_start = st.number_input(
                        "Início do FRT (h)",
                        min_value=min_time,
                        max_value=max_time,
                        value=float(np.clip(st.session_state["manual_frt_start_val"], min_time, max_time)),
                        step=0.5,
                        format="%.4f",
                        key="manual_frt_start_input",
                    )
                    st.session_state["manual_frt_start_val"] = m_start

                with col_inp2:
                    m_end = st.number_input(
                        "Fim do FRT (h)",
                        min_value=min_time,
                        max_value=max_time,
                        value=float(np.clip(st.session_state["manual_frt_end_val"], min_time, max_time)),
                        step=0.5,
                        format="%.4f",
                        key="manual_frt_end_input",
                    )
                    st.session_state["manual_frt_end_val"] = m_end

                with col_btn:
                    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                    st.button(
                        "🔄 Restaurar Auto",
                        on_click=reset_frt_bounds,
                        use_container_width=True,
                        help="Restaura os limites temporais para o patamar sugerido automaticamente",
                    )

                if m_start >= m_end:
                    st.warning("⚠️ O tempo inicial do FRT deve ser menor que o tempo final. Usando patamar sugerido automaticamente.")
                    active_t_start = auto_t_start
                    active_t_end = auto_t_end
                    active_plateau = regime_frt_auto.plateau_value
                else:
                    active_t_start = float(m_start)
                    active_t_end = float(m_end)
                    mask_frt = (result.t >= active_t_start) & (result.t <= active_t_end)
                    if np.count_nonzero(mask_frt) >= 2:
                        active_plateau = float(np.median(result.bourdet_derivative[mask_frt]))
                    else:
                        active_plateau = regime_frt_auto.plateau_value

        points_count = int(np.count_nonzero((result.t >= active_t_start) & (result.t <= active_t_end)))
        st.caption(
            f"📍 **FRT Ativo:** Janela de **{active_t_start:.4f} h** a **{active_t_end:.4f} h** "
            f"({points_count} pontos analisados) | Patamar Bourdet: **{active_plateau:.5f} psi/(stb/d)**"
        )

    # Regressão semilog e cálculo de propriedades com base no FRT ativo
    semilog_res = semilog_regression(
        result.t,
        result.dp_u,
        t_start=active_t_start,
        t_end=active_t_end,
    )

    res_params = calculate_reservoir_parameters(
        props,
        slope_mu=semilog_res.slope_mu,
        dpu_1h=semilog_res.dpu_1h,
    )

    # Cards de Resumo das Propriedades do Reservatório
    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    with m_col1:
        st.metric(
            label="Permeabilidade (k)",
            value=f"{res_params['k_md']:.2f} md",
            help="Calculada a partir da inclinação semilog unitária m_u na reta de Fluxo Radial Transiente (FRT).",
        )
    with m_col2:
        st.metric(
            label="Fator de Dano (Skin)",
            value=f"{res_params['skin']:.2f}",
            help="S > 0 indica poço danificado; S < 0 indica poço estimulado (ex: fraturado/acidificado).",
        )
    with m_col3:
        st.metric(
            label="Estocagem (C)",
            value=f"{c_storage:.4f} bbl/psi" if c_storage > 0 else "N/D",
            help="Coeficiente de estocagem obtido da reta unitária de início de teste.",
        )
    with m_col4:
        st.metric(
            label="Inclinação Semilog (m_u)",
            value=f"{semilog_res.slope_mu:.4f}",
            help="Inclinação da reta Delta p_u versus log10(t) no intervalo de FRT.",
        )
    with m_col5:
        st.metric(
            label="Qualidade do Ajuste (R²)",
            value=f"{semilog_res.r_squared * 100:.2f}%",
            help="Coeficiente de determinação da regressão linear no FRT.",
        )

    # Abas com Gráficos Interativos Plotly
    tab_loglog, tab_semilog, tab_history, tab_table = st.tabs([
        "📈 Gráfico Diagnóstico Log-Log",
        "📐 Análise Semilog de FRT",
        "⏱️ Histórico de Pressão & Vazão",
        "📥 Tabela Completa & Download",
    ])

    # --------------------------------------------------------------------------
    # ABA 1: GRÁFICO DIAGNÓSTICO LOG-LOG (BOURDET)
    # --------------------------------------------------------------------------
    with tab_loglog:
        col_unit, col_zoom = st.columns([2.6, 1.4])
        with col_unit:
            unit_mode = st.radio(
                "Escala do Gráfico Diagnóstico:",
                options=[
                    "Pressão Unitária Δp_u [psi/(stb/d)]",
                    "Pressão Dimensional Δp [psi] (Escala da Planilha Excel)",
                ],
                index=0,
                horizontal=True,
                help="Alterne entre as grandezas unitárias e as dimensionais em psi (multiplicadas pela vazão inicial de referência).",
            )
        with col_zoom:
            focus_tail = st.checkbox(
                "🔍 Zoom na Região de Divergência (t ≥ 10 h)",
                value=False,
                key="chk_focus_divergence",
                help="Dá zoom na cauda tardia do teste (t de 10h a 48h) para evidenciar com nitidez a divergência entre a Função Gama e a Solução Linear.",
            )

        # Fator de escala para visualização dimensional (psi) idêntica à planilha Excel
        q_ref = float(q_calc[0]) if len(q_calc) > 0 and q_calc[0] > 0 else 800.0
        q_scale = q_ref if unit_mode.startswith("Pressão Dimensional") else 1.0
        y_axis_title = "Δp e Derivada [psi]" if q_scale > 1.0 else "Δp_u e Derivada [psi/(stb/d)]"

        fig_log = go.Figure()

        # 1. Traço(s) da Função Gama (SPE 36554, Eq. 22)
        if use_i3_gamma:
            gama_dp_name = "Δp (Gama)" if q_scale > 1.0 else "Δp_u (Gama)"
            gama_der_name = "Derivada (Gama, Eq. 22)" if q_scale > 1.0 else "Derivada Bourdet (Gama, Eq. 22)"
            fig_log.add_trace(
                go.Scatter(
                    x=result.t,
                    y=result.dp_u * q_scale,
                    mode="lines+markers",
                    name=gama_dp_name,
                    line=dict(color="#3b82f6", width=2.5),
                    marker=dict(size=4),
                )
            )
            fig_log.add_trace(
                go.Scatter(
                    x=result.t,
                    y=result.bourdet_derivative * q_scale,
                    mode="lines+markers",
                    name=gama_der_name,
                    line=dict(color="#dc2626", width=2.8),
                    marker=dict(symbol="circle", size=5, color="#dc2626"),
                )
            )

        # 2. Traço(s) da Solução Linear (SPE 18157)
        if use_i3_linear:
            lin_res = result_linear if (use_i3_gamma and result_linear is not None) else result
            lin_dp_name = "Δp (Linear)" if q_scale > 1.0 else "Δp_u (Linear)"
            lin_der_name = "Derivada (Linear, SPE 18157)" if q_scale > 1.0 else "Derivada Bourdet (Linear, SPE 18157)"

            if use_i3_gamma:
                # Quando ambos estão selecionados, exibe Linear em tracejado com marcadores diferenciados
                fig_log.add_trace(
                    go.Scatter(
                        x=lin_res.t,
                        y=lin_res.dp_u * q_scale,
                        mode="lines",
                        name=lin_dp_name,
                        line=dict(color="#60a5fa", width=2.0, dash="dash"),
                    )
                )
                fig_log.add_trace(
                    go.Scatter(
                        x=lin_res.t,
                        y=lin_res.bourdet_derivative * q_scale,
                        mode="lines+markers",
                        name=lin_der_name,
                        line=dict(color="#f59e0b", width=2.8, dash="dash"),
                        marker=dict(symbol="diamond", size=5, color="#f59e0b"),
                    )
                )
            else:
                # Quando apenas Linear está selecionado, exibe como curva principal
                fig_log.add_trace(
                    go.Scatter(
                        x=lin_res.t,
                        y=lin_res.dp_u * q_scale,
                        mode="lines+markers",
                        name=lin_dp_name,
                        line=dict(color="#3b82f6", width=2.5),
                        marker=dict(size=4),
                    )
                )
                fig_log.add_trace(
                    go.Scatter(
                        x=lin_res.t,
                        y=lin_res.bourdet_derivative * q_scale,
                        mode="lines+markers",
                        name=lin_der_name,
                        line=dict(color="#dc2626", width=2.8),
                        marker=dict(size=4),
                    )
                )

        # Destaque do patamar de FRT
        fig_log.add_trace(
            go.Scatter(
                x=[active_t_start, active_t_end],
                y=[active_plateau * q_scale, active_plateau * q_scale],
                mode="lines",
                name=f"Patamar FRT ({(active_plateau * q_scale):.4f})",
                line=dict(color="#10b981", width=3, dash="dash"),
            )
        )

        # Balão explicativo apontando diretamente para a divergência na cauda quando ambos estão ativos
        y_gama_end = float(result.bourdet_derivative[-1] * q_scale)
        y_linear_end = float(result_linear.bourdet_derivative[-1] * q_scale) if (use_i3_gamma and use_i3_linear and result_linear is not None) else y_gama_end
        diff_end = abs(y_gama_end - y_linear_end)
        diff_pct = (diff_end / max(y_gama_end, 1e-12)) * 100.0
        u_name = "psi" if q_scale > 1.0 else "psi/(stb/d)"

        if use_i3_gamma and use_i3_linear and result_linear is not None:
            fig_log.add_annotation(
                x=float(result.t[-1]),
                y=y_gama_end,
                text=(
                    f"<b>Diferença em t=48h:</b><br>"
                    f"• Gama: <b>{y_gama_end:.4f} {u_name}</b> (plano)<br>"
                    f"• Linear: <b>{y_linear_end:.4f} {u_name}</b> (queda)<br>"
                    f"• Δ = <b>{diff_end:.4f} {u_name}</b> ({diff_pct:.1f}%)"
                ),
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1.5,
                arrowcolor="#f59e0b",
                ax=-95,
                ay=-45,
                bgcolor="rgba(15, 23, 42, 0.88)",
                bordercolor="#f59e0b",
                borderwidth=1.5,
                borderpad=6,
                font=dict(color="#f8fafc", size=11),
            )

        fig_log.update_xaxes(
            type="log",
            title_text="Tempo t (horas)",
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )
        fig_log.update_yaxes(
            type="log",
            title_text=y_axis_title,
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )

        if focus_tail:
            fig_log.update_xaxes(range=[np.log10(10.0), np.log10(52.0)])
            if q_scale > 1.0:
                fig_log.update_yaxes(range=[np.log10(15.0), np.log10(45.0)])
            else:
                fig_log.update_yaxes(range=[np.log10(0.018), np.log10(0.055)])

        fig_log.update_layout(
            title="Gráfico Diagnóstico Log-Log Deconvolvido (Bourdet)",
            hovermode="x unified",
            height=580,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02, bgcolor="rgba(128, 128, 128, 0.1)"),
        )

        st.plotly_chart(fig_log, use_container_width=True, theme="streamlit")

        if use_i3_gamma and use_i3_linear and result_linear is not None:
            st.info(
                f"🎯 **Comparação Simultânea de I3 Ativa:** "
                f"**Função Gama** = `{y_gama_end:.4f} {u_name}` (patamar horizontal perfeitamente estável, Imagem 2) vs. "
                f"**Solução Linear** = `{y_linear_end:.4f} {u_name}` (curvatura descendente, Imagem 1) | "
                f"Diferença de **{diff_end:.4f} {u_name}** ({diff_pct:.1f}%).",
                icon="📊",
            )

    # --------------------------------------------------------------------------
    # ABA 2: ANÁLISE SEMILOG
    # --------------------------------------------------------------------------
    with tab_semilog:
        fig_semi = go.Figure()

        # Dados medidos/deconvolvidos
        fig_semi.add_trace(
            go.Scatter(
                x=result.t,
                y=result.dp_u,
                mode="markers",
                name="Dados Δp_u",
                marker=dict(color="#3b82f6", size=5),
            )
        )

        # Reta de Regressão Linear no FRT
        t_line = np.geomspace(semilog_res.t_min, semilog_res.t_max, 50)
        y_line = semilog_res.slope_mu * np.log10(t_line) + semilog_res.intercept_b

        fig_semi.add_trace(
            go.Scatter(
                x=t_line,
                y=y_line,
                mode="lines",
                name=f"Reta Semilog: Δp_u = {semilog_res.slope_mu:.4f}·log10(t) + {semilog_res.intercept_b:.4f} (R² = {semilog_res.r_squared*100:.1f}%)",
                line=dict(color="#10b981", width=2.5),
            )
        )

        fig_semi.update_xaxes(
            type="log",
            title_text="Tempo t (horas) [Escala Logarítmica]",
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )
        fig_semi.update_yaxes(
            title_text="Pressão Unitária Δp_u [psi/(stb/d)]",
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )
        fig_semi.update_layout(
            title="Análise Semilog Especializada de FRT (Semi-Log Plot)",
            height=580,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02, bgcolor="rgba(128, 128, 128, 0.1)"),
        )

        st.plotly_chart(fig_semi, use_container_width=True, theme="streamlit")

    # --------------------------------------------------------------------------
    # ABA 3: HISTÓRICO DE PRESSÃO E VAZÃO
    # --------------------------------------------------------------------------
    with tab_history:
        fig_hist = make_subplots(specs=[[{"secondary_y": True}]])

        # Curva de Pressão Medida Pwf
        fig_hist.add_trace(
            go.Scatter(
                x=result.t,
                y=pwf_calc,
                mode="lines+markers",
                name="Pressão de Fundo Pwf (psia)",
                line=dict(color="#3b82f6", width=2),
                marker=dict(size=4),
            ),
            secondary_y=False,
        )

        # Curva de Vazão Medida q
        fig_hist.add_trace(
            go.Scatter(
                x=result.t,
                y=result.q,
                mode="lines+markers",
                name="Vazão de Produção q (stb/d)",
                line=dict(color="#f97316", width=2),
                marker=dict(size=4),
            ),
            secondary_y=True,
        )

        fig_hist.update_xaxes(
            title_text="Tempo Decorrido t (horas)",
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )
        fig_hist.update_yaxes(
            title_text="Pressão Pwf (psia)",
            secondary_y=False,
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )
        fig_hist.update_yaxes(
            title_text="Vazão q (stb/d)",
            secondary_y=True,
            gridcolor="rgba(128, 128, 128, 0.1)",
            zerolinecolor="rgba(128, 128, 128, 0.1)",
        )
        fig_hist.update_layout(
            title="Histórico Cartesiano de Produção e Fechamento (Drawdown + Buildup)",
            height=580,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            hovermode="x unified",
            legend=dict(bgcolor="rgba(128, 128, 128, 0.1)"),
        )

        st.plotly_chart(fig_hist, use_container_width=True, theme="streamlit")

    # --------------------------------------------------------------------------
    # ABA 4: TABELA COMPLETA & DOWNLOAD
    # --------------------------------------------------------------------------
    with tab_table:
        st.subheader("Resultados Numéricos da Série Deconvolvida")

        export_df = pd.DataFrame({
            "tempo_h": result.t,
            "pwf_psia": pwf_calc,
            "delta_p_psi": result.delta_p,
            "vazao_stb_d": result.q,
            "delta_p_u_deconv": result.dp_u,
            "dp_u_prime": result.dp_u_prime,
            "bourdet_derivative": result.bourdet_derivative,
        })

        st.dataframe(export_df, use_container_width=True, height=400)

        # Botões de Download
        c_csv, c_excel, _ = st.columns([1.5, 1.5, 4])
        with c_csv:
            csv_data = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Baixar Série em CSV",
                data=csv_data,
                file_name="welltest_deconvolved_series.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with c_excel:
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                export_df.to_excel(writer, index=False, sheet_name="Deconvolucao")
            st.download_button(
                label="📥 Baixar Série em Excel (.xlsx)",
                data=output.getvalue(),
                file_name="welltest_deconvolved_series.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
