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

        i3_choice = st.selectbox(
            "Extrapolação Tardia (I3)",
            ["log_linear", "linear"],
            index=0,
            format_func=lambda x: (
                "Log-Linear com Função Gama (SPE 36554, Eq. 22 - Padrão)"
                if x == "log_linear"
                else "Solução 2 Linear (Roumboutsos & Stewart, SPE 18157)"
            ),
            help="Selecione o modelo matemático para a integral assintótica I3(s) no infinito.",
        )
        if i3_choice == "log_linear":
            st.caption("Extrapolação assintótica log-linear ajustada via mínimos quadrados com função gama incompleta (Onur & Reynolds, SPE 36554, Eq. 22).")
        else:
            st.caption("Extrapolação linear por dois pontos no final do teste (Roumboutsos & Stewart, SPE 18157).")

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
        i3_method=i3_choice,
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
        col_chk, _ = st.columns([2.5, 1.5])
        with col_chk:
            show_compare_i3 = st.checkbox(
                "🔍 Sobrepor método alternativo de I3 para comparação direta",
                value=False,
                key="show_compare_i3_toggle",
                help="Sobrepõe no gráfico diagnótico a curva calculada com o outro método de extrapolação I3.",
            )

        alt_method = "linear" if i3_choice == "log_linear" else "log_linear"
        alt_label = "Solução Linear" if alt_method == "linear" else "Função Gama"
        curr_label = "Função Gama (Eq. 22)" if i3_choice == "log_linear" else "Solução Linear"

        fig_log = go.Figure()

        # Curva de Pressão Unitária Deconvolvida
        fig_log.add_trace(
            go.Scatter(
                x=result.t,
                y=result.dp_u,
                mode="lines+markers",
                name=f"Δp_u ({curr_label})",
                line=dict(color="#3b82f6", width=2.5),
                marker=dict(size=4),
            )
        )

        # Curva da Derivada Diagnóstica de Bourdet
        fig_log.add_trace(
            go.Scatter(
                x=result.t,
                y=result.bourdet_derivative,
                mode="lines+markers",
                name=f"Derivada Bourdet ({curr_label})",
                line=dict(color="#ef4444", width=2.5),
                marker=dict(size=4),
            )
        )

        result_alt = None
        if show_compare_i3:
            try:
                result_alt = deconvolve(
                    t=t_calc,
                    delta_p=dp_calc,
                    q=q_calc,
                    n_stehfest=n_stehfest,
                    i3_method=alt_method,
                )
                fig_log.add_trace(
                    go.Scatter(
                        x=result_alt.t,
                        y=result_alt.bourdet_derivative,
                        mode="lines",
                        name=f"Derivada Bourdet ({alt_label})",
                        line=dict(color="#f59e0b", width=2.2, dash="dash"),
                    )
                )
            except Exception:
                result_alt = None

        # Destaque do patamar de FRT
        fig_log.add_trace(
            go.Scatter(
                x=[active_t_start, active_t_end],
                y=[active_plateau, active_plateau],
                mode="lines",
                name=f"Patamar FRT ({active_plateau:.4f})",
                line=dict(color="#10b981", width=3, dash="dash"),
            )
        )

        fig_log.update_xaxes(
            type="log",
            title_text="Tempo t (horas)",
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )
        fig_log.update_yaxes(
            type="log",
            title_text="Δp_u e Derivada [psi/(stb/d)]",
            gridcolor="rgba(128, 128, 128, 0.2)",
            zerolinecolor="rgba(128, 128, 128, 0.2)",
        )
        fig_log.update_layout(
            title="Gráfico Diagnóstico Log-Log Deconvolvido (Bourdet)",
            hovermode="x unified",
            height=580,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02, bgcolor="rgba(128, 128, 128, 0.1)"),
        )

        st.plotly_chart(fig_log, use_container_width=True, theme="streamlit")

        with st.expander("ℹ️ Entenda por que a mudança de I3 altera apenas a cauda final do gráfico"):
            st.markdown(
                r"""
                **Fundamentação Físico-Matemática:**
                * **Papel de $I_3$:** A integral assintótica $I_3(s) = \int_{t_N}^{\infty} e^{-st} f_{\text{ext}}(t) dt$ representa a extrapolação para além do último ponto medido no teste ($t > t_N$).
                * **Amortecimento Exponencial:** Na inversão de Stehfest ($s_j = j \ln 2 / t$), o termo $e^{-s_j t_N} = \exp(-j \frac{t_N}{t} \ln 2)$ decai exponencialmente. Para tempos iniciais e intermediários ($t \ll t_N$), $s_j t_N \gg 1$, logo $e^{-s_j t_N} \approx 0$ ($< 10^{-15}$).
                * **Domínio de $I_1$ e $I_2$:** O período de estocagem, a transição e todo o patamar de FRT são governados **100% por $I_1$ e $I_2$**, de modo que a escolha de $I_3$ tem **impacto zero** sobre a determinação de permeabilidade ($k$), skin ($s$) e estocagem ($C$).
                * **Efeito no Final do Teste ($t \to t_N$):** A diferença entre a Função Gama e a Solução Linear atua exclusivamente nos últimos pontos ($t \approx 40$ a $48\text{ h}$), onde a derivada de Bourdet apresenta variação de **~12,5%** e a pressão unitária varia menos de **0,03%**.
                """
            )
            if show_compare_i3 and result_alt is not None:
                tail_n = min(8, len(result.t))
                gama_res = result if i3_choice == "log_linear" else result_alt
                linear_res = result_alt if i3_choice == "log_linear" else result
                tail_df = pd.DataFrame({
                    "Tempo t (h)": np.round(gama_res.t[-tail_n:], 2),
                    "Δp_u Gama": np.round(gama_res.dp_u[-tail_n:], 5),
                    "Δp_u Linear": np.round(linear_res.dp_u[-tail_n:], 5),
                    "Derivada Gama": np.round(gama_res.bourdet_derivative[-tail_n:], 5),
                    "Derivada Linear": np.round(linear_res.bourdet_derivative[-tail_n:], 5),
                })
                tail_df["Dif. Derivada (%)"] = np.round(
                    np.abs(tail_df["Derivada Gama"] - tail_df["Derivada Linear"])
                    / np.maximum(tail_df["Derivada Gama"], 1e-12)
                    * 100.0,
                    2,
                )
                st.dataframe(tail_df, use_container_width=True, hide_index=True)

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
