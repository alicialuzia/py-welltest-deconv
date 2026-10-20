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
from src.core.reservoir.regimes import detect_iarf_regime, detect_storage_regime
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

        i3_choice = st.selectbox("Extrapolação Tardia (I3)", ["linear"], format_func=lambda x: "Solução 2 Linear (Roumboutsos & Stewart)")
        st.caption("Imune a erros numéricos para qualquer declínio de pressão.")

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
regime_iarf = None
regime_storage = None
res_params = None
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
    regime_iarf = detect_iarf_regime(result.t, result.bourdet_derivative)
    regime_storage = detect_storage_regime(result.t, result.dp_u, result.bourdet_derivative)

    # Regressão semilog no regime de IARF detectado
    semilog_res = semilog_regression(
        result.t,
        result.dp_u,
        t_start=regime_iarf.t_start if regime_iarf.detected else None,
        t_end=regime_iarf.t_end if regime_iarf.detected else None,
    )

    res_params = calculate_reservoir_parameters(
        props,
        slope_mu=semilog_res.slope_mu,
        dpu_1h=semilog_res.dpu_1h,
    )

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
elif result is not None and res_params is not None:
    st.divider()

    # Cards de Resumo das Propriedades do Reservatório
    st.subheader("📊 Resultados da Interpretação PTA")

    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    with m_col1:
        st.metric(
            label="Permeabilidade (k)",
            value=f"{res_params['k_md']:.2f} md",
            help="Calculada a partir da inclinação semilog unitária m_u na faixa de escoamento radial infinito (IARF).",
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
            help="Inclinação da reta Delta p_u versus log10(t).",
        )
    with m_col5:
        st.metric(
            label="Qualidade do Ajuste (R²)",
            value=f"{semilog_res.r_squared * 100:.2f}%",
            help="Coeficiente de determinação da regressão linear de IARF.",
        )

    # Abas com Gráficos Interativos Plotly
    tab_loglog, tab_semilog, tab_history, tab_table = st.tabs([
        "📈 Gráfico Diagnóstico Log-Log",
        "📐 Análise Semilog de IARF",
        "⏱️ Histórico de Pressão & Vazão",
        "📥 Tabela Completa & Download",
    ])

    # --------------------------------------------------------------------------
    # ABA 1: GRÁFICO DIAGNÓSTICO LOG-LOG (BOURDET)
    # --------------------------------------------------------------------------
    with tab_loglog:
        fig_log = go.Figure()

        # Curva de Pressão Unitária Deconvolvida
        fig_log.add_trace(
            go.Scatter(
                x=result.t,
                y=result.dp_u,
                mode="lines+markers",
                name="Δp_u Deconvolvida",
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
                name="Derivada de Bourdet t·Δp_u'",
                line=dict(color="#ef4444", width=2.5),
                marker=dict(size=4),
            )
        )

        # Destaque do patamar de IARF
        if regime_iarf.detected:
            fig_log.add_trace(
                go.Scatter(
                    x=[regime_iarf.t_start, regime_iarf.t_end],
                    y=[regime_iarf.plateau_value, regime_iarf.plateau_value],
                    mode="lines",
                    name=f"Patamar IARF ({regime_iarf.plateau_value:.4f})",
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

        # Reta de Regressão Linear no IARF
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
            title="Análise Semilog Especializada de IARF (Semi-Log Plot)",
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
