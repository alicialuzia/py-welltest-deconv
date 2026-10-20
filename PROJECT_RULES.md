# Regras e Diretrizes do Projeto: `py-welltest-deconv`

## 1. Visão Geral e Fundamentação Teórica
- **Artigos Base:**
  - Mustafa Onur & A. C. Reynolds (SPE 36554, 1998): *"Numerical Laplace Transformation of Sampled Data for Well-Test Analysis"*.
  - A. Roumboutsos & G. Stewart (SPE 18157, 1988): *"A Direct Deconvolution or Convolution Algorithm for Well Test Analysis"*.
- **Objetivo:** Aplicação científica em Python para Transformada Numérica de Laplace, Inversão de Stehfest e Deconvolução de Duhamel na Análise de Testes de Pressão em Poços de Petróleo (PTA).

---

## 2. Padrões de Git, UX e Versionamento
- **Entrada de Dados UI-First:** O sistema prioriza a inserção e edição direta de séries temporais pela interface (`st.data_editor`), permitindo entrada manual e cópia/cola direta da área de transferência. Os dados do Cenário C servem como conjunto inicial / demo embutido.
- **Fluxo:** Repositório privado em `https://github.com/alicialuzia/py-welltest-deconv`.
- **Branch Principal:** `main`.
- **Padrão de Mensagens:** Commits Semânticos em **Português (pt-BR)**:
  - `feat: [descrição]` para novas funcionalidades.
  - `fix: [descrição]` para correção de bugs.
  - `docs: [descrição]` para documentação e especificações.
  - `test: [descrição]` para inclusão ou ajuste de testes.
  - `refactor: [descrição]` para refatorações que não alteram comportamento.
  - `chore: [descrição]` para tarefas de manutenção, dependências e setup.
- **Autoria:** **Sem qualquer inclusão de co-autoria** (ex: proibido adicionar trailers `Co-authored-by:` de IA/Antigravity). Autor: `alicialuzia <alicialuzia2000@gmail.com>`.

---

## 3. Arquitetura do Software (`src/`)

```
ProjetoWEB/
├── app.py                      # Interface Streamlit e gráficos Plotly
├── pyproject.toml              # Metadados e dependências do projeto
├── requirements.txt            # Dependências fixadas
├── MASTER_PROMPT_PROJECT_SPECIFICATION.md
├── PROJECT_RULES.md            # Este arquivo de governança
├── AGENTS.md                   # Instruções para Antigravity (AGY) e Gemini Flash
├── .agents/                    # Configurações e skills do AGY
│   └── skills/
├── data/
│   └── reference/              # Planilha de referência validada (Cenário C)
├── src/
│   ├── core/
│   │   ├── math/
│   │   │   ├── __init__.py
│   │   │   ├── laplace.py      # Integrais I1 (Eq. 14), I2 (Eq. 5) e I3 (Eq. 18)
│   │   │   └── stehfest.py     # Inversão numérica de Stehfest (N=4, 6, 8, 10, 12)
│   │   ├── physics/
│   │   │   ├── __init__.py
│   │   │   ├── duhamel.py      # Deconvolução H_bar(s) e H'_bar(s) (Eq. 35 e 36)
│   │   │   └── bourdet.py      # Derivada logarítmica de Bourdet com suavização L
│   │   └── reservoir/
│   │       ├── __init__.py
│   │       ├── regimes.py      # Diagnóstico de regimes (Estocagem, Transição, IARF)
│   │       └── analysis.py     # Cálculo de k, S, C e regressão semilog
│   └── io/
│       ├── __init__.py
│       ├── demo_loader.py      # Provedor do dataset demo de referência (Cenário C)
│       └── models.py           # Modelos de validação Pydantic dos dados da tabela
└── tests/
    ├── __init__.py
    ├── conftest.py             # Fixtures e dados de teste de ouro
    ├── test_math_laplace.py    # Testes unitários de I1, I2 e I3
    ├── test_stehfest.py        # Testes de Stehfest com transformadas analíticas
    ├── test_deconvolution.py   # Teste trivial (q cte) e deconvolução completa
    └── test_golden_dataset.py  # Regressão de Ouro ponto a ponto (Cenário C)
```

---

## 4. Matriz de Rastreabilidade Matemática (SPE 36554 & SPE 18157)

| Equação | Descrição Física / Matemática | Módulo de Implementação |
|---|---|---|
| **Eq. 2** | Decomposição $\bar{f}(s) = I_1(s) + I_2(s) + I_3(s)$ | `src/core/math/laplace.py` |
| **Eq. 5** | Interpolação linear por partes para $I_2(s)$ | `src/core/math/laplace.py` |
| **Eq. 13-14** | Interpolação precoce $I_1(s) = \frac{\alpha_0}{s^{\beta_0+1}} \Gamma(\beta_0+1) P(\beta_0+1, s t_1)$ | `src/core/math/laplace.py` |
| **Eq. 17-18** | Extrapolação tardia $I_3(s) = e^{-s t_N} (f_N / s + m / s^2)$ (Solução 2 Linear) | `src/core/math/laplace.py` |
| **Eq. 35** | Deconvolução de Pressão Unitária $\bar{\Delta p}_u(s) = \frac{\bar{\Delta p}(s)}{s \bar{q}(s)}$ | `src/core/physics/duhamel.py` |
| **Eq. 36** | Derivada de Pressão Unitária $\mathcal{L}\{\Delta p_u'\} = \frac{\bar{\Delta p}(s)}{\bar{q}(s)}$ | `src/core/physics/duhamel.py` |
| **Stehfest** | Inversor Numérico $f(t) \approx \frac{\ln(2)}{t} \sum_{k=1}^N V_k \bar{f}(k \ln 2 / t)$ | `src/core/math/stehfest.py` |
| **Bourdet** | Derivada de Bourdet $\Delta p_{u,\text{Bourdet}}'(t) = t \cdot \Delta p_u'(t)$ | `src/core/physics/bourdet.py` |

---

## 5. Benchmarks Numéricos de Validação (Golden Suite - Cenário C)

| Ponto | Tempo $t$ (h) | $\Delta p$ Medido (psi) | Vazão $q$ (stb/d) | $\Delta p_u$ Alvo | Derivada Bourdet Alvo | Tolerância |
|---|---|---|---|---|---|---|
| **Linha 6** | $0,00096$ | $3,80$ | $800$ | $0,00478\text{ psi/(stb/d)}$ | $0,00470\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 16** | $0,12147$ | $293,65$ | $800$ | $0,36373\text{ psi/(stb/d)}$ | $0,20866\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 26** | $3,60256$ | $556,07$ | $800$ | $0,69502\text{ psi/(stb/d)}$ | $0,03642\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 68** | $23,7626$ | $607,25$ | $800$ | $0,76340\text{ psi/(stb/d)}$ | $0,03618\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 69** | $24,0002$ | $606,56$ | $0$ | $0,76373\text{ psi/(stb/d)}$ | $0,03599\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 100** | $32,5226$ | $35,80$ | $0$ | $0,77356\text{ psi/(stb/d)}$ | $0,03243\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 133** | $48,0000$ | $18,30$ | $0$ | $0,78597\text{ psi/(stb/d)}$ | $0,02706\text{ psi/(stb/d)}$ | $\pm 1,0\%$ |

---

## 6. Comandos Padrão
- Executar testes: `pytest -v`
- Testes com cobertura: `pytest --cov=src -v`
- Linter: `ruff check .`
- Executar Streamlit: `streamlit run app.py`
