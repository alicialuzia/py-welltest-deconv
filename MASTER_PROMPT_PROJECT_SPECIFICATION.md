# Documento de Especificação Técnica & Master Prompt
## Projeto: `py-welltest-deconv` (Transformada de Laplace Numérica & Deconvolução para Análise de Testes de Poços)

> **Contexto:** Projeto acadêmico e profissional open-source para Engenharia de Petróleo, implementando a teoria seminal de **Mustafa Onur & A. C. Reynolds (SPE 36554, 1998)** e a deconvolução de **Roumboutsos & Stewart (SPE 18157, 1988)**.
> **Finalidade:** Substituir fluxos manuais de planilhas Excel por uma aplicação web científica de alta performance, 100% open-source, testada via TDD e pronta para deploy no GitHub e Streamlit Cloud.

---

## 1. O Master Prompt (Copie e Cole para Iniciar a Nova Sessão)

```markdown
Você atuará como Engenheiro de Software Científico Sênior especialista em Engenharia de Reservatórios e Desenvolvimento IA-First em Python.

### Objetivo
Desenvolver uma aplicação web científica open-source de alta performance chamada **`py-welltest-deconv`**, que implementa a Transformada Numérica de Laplace, a Inversão de Stehfest e a Deconvolução de Duhamel para análise de testes de poços (Well Test Analysis / Pressure Transient Analysis - PTA), baseada no artigo clássico:
- **SPE 36554 (1998):** *"Numerical Laplace Transformation of Sampled Data for Well-Test Analysis"* (Mustafa Onur & A. C. Reynolds).
- **SPE 18157 (1988):** *"A Direct Deconvolution or Convolution Algorithm for Well Test Analysis"* (A. Roumboutsos & G. Stewart).

---

### Pilares de Engenharia Obrigatórios

1. **AI-First & Autonomous Setup (Estilo Claude Code / Agentic Discovery):**
   - Antes de gerar código de produção, realize a fase de **Descoberta e Setup**:
     - Crie o arquivo `CLAUDE.md` / `PROJECT_RULES.md` definindo os padrões de código, comandos de teste e arquitetura.
     - Inspecione a planilha validada de referência (`v2 - Aplicação Laplace (4) - Cenário C.xlsm`) para extrair os benchmarks numéricos exatos (linhas 6, 26, 68, 69 e 133).
     - Estabeleça uma matriz de rastreabilidade entre as equações do artigo (Eq. 2, 5, 13, 14, 17, 18, 35, 36) e os módulos Python.

2. **Test-Driven Development (TDD Rigoroso com Pytest):**
   - Toda funcionalidade física e matemática deve ser precedida por um teste unitário:
     - **Teste 1:** Deconvolução analítica trivial para vazão constante ($q = 800 \implies \Delta p_u(t) = \Delta p(t) / 800$).
     - **Teste 2:** Inversão de Stehfest para funções com transformada analítica conhecida ($f(t) = t^3$, $e^{-at}$, degrau).
     - **Teste 3 (Regressão de Ouro):** Comparação exata ponto a ponto contra a planilha validada (`Cenário C`), com erro relativo menor que $0,1\%$ nas 128 linhas.
     - **Teste 4:** Imunidade a `#NUM!` na cauda tardia $I_3$ usando a Solução 2 (Linear) para qualquer sinal de inclinação ($m \le 0$).

3. **Arquitetura Limpa & Modular (Clean Architecture / Separation of Concerns):**
   - `src/core/math/`: Transformadas de Laplace ($I_1, I_2, I_3$), Stehfest ($N=4, 6, 8, 10, 12$).
   - `src/core/physics/`: Convolução de Duhamel, Deconvolução ($\bar{H}(s)$ e $\bar{H}'(s)$), Derivada de Bourdet com suavização $L$.
   - `src/core/reservoir/`: Diagnóstico de regimes de fluxo (Estocagem, Transição, IARF), estimativa de $k, S, C$ e retas semilog.
   - `src/io/`: Leitor de Excel (`.xlsm`/`.xlsx`) e CSV com validação de esquema via `Pydantic`.
   - `app.py`: Interface reativa em `Streamlit` com gráficos interativos via `Plotly`.

4. **Padrões Modernos de Python (Python 3.11+):**
   - Tipagem estática completa (`mypy` / `typing` com arrays tipados via `numpy.typing`).
   - Docstrings científicas estilo Google com equações em LaTeX.
   - Gerenciamento de dependências limpo via `pyproject.toml` ou `requirements.txt`.
   - Linter e formatador de alta velocidade com `ruff`.

---

### Formulação Matemática Exata a Implementar

1. **Decomposição no Espaço de Laplace (Eq. 2):**
   $$\bar{f}(s) = I_1(s) + I_2(s) + I_3(s) = \int_0^{t_1} e^{-st} f(t) dt + \int_{t_1}^{t_N} e^{-st} f(t) dt + \int_{t_N}^\infty e^{-st} f(t) dt$$

2. **Interpolação Linear por Partes para $I_2(s)$ (Eq. 5):**
   $$I_2(s) = \sum_{i=1}^{N-1} \left[ \frac{f_i e^{-s t_i}}{s} + \frac{d_i (e^{-s t_i} - e^{-s t_{i+1}})}{s^2} - \frac{f_{i+1} e^{-s t_{i+1}}}{s} \right]$$
   onde $d_i = \frac{f_{i+1} - f_i}{t_{i+1} - t_i}$ e $s_k = k \frac{\ln(2)}{t}$ ($k = 1, \dots, N$).

3. **Interpolação Precoce $I_1(s)$ (Eq. 13–14):**
   $$f(t) = \alpha_0 t^{\beta_0} \implies I_1(s) = \frac{\alpha_0}{s^{\beta_0 + 1}} \Gamma(\beta_0 + 1) \cdot P\left(\beta_0 + 1, \, s t_1\right)$$
   onde $P(a, x)$ é a função gama incompleta regularizada inferior (`scipy.special.gammainc`).

4. **Extrapolação Tardia $I_3(s)$ — Solução 2 Linear (Roumboutsos & Stewart, Eq. 17–18):**
   $$f_{ext}(t) = f_N + m(t - t_N) \implies I_3(s) = e^{-s t_N} \left( \frac{f_N}{s} + \frac{m}{s^2} \right)$$
   com $m = \frac{f_N - f_{N-1}}{t_N - t_{N-1}}$. **Sem uso de funções gama na cauda**, imune a quebras quando $m \le 0$.

5. **Deconvolução de Duhamel no Espaço de Laplace (Eq. 35–36):**
   $$\bar{\Delta p}_u(s) = \frac{\bar{\Delta p}(s)}{s \bar{q}(s)} \quad \text{(Pressão Unitária)}$$
   $$\mathcal{L}\left\{ \frac{d\Delta p_u}{dt} \right\} = \frac{\bar{\Delta p}(s)}{\bar{q}(s)} \quad \text{(Derivada da Pressão Unitária)}$$

6. **Inversão Numérica de Stehfest:**
   $$f(t) \approx \frac{\ln(2)}{t} \sum_{k=1}^N V_k \bar{f}\left( k \frac{\ln(2)}{t} \right)$$
   com coeficientes exatos $V_k$ para $N = 8$ (e configurável para $N \in \{4, 6, 8, 10, 12\}$).

7. **Derivada Logarítmica Diagnóstica de Bourdet:**
   $$\Delta p_{u,\text{Bourdet}}'(t) = t \cdot \frac{d\Delta p_u}{dt} = t \cdot \mathcal{L}^{-1}\left\{ \frac{\bar{\Delta p}(s)}{\bar{q}(s)} \right\}$$
   Com opção de algoritmo de diferenciação direta com suavização $L \in [0.1, 0.5]$:
   $$\left( t \frac{d\Delta p}{dt} \right)_i = \frac{\Delta p_{i+1} - \Delta p_{i-1}}{\ln(t_{i+1}/t_{i-1})}$$

---

### Recursos da Interface Web (Streamlit + Plotly)

- **Upload Dinâmico:** Arrastar e soltar de arquivos `.xlsm`, `.xlsx` ou `.csv` (com detecção automática das colunas de tempo, pressão e vazão).
- **Botão Demo:** "Carregar Teste de Referência (Drawdown 24h + Buildup 24h)".
- **Controles Interativos na Barra Lateral:**
  - Seletor do método de cauda $I_3$ (Solução 2 Linear vs. Lei de Potência).
  - Parâmetro $N$ de Stehfest (slider 4 a 12).
  - Propriedades do reservatório: espessura $h$, viscosidade $\mu$, fator volume de formação $B$, porosidade $\phi$, compressibilidade total $c_t$, raio do poço $r_w$.
- **Painel de Gráficos:**
  1. *Aba 1 (Histórico):* Gráfico cartesiano de $p_{wf}(t)$ e $q(t)$ ao longo das 48h.
  2. *Aba 2 (Gráfico Diagnóstico Log-Log):* Curva de $\Delta p_u(t)$ e Derivada de Bourdet interativa em escala log-log com identificação do patamar de IARF.
  3. *Aba 3 (Análise Semilog Especializada):* Reta semilog com regressão linear interativa ($R^2$, inclinação $m$, cálculo automático de $k$, $S$ e $C$).
  4. *Aba 4 (Tabela de Resultados & Download):* Exportação da série deconvolvida em CSV e Excel.

---

### Entregáveis Esperados

1. Código limpo, modular, documentado e 100% funcional.
2. Suíte de testes `pytest` cobrindo 100% dos módulos matemáticos com asserções numéricas.
3. Arquivo `requirements.txt` e `README.md` completo com badges, equações em KaTeX e instruções de deploy gratuito no Streamlit Cloud.

Inicie pelo **Passo 1: Setup do Ambiente e Especificação dos Testes Unitários de Ouro**.
```

---

## 2. Visão da Arquitetura do Software

```mermaid
flowchart TD
    subgraph Entrada ["Camada de Dados & Ingestão"]
        A["Arquivo Excel (.xlsm/.xlsx) ou CSV"] --> B["Data Loader & Schema Validator (Pydantic)"]
        B --> C["Série Temporal Limpa: t, p_wf, q"]
    end

    subgraph Core ["Motor Matemático & Físico (src/core)"]
        C --> D["Laplace Engine (Eq. 5, 14, 18)"]
        D --> E["Transformada da Pressão: dp_bar(s)"]
        D --> F["Transformada da Vazão: q_bar(s)"]
        E & F --> G["Deconvolution Engine (Eq. 35-36)"]
        G --> H1["H_bar(s) = dp_bar / (s * q_bar)"]
        G --> H2["H'_bar(s) = dp_bar / q_bar"]
        H1 --> I["Stehfest Inverter (N=8)"]
        H2 --> I
        I --> J1["Pressão Unitária: dp_u(t)"]
        I --> J2["Derivada Temporal: dp_u'(t)"]
        J2 --> K["Bourdet Log Derivative: t * dp_u'(t)"]
    end

    subgraph Interpretacao ["Camada de Interpretação PTA"]
        J1 & K --> L["Detecção de Regimes (Estocagem & IARF)"]
        L --> M["Cálculo de k (Permeabilidade), S (Dano) e C (Estocagem)"]
    end

    subgraph UI ["Interface Streamlit & Plotly (app.py)"]
        J1 & K --> N["Gráfico Diagnóstico Log-Log Interativo"]
        J1 --> O["Gráfico Especializado Semilog (R² = 99.8%)"]
        C --> P["Gráfico de Histórico de Pressão & Vazão"]
        M --> Q["Cards de Métricas do Reservatório"]
    end
```

---

## 3. Matriz de Benchmarks Numéricos de Validação (Golden Test Suite)

Para os testes de regressão do `pytest`, os seguintes valores foram extraídos da planilha validada [`v2 - Aplicação Laplace (4) - Cenário C.xlsm`](file:///c:/Users/wende/OneDrive/Documentos/p/v2%20-%20Aplica%C3%A7%C3%A3o%20Laplace%20(4)%20-%20Cen%C3%A1rio%20C.xlsm):

| Ponto / Linha | Tempo $t$ (h) | $\Delta p$ Medido (psi) | Vazão $q$ (stb/d) | $\Delta p_u$ Deconvolvido | Derivada de Bourdet Deconvolvida | Tolerância Pytest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linha 6 (Início)** | $0,00096$ | $3,80$ | $800$ | $0,00478\text{ psi/(stb/d)}$ | $0,00470\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 16 (Pico Hump)** | $0,12147$ | $293,65$ | $800$ | $0,36373\text{ psi/(stb/d)}$ | $0,20866\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 26 (Início IARF)** | $3,60256$ | $556,07$ | $800$ | $0,69502\text{ psi/(stb/d)}$ | $0,03642\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 68 (Fim Drawdown)** | $23,7626$ | $607,25$ | $800$ | $0,76340\text{ psi/(stb/d)}$ | $0,03618\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 69 (Fechamento)** | $24,0002$ | $606,56$ | $0$ | $0,76373\text{ psi/(stb/d)}$ | $0,03599\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 100 (Buildup Deconvolvido)**| $32,5226$ | $35,80$ | $0$ | $0,77356\text{ psi/(stb/d)}$ | $0,03243\text{ psi/(stb/d)}$ | $\pm 0,5\%$ |
| **Linha 133 (Final 48h)** | $48,0000$ | $18,30$ | $0$ | $0,78597\text{ psi/(stb/d)}$ | $0,02706\text{ psi/(stb/d)}$ | $\pm 1,0\%$ |

---

## 4. Guia Rápido de Deploy no GitHub & Streamlit Community Cloud

1. **Criar repositório no GitHub:**
   ```bash
   git init
   git add .
   git commit -m "feat: initial commit of well test deconvolution app"
   git branch -M main
   git remote add origin https://github.com/SEU_USUARIO/well-test-laplace-deconv.git
   git push -u origin main
   ```
2. **Conectar ao Streamlit Community Cloud:**
   - Acesse [share.streamlit.io](https://share.streamlit.io) e faça login com sua conta do GitHub.
   - Clique em **"New app"**.
   - Selecione o repositório, o branch `main` e o arquivo principal `app.py`.
   - Clique em **"Deploy!"**.
   - Em menos de 2 minutos, a aplicação estará no ar com uma URL pública (ex: `https://well-test-deconv.streamlit.app`).
