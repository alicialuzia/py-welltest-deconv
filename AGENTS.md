# Instruções de Projeto para Antigravity (AGY) & Gemini Flash

## Identificação do Projeto
- **Nome:** `py-welltest-deconv`
- **Domínio:** Engenharia de Reservatórios / Pressure Transient Analysis (PTA)
- **Modelos & Ferramental:** Antigravity CLI (AGY) + Gemini Flash
- **Linguagem & Ambiente:** Python 3.12 (tipagem estática via `numpy.typing`, linter `ruff`, testes `pytest`)

---

## 1. Diretrizes de Versionamento Git e Commits
- **Língua das Mensagens:** Português do Brasil (pt-BR).
- **Padrão Semântico (Conventional Commits):**
  - `feat:` Novas funcionalidades ou modelos matemáticos.
  - `fix:` Correções de bugs ou ajustes numéricos.
  - `docs:` Atualizações em documentação, especificações ou README.
  - `test:` Criação ou ajuste de testes unitários e de benchmark.
  - `refactor:` Refatoração de código sem alteração de comportamento externo.
  - `chore:` Manutenção, dependências, scripts e configurações de ambiente.
- **Regra Rígida de Autoria:**
  - **PROIBIDO incluir trailers de co-autoria** (`Co-authored-by:`) de ferramentas ou IAs (especialmente Antigravity).
  - O autor deve permanecer exclusivamente **alicialuzia** (`alicialuzia2000@gmail.com`).
  - O repositório permanecerá local por enquanto, com posterior publicação no GitHub.

---

## 2. Princípios de Engenharia, UX & TDD com Gemini Flash
- **Entrada de Dados UI-First:** O sistema prioriza a inserção e edição direta de dados pela interface (via `st.data_editor` do Streamlit, permitindo entrada manual e cópia/cola da área de transferência). A planilha validada do `Cenário C` serve como conjunto inicial de dados / botão demo embutido.
- **TDD Rigoroso:** Nenhum código de produção em `src/` deve ser escrito antes de seu respectivo teste unitário em `tests/`.
- **Validação Imediata:** Sempre execute `pytest` após qualquer modificação em módulos matemáticos ou físicos.
- **Alta Eficiência de Tokens:** Como o modelo ativo é o Gemini Flash, foque em respostas diretas, estruturação modular limpa e use as skills instaladas em `.agents/skills/` sob demanda.
- **Linter & Qualidade:** Manter compatibilidade com `ruff check .` e tipagem estática.

---

## 3. Matriz de Rastreabilidade Matemática (SPE 36554 & SPE 18157)

| Equação | Descrição | Módulo Alvo |
|---|---|---|
| **Eq. 2** | Decomposição $\bar{f}(s) = I_1(s) + I_2(s) + I_3(s)$ | `src/core/math/laplace.py` |
| **Eq. 5** | Interpolação linear por partes de $I_2(s)$ com $d_i = \frac{f_{i+1}-f_i}{t_{i+1}-t_i}$ | `src/core/math/laplace.py` |
| **Eq. 13–14** | Precoce $I_1(s) = \frac{\alpha_0}{s^{\beta_0+1}} \Gamma(\beta_0+1) P(\beta_0+1, s t_1)$ via `scipy.special.gammainc` | `src/core/math/laplace.py` |
| **Eq. 17–18** | Cauda tardia $I_3(s) = e^{-s t_N} (f_N / s + m / s^2)$ (Solução 2 Linear de Roumboutsos & Stewart) | `src/core/math/laplace.py` |
| **Eq. 35** | Deconvolução de Pressão Unitária $\bar{\Delta p}_u(s) = \frac{\bar{\Delta p}(s)}{s \bar{q}(s)}$ | `src/core/physics/duhamel.py` |
| **Eq. 36** | Derivada de Pressão Unitária $\mathcal{L}\{\Delta p_u'\} = \frac{\bar{\Delta p}(s)}{\bar{q}(s)}$ | `src/core/physics/duhamel.py` |
| **Stehfest** | Inversor Numérico com coeficientes $V_k$ para $N \in \{4, 6, 8, 10, 12\}$ | `src/core/math/stehfest.py` |
| **Bourdet** | Derivada Logarítmica Diagnóstica $\Delta p_{u,\text{Bourdet}}'(t) = t \cdot \Delta p_u'(t)$ | `src/core/physics/bourdet.py` |

---

## 4. Benchmarks de Validação (Golden Suite - Cenário C)
Arquivo de validação: `data/reference/v2 - Aplicação Laplace (4) - Cenário C.xlsm`.

| Ponto / Linha | Tempo $t$ (h) | $\Delta p$ Medido (psi) | Vazão $q$ (stb/d) | $\Delta p_u$ Alvo | Derivada Bourdet Alvo | Tolerância |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linha 6 (Início)** | $0,00096$ | $3,80$ | $800$ | $0,00478$ | $0,00470$ | $\pm 0,5\%$ |
| **Linha 16 (Pico)** | $0,12147$ | $293,65$ | $800$ | $0,36373$ | $0,20866$ | $\pm 0,5\%$ |
| **Linha 26 (IARF)** | $3,60256$ | $556,07$ | $800$ | $0,69502$ | $0,03642$ | $\pm 0,5\%$ |
| **Linha 68 (Fim DD)** | $23,7626$ | $607,25$ | $800$ | $0,76340$ | $0,03618$ | $\pm 0,5\%$ |
| **Linha 69 (Shut-in)** | $24,0002$ | $606,56$ | $0$ | $0,76373$ | $0,03599$ | $\pm 0,5\%$ |
| **Linha 100 (Buildup)** | $32,5226$ | $35,80$ | $0$ | $0,77356$ | $0,03243$ | $\pm 0,5\%$ |
| **Linha 133 (Final 48h)** | $48,0000$ | $18,30$ | $0$ | $0,78597$ | $0,02706$ | $\pm 1,0\%$ |

---

## 5. Skills do AGY Disponíveis (`.agents/skills/`)
- `pta-numerical-laplace`: Fórmulas e implementação da Transformada Numérica de Laplace e Stehfest.
- `golden-benchmark-test`: Procedimento de verificação e asserção contra a planilha de referência `Cenário C`.
- `git-semantic-commits`: Validação de mensagens semânticas em pt-BR e veto de co-autoria.
