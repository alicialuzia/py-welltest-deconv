# py-welltest-deconv

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

> **Aplicação Web Científica para Transformada Numérica de Laplace, Inversão de Stehfest e Deconvolução de Duhamel em Análise de Testes de Poços (Pressure Transient Analysis - PTA).**

---

## 📌 Contexto & Teoria

Este projeto implementa os algoritmos seminais para testes de poços com vazão variável e histórico de produção e fechamento (*drawdown* + *buildup*):
- **SPE 36554 (1998):** *"Numerical Laplace Transformation of Sampled Data for Well-Test Analysis"* (Mustafa Onur & A. C. Reynolds).
- **SPE 18157 (1988):** *"A Direct Deconvolution or Convolution Algorithm for Well Test Analysis"* (A. Roumboutsos & G. Stewart).

### Formulação Principal
1. **Decomposição no Espaço de Laplace (Eq. 2):**
   $$\bar{f}(s) = I_1(s) + I_2(s) + I_3(s) = \int_0^{t_1} e^{-st} f(t) dt + \int_{t_1}^{t_N} e^{-st} f(t) dt + \int_{t_N}^\infty e^{-st} f(t) dt$$

2. **Interpolação Linear por Partes para $I_2(s)$ (Eq. 5):**
   $$I_2(s) = \sum_{i=1}^{N-1} \left[ \frac{f_i e^{-s t_i}}{s} + \frac{d_i (e^{-s t_i} - e^{-s t_{i+1}})}{s^2} - \frac{f_{i+1} e^{-s t_{i+1}}}{s} \right]$$

3. **Extrapolação Tardia $I_3(s)$ — Solução 2 Linear (Eq. 17-18):**
   $$I_3(s) = e^{-s t_N} \left( \frac{f_N}{s} + \frac{m}{s^2} \right), \quad m = \frac{f_N - f_{N-1}}{t_N - t_{N-1}}$$

4. **Deconvolução de Duhamel (Eq. 35-36):**
   $$\bar{\Delta p}_u(s) = \frac{\bar{\Delta p}(s)}{s \bar{q}(s)}, \quad \mathcal{L}\left\{ \frac{d\Delta p_u}{dt} \right\} = \frac{\bar{\Delta p}(s)}{\bar{q}(s)}$$

---

## 🚀 Como Executar

### 1. Pré-requisitos
- Python 3.11 ou superior
- Git

### 2. Instalação das Dependências
```bash
pip install -r requirements.txt
```

### 3. Executando os Testes Unitários
```bash
pytest -v
```

### 4. Iniciando a Aplicação Web
```bash
streamlit run app.py
```

---

## ☁️ Deploy no Streamlit Community Cloud

1. Crie um repositório no seu GitHub:
   ```bash
   git remote add origin https://github.com/SEU_USUARIO/py-welltest-deconv.git
   git branch -M main
   git push -u origin main
   ```
2. Acesse [share.streamlit.io](https://share.streamlit.io).
3. Selecione o repositório, a branch `main` e o arquivo `app.py`.
4. Clique em **Deploy**.

---

## 📝 Padrão de Commits
O projeto adota Conventional Commits em Português (pt-BR):
- `feat:` Nova funcionalidade
- `fix:` Correção de bug
- `docs:` Documentação
- `test:` Testes automatizados
- `refactor:` Refatoração de código
- `chore:` Configurações e dependências
