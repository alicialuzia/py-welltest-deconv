---
name: golden-benchmark-test
description: >-
  Procedimento de validação e execução dos testes de regressão de ouro contra a planilha Cenário C.
  Use esta skill para verificar a acurácia numérica ponto a ponto da deconvolução de pressão e derivada.
---

# Procedimento de Validação do Golden Dataset (Cenário C)

Esta skill orienta a validação numérica contra a planilha de referência validada:
`data/reference/v2 - Aplicação Laplace (4) - Cenário C.xlsm`.

## 1. Dados de Referência e Tolerâncias

A suíte de testes de regressão em `tests/test_golden_dataset.py` deve validar os seguintes pontos críticos:

| Ponto | Linha Excel | $t$ (h) | $\Delta p$ (psi) | $q$ (stb/d) | $\Delta p_u$ Alvo | Derivada Bourdet | Tolerância |
|---|---|---|---|---|---|---|---|
| Início do Teste | Linha 6 | $0,00096$ | $3,80$ | $800$ | $0,00478$ | $0,00470$ | $\pm 0,5\%$ |
| Pico (Hump) | Linha 16 | $0,12147$ | $293,65$ | $800$ | $0,36373$ | $0,20866$ | $\pm 0,5\%$ |
| Início IARF | Linha 26 | $3,60256$ | $556,07$ | $800$ | $0,69502$ | $0,03642$ | $\pm 0,5\%$ |
| Fim Drawdown | Linha 68 | $23,7626$ | $607,25$ | $800$ | $0,76340$ | $0,03618$ | $\pm 0,5\%$ |
| Início Fechamento | Linha 69 | $24,0002$ | $606,56$ | $0$ | $0,76373$ | $0,03599$ | $\pm 0,5\%$ |
| Buildup Médio | Linha 100 | $32,5226$ | $35,80$ | $0$ | $0,77356$ | $0,03243$ | $\pm 0,5\%$ |
| Fim do Teste 48h | Linha 133 | $48,0000$ | $18,30$ | $0$ | $0,78597$ | $0,02706$ | $\pm 1,0\%$ |

## 2. Passos para Execução dos Testes

1. Garantir que a planilha esteja presente em `data/reference/v2 - Aplicação Laplace (4) - Cenário C.xlsm`.
2. Executar o teste específico de benchmark:
   ```bash
   pytest tests/test_golden_dataset.py -v
   ```
3. Se houver divergência acima de $0,5\%$, verificar:
   - Se o parâmetro $N$ de Stehfest está configurado como $8$.
   - Se $I_1(s)$ está usando os índices corretos dos primeiros 2 pontos.
   - Se a derivada logarítmica está aplicando o produto pelo tempo $t \cdot \Delta p_u'(t)$.
