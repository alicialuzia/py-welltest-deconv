# CLAUDE.md - Diretrizes para Agentes de Código

Consulte o arquivo [PROJECT_RULES.md](file:///c:/Users/alici/OneDrive/Documentos/Engenharia%20de%20Petróleo/TCC/ProjetoWEB/PROJECT_RULES.md) para regras detalhadas de arquitetura, padrões matemáticos e matriz de rastreabilidade.

### Regras Principais
1. **Commits:** Semânticos em Português (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
2. **Co-autoria:** Proibida qualquer menção ou inclusão de trailer `Co-authored-by:`.
3. **Padrão de Código:** Python 3.11+, tipagem estática rigorosa (`numpy.typing`), docstrings Google Style com formulação matemática.
4. **TDD Obrigatório:** Testes unitários com `pytest` antes do código de produção.
5. **Benchmarks:** Os testes de regressão devem validar os valores numéricos da planilha de referência `Cenário C`.
