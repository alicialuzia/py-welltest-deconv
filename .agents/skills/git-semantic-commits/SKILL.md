---
name: git-semantic-commits
description: >-
  Diretrizes obrigatórias para realização de commits semânticos em português (pt-BR)
  e garantia de ausência total de trailers de co-autoria do Antigravity ou de ferramentas de IA.
---

# Padrão de Commits Semânticos & Autoria (pt-BR)

Esta skill define as regras inegociáveis de versionamento no Git para o projeto `py-welltest-deconv`.

## 1. Regra de Autoria (Sem Co-Autoria)

- **Autor único:** Alicia (`alicia@users.noreply.github.com`).
- **PROIBIÇÃO:** Em nenhuma hipótese deve ser inserido o trailer `Co-authored-by:` referente ao Antigravity, Google, Gemini ou qualquer assistente de IA.
- A mensagem de commit deve ser limpa, contendo apenas o cabeçalho semântico e opcionalmente uma descrição objetiva do trabalho realizado.

## 2. Tipos Semânticos Permitidos

| Prefixo | Finalidade | Exemplo |
|---|---|---|
| `feat:` | Nova funcionalidade ou cálculo | `feat: implementar extrapolacao linear da cauda I3` |
| `fix:` | Correção de bug ou divergência numérica | `fix: corrigir indice de tempo na integral precoce I1` |
| `test:` | Adição ou alteração de testes unitários | `test: adicionar benchmarks de regressao da linha 26` |
| `refactor:` | Refatoração de código sem alteração lógica | `refactor: modularizar coeficientes de stehfest` |
| `docs:` | Atualização de documentação ou regras | `docs: atualizar matriz de rastreabilidade matematica` |
| `chore:` | Configuração, dependências e setup | `chore: configurar regras agy e skills em .agents` |

## 3. Checklist Antes de Comitar

1. Rodar `ruff check .` e `pytest` para assegurar que nada quebrou.
2. Conferir `git status` e `git diff` antes de `git add`.
3. Escrever a mensagem no imperativo/presente em pt-BR (ex: `feat: adicionar motor de convolucao`).
4. Verificar se não há trailers automáticos injetados.
