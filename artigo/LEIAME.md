# Artigo 1 (pasta para o Overleaf)

Como usar: no Overleaf, *New Project > Upload Project* e envie o `.zip` desta pasta, ou
arraste a pasta inteira para um projeto existente. Compilador: pdfLaTeX (BibTeX roda sozinho).

- `main.tex`: classe `abntex2` (modo artigo) e citações autor-data ABNT (`abntex2cite`, opção `alf`)
- `secoes/`: um arquivo por seção (resumo, introdução, material e métodos, resultados e discussão, conclusões, agradecimentos)
- `referencias.bib`: só referências conferidas; campos com [CONFIRMAR] precisam de checagem
- `figuras/`: cópias das figuras do repositório (`../figuras`); regenerar lá e copiar de novo se mudarem

Citações no texto: `\cite{chave}` gera (AUTOR, ano) e `\citeonline{chave}` gera Autor (ano).
Marcadores [INSERIR REFERÊNCIA] e [INSERIR VALOR] indicam pontos que dependem de literatura ou de análises ainda não feitas.

## Compilar localmente

`sh artigo/compilar.sh` compila e fica observando: a cada alteração salva em `.tex`, `.bib` ou
figuras, o `main.pdf` é refeito (auxiliares em `build/`). `sh artigo/compilar.sh -1` compila uma
vez. Requer TeX Live com abntex2 e latexmk. `main.pdf` e `build/` não vão para o git nem para o
Overleaf.
