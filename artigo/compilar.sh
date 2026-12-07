#!/bin/sh
# Compila main.tex e recompila sozinho a cada alteração salva nos .tex, .bib ou figuras.
# O PDF fica em artigo/main.pdf; arquivos auxiliares em artigo/build/.
# Uso: sh artigo/compilar.sh      (Ctrl+C para parar)
#      sh artigo/compilar.sh -1   (compila uma vez e sai)
cd "$(dirname "$0")" || exit 1
modo="-pvc"
[ "$1" = "-1" ] && modo=""
exec latexmk -pdf $modo -auxdir=build -emulate-aux-dir -interaction=nonstopmode \
  -file-line-error main.tex
