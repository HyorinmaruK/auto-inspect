#!/bin/bash
# Assemble paper.tex from rev/ parts and the v1.1 bibliography, then build.
set -e
cd "$(dirname "$0")/.."
s=$(grep -n '^\\begin{thebibliography}' paper_v1.1.tex | cut -d: -f1)
e=$(grep -n '^\\end{thebibliography}' paper_v1.1.tex | cut -d: -f1)
{
  cat rev/macros.tex rev/partA.tex rev/partB.tex
  echo '\begingroup\small'
  sed -n "${s},$((e-1))p" paper_v1.1.tex | grep -v '^\\ifanonymous\\else\\ifpartial\\else$' | grep -v '^\\fi\\fi$'
  cat rev/newbib.tex
  echo '\end{thebibliography}'
  echo '\endgroup'
  cat rev/partC.tex
  echo '\end{document}'
} > paper.tex
/workspace/papers2/tools/tectonic -X compile paper.tex --keep-logs >/tmp/tect_ai.log 2>&1 || { tail -30 /tmp/tect_ai.log; exit 1; }
grep -iE 'warning.*(undefined|multiply)' /tmp/tect_ai.log | head
pdfinfo paper.pdf | grep Pages
