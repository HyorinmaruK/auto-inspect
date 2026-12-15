#!/bin/sh
# Build the arXiv source tarball: paper.tex, figure PDFs and generated tables.
# Usage: tools/make_arxiv_source.sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

if [ ! -f paper.pdf ]; then
    echo "warning: paper.pdf is missing; build it first to check the source" >&2
fi

stage="dist/arxiv"
rm -rf "$stage"
mkdir -p "$stage/figs"

cp paper.tex "$stage/paper.tex"
cp figs/*.pdf "$stage/figs/"
cp figs/table_*.tex "$stage/figs/"

rm -f dist/arxiv-source.tar.gz
tar -czf dist/arxiv-source.tar.gz -C "$stage" paper.tex figs

echo "dist/arxiv-source.tar.gz"
tar -tzf dist/arxiv-source.tar.gz
