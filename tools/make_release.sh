#!/bin/sh
# Build the Zenodo upload archive from the current commit.
# Usage: tools/make_release.sh [version]
set -eu

version="${1:-1.0.0}"
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

if [ -n "$(git status --porcelain)" ]; then
    echo "warning: working tree is dirty; the archive is built from HEAD" >&2
fi

out="dist/autoinspect-$version"
rm -rf "$out"
mkdir -p "$out"
git archive --format=tar HEAD | tar -x -C "$out"

if [ -f paper.pdf ]; then
    cp paper.pdf "$out/paper.pdf"
else
    echo "note: paper.pdf is missing, so the archive will not contain the PDF" >&2
fi

(cd dist && rm -f "autoinspect-$version.zip" && zip -qr "autoinspect-$version.zip" "autoinspect-$version")
shasum -a 256 "dist/autoinspect-$version.zip"
