#!/bin/sh
# Build the code-only upload archive: simulator, records, analysis and tests.
# Usage: tools/make_code_release.sh [version]
set -eu

version="${1:-1.0.0}"
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

if [ -n "$(git status --porcelain)" ]; then
    echo "warning: working tree is dirty; the archive is built from HEAD" >&2
fi

out="dist/autoinspect-code-$version"
rm -rf "$out"
mkdir -p "$out"

# Only the tracked files needed to run the study and check its numbers. The
# manuscript, its build and the release metadata are deliberately excluded.
git ls-files | grep -E '^(main_results\.py|README\.md|LICENSE|LICENSE-DATA\.md|requirements(-analysis|-realscan)?\.txt|sim/.*\.py|tests/.*\.py|figs/[^/]+\.py|figs/[^/]+\.jsonl|figs/report[^/]*\.txt|tools/build_realscan\.py|data/realscan/[^/]+)$' |
while IFS= read -r f; do
    mkdir -p "$out/$(dirname "$f")"
    git show "HEAD:$f" > "$out/$f"
done

(cd dist && rm -f "autoinspect-code-$version.zip" && zip -qr "autoinspect-code-$version.zip" "autoinspect-code-$version")
shasum -a 256 "dist/autoinspect-code-$version.zip"
