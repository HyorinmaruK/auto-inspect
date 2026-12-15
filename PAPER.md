# Building and releasing the manuscript

This file documents the manuscript build and the release packaging. The code and
data are described in `README.md`.

## Building the manuscript

```sh
tectonic paper.tex          # named version: paper.pdf
tectonic paper_anon.tex     # double-blind version: paper_anon.pdf
```

(The partial, first-half build of v1.1 was removed in the Dec 2026 revision: the shortened paper moves
methods detail to appendices, so the forward references no longer partition cleanly.)

`paper_anon.tex` sets `\ANONYMOUS` and `\input`s `paper.tex`, so the two builds
cannot drift apart. The anonymous build drops the author block and course
footnote, the acknowledgments, the tooling reference, and the archive/DOI
sentence, and replaces the availability text with a statement about the
anonymized supplementary archive.

Before submitting the anonymous build, check that no identifying text survived:

```sh
pdftotext paper_anon.pdf - | grep -iE "kenges|boston|EK.505|roberto|tron"
```

## Release packaging

```sh
tools/make_release.sh 1.0.0        # dist/autoinspect-1.0.0.zip, with paper.pdf
tools/make_code_release.sh 1.0.0   # dist/autoinspect-code-1.0.0.zip, code and records only
tools/make_arxiv_source.sh         # dist/arxiv-source.tar.gz, paper.tex + figs/
```

All three scripts build from `HEAD`, so commit first. `ZENODO.md` gives the
deposit order (reserve the DOI, insert it, rebuild, upload, publish) and
`arxiv_metadata.md` gives the arXiv fields and the clean-build check. The release
archive is MIT for code and CC BY 4.0 for records, figures and manuscript; see
`LICENSE` and `LICENSE-DATA.md`.
