# Zenodo deposit

The record is prepared but not uploaded. Nothing here creates an account, reserves a
DOI or publishes anything.

## What gets deposited

`tools/make_release.sh 1.0.0` builds `dist/autoinspect-1.0.0.zip` from the tracked
files at `HEAD`, adds the built `paper.pdf`, and prints its SHA-256. The archive
contains the simulator, both record sets, the analysis and figure scripts, the
generated tables and figures, the manuscript source and PDF, the licences and the
README.

## Metadata

`.zenodo.json` holds the record metadata: title, description, creator, keywords,
version and licence. Zenodo only reads this file automatically through the GitHub
integration. For a manual upload, copy the fields from it into the form; the
description is HTML and can be pasted as-is.

- **Upload type:** Software
- **Title:** as in `.zenodo.json`
- **Creator:** Kenges, Islam — Boston University
- **Version:** 1.0.0
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
  The code is MIT; the record-level licence covers the data, figures and manuscript,
  and the description states the split.

## Order of operations (reserve the DOI first)

1. Build the release and check it:
   ```sh
   tools/make_release.sh 1.0.0
   unzip -l dist/autoinspect-1.0.0.zip | head -40
   ```
2. In Zenodo, **New upload**, set the metadata, and press **Reserve DOI**. Do not
   publish yet. Note the reserved DOI (`10.5281/zenodo.NNNNNNN`).
3. Insert that DOI in two places and commit:
   - `paper.tex`, the Data and Code Availability section: replace
     `\textbf{[DOI to be added at deposit]}`;
   - `README.md`, the Citation section.
4. Rebuild `paper.pdf`, re-run `tools/make_release.sh 1.0.0`, and upload the new zip to
   the same draft. The deposited manuscript then cites its own DOI.
5. Publish. Zenodo mints the version DOI and the concept DOI. Use the **concept DOI**
   when you mean "all versions of this release"; use the version DOI in the paper.
6. Add the DOI to the arXiv comments field and to ORCID.

## After publication

- The paper's availability section and the README must both show the published DOI,
  not the reserved one, if they differ.
- A later version (new records, new figures) is a **new version of the same record**,
  not a new record; the concept DOI stays stable.
- Do not delete the record to fix a typo. Publish a new version.

## Checks before pressing publish

- [ ] `git status` is clean and the commit in the archive is the one you mean.
- [ ] `paper.pdf` in the archive is the current build, not a stale file.
- [ ] Both JSONL files are present and their fingerprints match `README.md`.
- [ ] The licence fields in the form match `.zenodo.json`.
- [ ] The description does not claim hardware, a state estimator or an external
      planner baseline; the study is a controlled ablation in simulation.
