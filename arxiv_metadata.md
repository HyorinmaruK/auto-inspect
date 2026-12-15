# arXiv submission metadata

Prepared for the named (non-anonymous) version of the paper. arXiv is not a
double-blind venue; submit `paper.tex`, not the anonymous build.

## Fields

- **Title:** AutoInspect: Clearance Policy versus Planner Structure in Simulated
  Drone Inspection of Confined Vessels
- **Authors:** Islam Kenges
- **Primary category:** `cs.RO` (Robotics)
- **Cross-list:** `eess.SY` (Systems and Control), optional and not required
- **Comments:** `17 pages, 6 figures, 8 tables. Code, data and analysis: https://doi.org/<ZENODO-DOI>`
- **Journal reference:** none
- **DOI:** none (the Zenodo DOI goes in the comments, not the arXiv DOI field)
- **Licence:** CC BY 4.0, matching the Zenodo record
- **ACM/MSC classes:** leave empty

## Abstract (plain text)

> Internal fixtures and manholes leave narrow passages for inspection drones inside
> tanks, boilers and ship ballast tanks. We study in simulation how much inspection
> coverage depends on the planner's clearance margin and how much on the structure of
> its search. A controlled ablation crosses three of our own planner structures (a
> global Dijkstra grid search, a receding-horizon RRT*-style tree and a hybrid) with
> two inflation policies (a fixed 0.25 m margin, and an adaptive margin that relaxes
> to 0.13 m only where passages are tight) on 36 generated tanks and boilers. In
> clean-air tanks the adaptive margin raises coverage after 600 s from 0.56–0.59 to
> 0.82–0.86, because the fixed margin leaves on average 38% of the cage-reachable
> space connected, at four to six contacts per mission; in boilers it adds 0.015. A
> port of the published next-best-view planner (NBVP) shows the same margin effect but
> covers 0.21–0.32 less than the grid search in tanks, so structure is second-order
> only among our variants. On three ballast-tank sections reconstructed from public
> flight data of a real robot, the adaptive margin adds 0.10–0.14 where the fixed
> margin leaves 7% of the section connected and at most 0.06 for our planners where it
> leaves 65–76%, and a one- or two-voxel change in reconstruction can close a section
> to the fixed margin. Localization drift of 2 cm per 100 m flown more than doubles
> the adaptive margin's contacts, whereas the fixed margin stays nearly contact-free
> up to 10 cm, and camera-grade scoring keeps about two thirds of the margin's
> coverage gain in tanks. Hardware and state estimation are not evaluated.

(1630 characters; arXiv allows 1,920.)

## Source package

```sh
tools/make_arxiv_source.sh
```

builds `dist/arxiv-source.tar.gz` containing `paper.tex`, `figs/*.pdf` and
`figs/table_*.tex`, with `paper.tex` at the archive root. arXiv flattens the archive
contents, so the `figs/` directory must be inside the tarball, which it is.

Build it once in a clean directory before uploading:

```sh
mkdir -p /tmp/arxiv-check && tar -xzf dist/arxiv-source.tar.gz -C /tmp/arxiv-check
cd /tmp/arxiv-check && tectonic paper.tex
```

Check:

- [ ] `paper.pdf` builds with no errors and no `??` references.
- [ ] Every `\includegraphics` file is in the tarball.
- [ ] No absolute paths, no `\write18`, no shell escape.
- [ ] The Data and Code Availability section has the published Zenodo DOI, not the
      placeholder.
- [ ] The author block and affiliation are the intended public ones.
- [ ] Figures embed TrueType fonts (`pdf.fonttype = 42` in `figs/figstyle.py`).

## Endorsement

A first submission to `cs.RO` may require an endorsement. Ask an arXiv author in
robotics — a former TA, a PhD student, a postdoc, or an author you cite. Do not pay
anyone for an endorsement. If the submission is rejected for endorsement, the paper
can still be posted to `eess.SY` if that category is open to you, and the Zenodo
record stands on its own.

## After acceptance

- Update arXiv with the accepted version, and add the venue and DOI in the journal
  reference field if the venue permits.
- Keep the title stable across arXiv, Zenodo and the proceedings; the title is the
  searchable identifier that accumulates citations.
