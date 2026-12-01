# SSAC27 Full Paper Package

Blind-review manuscript for the **MIT Sloan Sports Analytics Conference 2027 (SSAC27) Research Paper Competition (Soccer track)**, built directly from the verified tables and figures in `results/` (branch `claude/intelligent-carson-f0stps`, commit `e105b8e`).

## Files in `paper/`

- `ssac27_paper.tex` — Self-contained `pdfLaTeX`-compatible manuscript styled for the SSAC template (`caladea` / Cambria metric-compatible font, 11 pt body, single spacing, 11 pt paragraph spacing, 1 in left/right, 1.1 in top, 1.2 in bottom margins; 18 pt bold title, 14 pt track, 16 pt bold sections, 12 pt bold subsections; numbered equations; `booktabs` tables; blind review with no author names).
- `references.bib` — BibTeX bibliography citing only works in `docs/xG_literature_review.md`, StatsBomb Open Data, and the model providers.
- `figures/` — Copies of the figures referenced via relative paths (`figure_paired.png`, `figure_error_gallery.png`, `figure_frontier.png`, `figure_forest.png`, plus `figure1.png` archived from the abstract), ready to upload to Overleaf as-is.
- `ssac27_paper.docx` — Word submission file converted from the same manuscript via `pandoc` (`--citeproc`, native Word OMML equations, embedded PNG figures, `booktabs`-styled tables) using a `python-docx` reference document styled to match the SSAC template (Cambria 11 pt Normal, single spacing, 11 pt after paragraphs, Cambria bold 18/16/12 pt headings, 1 in L/R and 1.1/1.2 in T/B margins).

## Page Count (`pdfLaTeX`)

Compiled cleanly with `pdflatex` + `bibtex` (zero errors, zero warnings, zero overfull hboxes):

- **Main text (Title, Abstract, Sections 1–5, Tables 1–2, Figures 1–2):** ~9.1 pages (Sections 1–4 end on page 9; the 7-line Conclusion starts page 10 before References).
- **References:** Pages 10–11 (~1.5 pages, 18 entries).
- **Appendix (A: Exact Prompts, B: Few-Shot Rules & Table 3, C: Supplemental Figures & Tables 4–8, D: API Cost & Token Table 9):** Pages 12–18 (7 pages).
- **Total:** 18 pages.

## How to Compile

### Overleaf (recommended for LaTeX editing)
1. Upload `paper/ssac27_paper.tex`, `paper/references.bib`, and the `paper/figures/` folder to a new Overleaf project.
2. Set compiler to **pdfLaTeX** (default).
3. Click **Recompile**.

### Local `pdfLaTeX`
```bash
cd paper
pdflatex ssac27_paper.tex
bibtex ssac27_paper
pdflatex ssac27_paper.tex
pdflatex ssac27_paper.tex
```

### Rebuilding `ssac27_paper.docx` after edits
`ssac27_paper.docx` was generated with Pandoc 3.2 + `python-docx` (using a `reference.docx` styled to SSAC's Cambria template, a Lua filter to place `--citeproc` references before Appendix A, and `python-docx` post-processing for booktabs borders, title styling, and equation/table/figure checks). If you edit `ssac27_paper.tex` substantially, either apply the same edits in Word directly or re-run `pandoc` with `--citeproc --bibliography=paper/references.bib --resource-path=paper` and verify:
- All 4 display equations render as native OMML equations (keep `\left[`/`\right]` rather than `\Bigl`/`\Bigr`).
- `\cmidrule` is stripped before feeding Pandoc so it does not leak into Table 5.
- References appear right after Section 5 Conclusion and before Appendix A.

## Pre-Submission Checklist

1. **Fill in Paper ID:** Replace `Paper ID: [TBD]` on page 1 (in both `.tex` and `.docx`) with your assigned SSAC27 Paper ID.
2. **Verify blind review:** Confirm no author names, affiliations, or identifying repository URLs were added back (currently zero hits across `.tex`, `.bib`, and `.docx`). Decide whether to keep `[Repository URL withheld for blind review; TBD]` until camera-ready.
3. **Open `paper/ssac27_paper.docx` in Microsoft Word:** Spot-check page breaks around Table 1, Figure 1, Figure 2, Table 2, and Equations (1)–(4); adjust any widow/orphan breaks or table column widths if Word wraps differently on your machine.
4. **Resolve and remove all `[CHECK]` tags** listed below before submitting the final file.
5. **StatsBomb Open Data attribution:** Confirm your final submission satisfies StatsBomb's open-data attribution rules (e.g., citing StatsBomb Open Data and adding their required attribution/logo if applicable for the camera-ready version).
6. **Check SSAC page guidance:** If you want the main text strictly under 8.0 pages in Word (before References), tightening ~1 page of prose or shrinking Figures 1–2 slightly in Word will pull Section 5 onto page 8.

## Complete List of `[TBD]` and `[CHECK]` Items

### In `paper/ssac27_paper.tex` (and mirrored in `paper/ssac27_paper.docx`)
1. **Title block (`ssac27_paper.tex`, line 51):** `Paper ID: [TBD]` — insert the assigned SSAC27 paper ID.
2. **Section 4, Limitation 4 (`ssac27_paper.tex`, line 232):** `[CHECK: verify official Gemini 4 and GPT-6.2 Astra API pricing]` — Anthropic rates were verified directly from `platform.claude.com` (Nov 27, 2026), whereas Gemini 4 and GPT-6.2 Astra token prices came from third-party pricing trackers because official provider pages were unreachable during runs.
3. **Section 5, Conclusion (`ssac27_paper.tex`, line 236):** `([Repository URL withheld for blind review; TBD])` — keep anonymized for blind review; restore the GitHub repository URL (`https://github.com/whotank/vlm-xg-benchmark`) for the camera-ready version.
4. **Appendix D (`ssac27_paper.tex`, line 532):** `[CHECK: verify official provider rates]` — same third-party pricing caveat for Gemini 4 and GPT-6.2 Astra rates in the cost summary.

### In `paper/references.bib` (17 entries with `[CHECK]`)
5. `ensum2005` — `[CHECK: verify exact publication year (2004/2005), full author names, editors, publisher, and page numbers]`
6. `lucey2014` — `[CHECK: verify full author names and exact conference pages/URL]`
7. `anzer2021` — `[CHECK: verify DOI]`
8. `robberechts2020` — `[CHECK: verify exact page numbers and DOI]`
9. `davis2024` — `[CHECK: verify whether a subsequent peer-reviewed venue should be cited]`
10. `brechot2020` — `[CHECK: verify exact page numbers and DOI]`
11. `mead2023` — `[CHECK: verify issue number and DOI]`
12. `franks2016` — `[CHECK: verify exact page numbers and DOI]`
13. `scholtes2024` — `[CHECK: verify DOI]`
14. `somers2024` — `[CHECK: fill full author list and page numbers]`
15. `giancola2025` — `[CHECK: fill full author list]`
16. `xghub2026` — `[CHECK: fill full author list, volume, pages, and DOI]` (also update `author = {{xGHub}}` once full author names are confirmed from ScienceDirect S1077314226000998)
17. `gemma2026` — `[CHECK: verify exact arXiv record and model card URL]`
18. `statsbomb2022` — `[CHECK: add official GitHub URL and StatsBomb attribution text]`
19. `anthropic2026` — `[CHECK: verify official model cards, release dates, and URL]`
20. `google2026` — `[CHECK: verify official model cards, release dates, and pricing URL]`
21. `openai2026` — `[CHECK: verify official model card, release date, and pricing URL]`

