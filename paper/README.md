# SSAC27 paper

Full paper for the MIT Sloan Sports Analytics Conference 2027, Soccer track: "Can Vision-Language Models Estimate
Expected Goals? A Benchmark Against Statistical xG". Due Tue Dec 1, 2026, 11:59 pm EST.

Every number comes from `results/*.md` on this branch, which in turn are produced by the scripts listed in
`CLAUDE.md`.

## Files

| File | What it is |
|---|---|
| `ssac27_paper.tex` | The paper, one self-contained LaTeX file (pdfLaTeX) |
| `figures/` | The four figures the paper uses (copies from `results/`) |
| `ssac27_paper.docx` | The same paper as a Word file in the SSAC template's style, for the submission |
| `make_docx.py` | Rebuilds the Word file from the `.tex` |
| `reference.docx` | The Word styles `make_docx.py` uses: Cambria 11 pt, single spacing, 11 pt after paragraphs, headings bold 18/16/12 pt, margins 1 in sides, 1.1 in top, 1.2 in bottom |

## Overleaf

Upload `ssac27_paper.tex` and the `figures/` folder (keep the folder name), and compile with pdfLaTeX. The body
font is Caladea, which is metric-compatible with Cambria, the template's font; Overleaf has it. The draft compiles
without errors or overfull lines (checked with TeX Live and a fallback font; about 16 pages including the
appendix, main text through the conclusion about 10).

## Word (the submission)

SSAC says it does not support LaTeX and asks for its Word template, so submit the Word file. After editing the
`.tex`, rebuild it from the repository root:

```bash
python paper/make_docx.py
```

It needs `pandoc` (3.x) and `pip install python-docx`. The script turns the LaTeX minus-sign macro into real minus
signs and checks nothing else, so after a rebuild look at the tables once.

Final pass in Word, before submitting:

- Paste the text into the official SSAC template if they require the file itself, not just its look. The styles
  already match it, so pasting with "Keep source formatting" should be enough.
- Equation numbers are typed into each equation, e.g. "(1)". The template puts each equation in a table with a field
  number; do that if the organisers ask for it.
- Check the wide tables (Tables 2 and 4) fit the page, and that figures sit next to their text.

## Before submitting: open items

- `Paper ID: [TBD]` under the title.
- The template has no author lines, so the paper is anonymous. Confirm that SSAC review is blind, and add authors if
  it is not.
- References marked `[CHECK]`: page numbers for Ensum et al. (2005) and Baron et al. (2024); authors and volume of the
  xGHub paper; StatsBomb's required attribution wording and year for the open data; mplsoccer citation; the Gemma 4
  technical report; one model-card citation per provider (Anthropic, Google, OpenAI).
- Appendix E: the repository link, or "available on request" if the review is blind.
- Read the paper once for anything that should not be public before the conference (e.g. model names under
  embargo).

## What the paper says (one line per section)

1. Eight VLMs, one zero-shot prompt, a half-pitch drawing of each freeze frame, 298 World Cup shots.
2. The best tier (Gemini 4 Carbon, GPT-6.2 Astra, Gemini 4 Neon) is not significantly worse than StatsBomb, and ties
   or beats a logistic model that sees the same geometry.
3. The close-range error is a header error: the drawing does not show the body part.
4. The models read the drawing almost exactly (sub-pixel, confirmed by a rescaled-image check); measuring first does
   not improve their xG; the gap is missing information and judgment, not perception.
5. With every pre-shot attribute as text they reach StatsBomb's level but not beyond a logistic model with the same
   inputs. Few-shot examples do not help; recalibration helps only Gemma.
6. Told the match, minute and shooter, the models know every outcome; from the drawings they mostly cannot identify
   the shot.
