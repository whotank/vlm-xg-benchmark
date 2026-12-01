"""Convert paper/ssac27_paper.tex to paper/ssac27_paper.docx in the SSAC template's style.

SSAC does not accept LaTeX, so the submission is a Word file. This script:
  1. makes a pandoc-friendly copy of the .tex (drops \\resizebox wrappers, turns the title block into plain
     paragraphs, writes equation numbers into the equations, since Word equations are not numbered by pandoc),
  2. runs pandoc with paper/reference.docx (Cambria 11 pt, single spacing, 11 pt after paragraphs, headings
     bold 18/16/12 pt, margins 1 in sides, 1.1 in top, 1.2 in bottom),
  3. tidies the result with python-docx (title block, table font sizes).

Usage (from the repository root):  python paper/make_docx.py
Needs pandoc >= 3 on the PATH and `pip install python-docx`.
"""
import os
import re
import subprocess
import tempfile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "ssac27_paper.tex")
REF = os.path.join(HERE, "reference.docx")
OUT = os.path.join(HERE, "ssac27_paper.docx")
TITLE = "Can Vision-Language Models Estimate Expected Goals? A Benchmark Against Statistical xG"


def pandoc_friendly(tex):
    # the \m macro (a minus sign) must become a real minus: pandoc drops it otherwise, flipping signs
    tex = re.sub(r"\\m(?=[\d\s.])", "\u2212", tex)
    # simple inline math (signed numbers, p = ..., \\Delta = ...) -> plain text, so Word shows it in the body font
    def plain(m):
        body = m.group(1)
        if not re.fullmatch(r"[\s\d.,+\-=<>()%pkNr$]*|.*\\(Delta|le|ge|pm|times|circ|approx).*", body) or "\\frac" in body:
            return m.group(0)
        if re.search(r"\\(?!Delta|le|ge|pm|times|circ|approx)[a-zA-Z]", body):
            return m.group(0)
        for a, b in (("\\Delta", "\u0394"), ("\\approx", "\u2248"), ("\\le", "\u2264"), ("\\ge", "\u2265"),
                     ("\\pm", "\u00b1"), ("\\times", "\u00d7"), ("^\\circ", "\u00b0"), ("-", "\u2212")):
            body = body.replace(a, b)
        return body.replace("{", "").replace("}", "").replace("\\,", " ").strip()
    tex = re.sub(r"(?<![\\$])\$([^$\n]+?)\$(?!\$)", plain, tex)
    # \resizebox{\linewidth}{!}{% ... \end{tabular}} -> plain tabular
    tex = tex.replace("\\resizebox{\\linewidth}{!}{%\n", "").replace("\\end{tabular}}", "\\end{tabular}")
    # title block -> \title + two plain paragraphs (styled after conversion)
    start = tex.index("\\begin{center}")
    end = tex.index("\\end{center}") + len("\\end{center}")
    tex = tex[:start] + "TRACKLINE Soccer\n\nIDLINE Paper ID: [TBD]\n" + tex[end:]
    tex = tex.replace("\\begin{document}", f"\\title{{{TITLE}}}\n\\date{{}}\n\\begin{{document}}\n\\maketitle", 1)
    # number the equations in the text of the equation itself
    n = [0]

    def number(m):
        n[0] += 1
        return f"\\begin{{equation*}}{m.group(1).rstrip()} \\qquad ({n[0]})\n\\end{{equation*}}"
    tex = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", number, tex, flags=re.S)
    return tex


def tidy(path):
    d = Document(path)
    for p in d.paragraphs:
        for tag, size in (("TRACKLINE ", 14), ("IDLINE ", 11)):
            if p.text.startswith(tag):
                for r in p.runs:
                    r.text = r.text.replace(tag, "")
                    r.font.size = Pt(size)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if p.style.name.lower() == "title":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for t in d.tables:
        ncols = len(t.columns)
        size = Pt(7.5) if ncols >= 6 else Pt(9)   # the wide results tables
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(0)
                    for r in p.runs:
                        r.font.size = size
    d.save(path)
    return len(d.tables), len(d.inline_shapes)


def main():
    with open(TEX) as f:
        tex = pandoc_friendly(f.read())
    with tempfile.NamedTemporaryFile("w", suffix=".tex", dir=HERE, delete=False) as f:
        f.write(tex)
        tmp = f.name
    try:
        subprocess.run(["pandoc", tmp, "-f", "latex", "-o", OUT, "--reference-doc", REF,
                        "--resource-path", HERE, "--number-sections"], check=True)
    finally:
        os.remove(tmp)
    tables, images = tidy(OUT)
    print(f"wrote {OUT}: {tables} tables, {images} images")


if __name__ == "__main__":
    main()
