"""Convert docs/report.tex into the two-column (multicol) template the authors use.

Writes docs/report_mc/report.tex and docs/report_mc/references.bib; run from the
repo root after editing docs/report.tex:

  python3 scripts/report_to_multicol.py && (cd docs/report_mc && latexmk -pdf report.tex)
"""
import re
from pathlib import Path

src = Path("docs/report.tex").read_text()
body = src[src.index("\\begin{document}") + len("\\begin{document}"): src.index("\\end{document}")]

# ---- abstract (goes full width under the title) ----
abstract = body[body.index("\\begin{abstract}") + len("\\begin{abstract}"): body.index("\\end{abstract}")]
abstract = abstract.replace("\\noindent", "").strip()
body = body[body.index("\\end{abstract}") + len("\\end{abstract}"):]

# ---- split main text / bibliography / appendix ----
main = body[: body.index("\\begin{thebibliography}")]
appendix = body[body.index("\\appendix") + len("\\appendix"):]

# ---- section names for named references (starred sections have no numbers) ----
names = {}
for kind, title, label in re.findall(r"\\(section|subsection)\{([^}]*)\}\s*\\label\{([^}]*)\}", body):
    names[label] = title
# short names for in-text links (the full titles are long)
names.update({"sec:under": "Undertrained models", "sec:fit": "Well-fit models",
              "sec:fitkeep": "Keeping the fit", "sec:setup": "Tasks and metrics",
              "app:sketch": "Sketch proofs", "app:scale": "Model size"})


def sections(t, top, sub):
    t = re.sub(r"\\section\{([^}]*)\}(\s*)\\label\{([^}]*)\}",
               lambda m: f"\\{top}*{{{m.group(1)}}}\\phantomsection\\label{{{m.group(3)}}}", t)
    t = re.sub(r"\\subsection\{([^}]*)\}(\s*)\\label\{([^}]*)\}",
               lambda m: f"\\{sub}*{{{m.group(1)}}}\\phantomsection\\label{{{m.group(3)}}}", t)
    t = re.sub(r"\\section\{([^}]*)\}", lambda m: f"\\{top}*{{{m.group(1)}}}", t)
    t = re.sub(r"\\subsection\{([^}]*)\}", lambda m: f"\\{sub}*{{{m.group(1)}}}", t)
    return t


def refs(t):
    t = re.sub(r"Sec\.~\\ref\{([^}]*)\}", lambda m: f"\\hyperref[{m.group(1)}]{{\\emph{{{names[m.group(1)]}}}}}", t)
    t = re.sub(r"Appendix~\\ref\{([^}]*)\}",
               lambda m: f"Appendix \\hyperref[{m.group(1)}]{{\\emph{{{names[m.group(1)]}}}}}", t)
    t = re.sub(r"Tables~\\ref\{([^}]*)\} and~\\ref\{([^}]*)\}", r"\\cref{\1,\2}", t)
    # capitalised at the start of a sentence or paragraph, lower case inside one
    t = re.sub(r"(^|\n\n|\. |\.\n)(Table|Fig\.|Figure)~\\ref\{([^}]*)\}", r"\1\\Cref{\3}", t)
    t = re.sub(r"(\\paragraph\{[^}]*\} )(Table|Fig\.|Figure)~\\ref\{([^}]*)\}", r"\1\\Cref{\3}", t)
    t = re.sub(r"(Table|Fig\.|Figure)~\\ref\{([^}]*)\}", r"\\cref{\2}", t)
    t = t.replace("\\cite{tofu}", "\\cite{tofu2024}").replace("~\\cite{tofu}", "~\\cite{tofu2024}")
    t = t.replace("\\cite[Thm 10.6]{halko2011}", "\\citep[Thm~10.6]{halko2011}")
    return t


# ---- floats in the two-column body ----
WIDE = {"tab:fit", "tab:tofu", "fig:tofu", "tab:bio", "tab:para", "tab:map", "tab:cost"}
COLUMN = {"tab:tofudata"}


def float_block(t):
    out, i = [], 0
    pat = re.compile(r"\\begin\{(table|figure)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", re.S)
    for m in pat.finditer(t):
        out.append(t[i:m.start()])
        env, inner = m.group(1), m.group(3)
        label = re.search(r"\\label\{([^}]*)\}", inner).group(1)
        if label in WIDE:
            out.append("\\end{multicols}\n"
                       f"\\begin{{{env}}}[!htb]{inner}\\end{{{env}}}\n"
                       "\\begin{multicols}{2}\n")
        elif label in COLUMN:
            # fit the tabular to the column
            inner = re.sub(r"(\\begin\{tabular\}.*?\\end\{tabular\})",
                           lambda mm: "\\resizebox{\\columnwidth}{!}{%\n" + mm.group(1) + "}", inner, flags=re.S)
            out.append(f"\\begin{{{env}}}[H]{inner}\\end{{{env}}}")
        else:
            raise SystemExit(f"unplaced float {label}")
        i = m.end()
    out.append(t[i:])
    return "".join(out)


main = float_block(refs(sections(main, "subsection", "subsubsection")))
appendix = refs(sections(appendix, "subsection", "subsubsection"))
appendix = appendix.replace("\\begin{figure}[h]", "\\begin{figure}[H]").replace("\\begin{table}[h]", "\\begin{table}[H]")
main = main.replace("\\clearpage", "")
# shorter headers so the TOFU design table reads at column width
main = main.replace("authors & trained pairs & times each is seen ($f$) & held-out pairs \\\\",
                    "authors & trained pairs & times seen ($f$) & held-out pairs \\\\")
main = main.strip()
# empty multicols (a wide float directly after another) collapse cleanly
main = re.sub(r"\\begin\{multicols\}\{2\}\s*\\end\{multicols\}", "", main)

preamble = r"""\documentclass[10pt,a4paper]{article}

\usepackage[english]{babel}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[a4paper, margin=2cm]{geometry}
\usepackage{amsmath,amsfonts,amssymb,amsthm}
\usepackage[colorlinks]{hyperref}
\usepackage{multicol}
\usepackage{graphicx}
\usepackage{float}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{threeparttable}
\usepackage{makecell}
\usepackage{multirow}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,fit,backgrounds,calc,shapes.geometric}

% Wide tables inside a two-column body: `table*` does not work under multicol
% (it has no two-column float mechanism), and cuted's `strip` defers its
% content until there is text to flow around, so it silently drops out of a
% skeleton with empty sections. Closing and reopening multicols around the
% table is the approach that always emits it at full page width.

\usepackage[numbers]{natbib}
\bibliographystyle{abbrvnat}

\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhead[L]{Fully Correlated Posteriors in LLM's}
\fancyhead[R]{s214647, s214619 \& s214611}

% For including code
% From https://www.overleaf.com/learn/latex/Code_listing
\usepackage{listings}
\usepackage{tabularx}

\usepackage{cleveref}

\definecolor{codegreen}{rgb}{0,0.6,0}
\definecolor{codegray}{rgb}{0.5,0.5,0.5}
\definecolor{codepurple}{rgb}{0.58,0,0.82}
\definecolor{backcolour}{rgb}{0.95,0.95,0.92}

\lstdefinestyle{mystyle}{
    backgroundcolor=\color{backcolour},
    commentstyle=\color{codegreen},
    keywordstyle=\color{magenta},
    numberstyle=\tiny\color{codegray},
    stringstyle=\color{codepurple},
    basicstyle=\ttfamily\footnotesize,
    breakatwhitespace=false,
    breaklines=true,
    captionpos=b,
    keepspaces=true,
    numbers=left,
    numbersep=5pt,
    showspaces=false,
    showstringspaces=false,
    showtabs=false,
    tabsize=2,
    upquote=true
}
\lstset{language=Python, style=mystyle}

% Two-column body: a little more room between columns, and a rule.
\setlength{\columnsep}{7mm}
\setlength{\columnseprule}{0pt}

% From the report: bold best value, ragged tabularx column, propositions
\newcommand{\best}[1]{\textbf{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newtheorem{prop}{Proposition}
\graphicspath{{../}}   % figures live in docs/

\begin{document}

%%% Main text part %%%
\section*{Fully Correlated Posteriors in LLM's}
by  Andreas (s214647), Anton (s214611) \& Lauritz (s214619)

\begin{center}
\begin{minipage}{0.9\textwidth}
\small\textbf{Abstract.} """ + abstract + r"""
\end{minipage}
\end{center}

\begin{multicols}{2}

"""

tail = r"""

\bibliography{references}

\end{multicols}

\clearpage
\appendix
\section*{Appendix}
""" + appendix.strip() + "\n\n\\end{document}\n"

out = Path("docs/report_mc")
out.mkdir(exist_ok=True)
(out / "report.tex").write_text(preamble + main + tail)

bib = r"""@inproceedings{miani2025,
  author    = {Miani, Marco and Roy, Hrittik and Hauberg, S{\o}ren},
  title     = {Bayes without Underfitting: Fully Correlated Deep Learning Posteriors via Alternating Projections},
  booktitle = {Proceedings of the 28th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  year      = {2025},
  note      = {arXiv:2410.16901}
}

@article{halko2011,
  author  = {Halko, Nathan and Martinsson, Per-Gunnar and Tropp, Joel A.},
  title   = {Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions},
  journal = {SIAM Review},
  volume  = {53},
  number  = {2},
  year    = {2011}
}

@misc{tofu2024,
  author = {Maini, Pratyush and Feng, Zhili and Schwarzschild, Avi and Lipton, Zachary C. and Kolter, J. Zico},
  title  = {{TOFU}: A Task of Fictitious Unlearning for {LLMs}},
  year   = {2024},
  note   = {Dataset: \url{https://huggingface.co/datasets/locuslab/TOFU}}
}

@inproceedings{yang2024,
  author    = {Yang, Adam X. and Robeyns, Maxime and Wang, Xi and Aitchison, Laurence},
  title     = {Bayesian Low-rank Adaptation for Large Language Models},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}

@inproceedings{mink,
  author    = {Shi, Weijia and others},
  title     = {Detecting Pretraining Data from Large Language Models},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}

@article{se,
  author  = {Farquhar, Sebastian and Kossen, Jannik and Kuhn, Lorenz and Gal, Yarin},
  title   = {Detecting Hallucinations in Large Language Models Using Semantic Entropy},
  journal = {Nature},
  volume  = {630},
  year    = {2024}
}
"""
(out / "references.bib").write_text(bib)
print("labels with names:", names)
