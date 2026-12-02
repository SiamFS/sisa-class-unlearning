"""Plain-text abstract for the EDAS 'short abstract' field: paper/sections/abstract.tex with the number macros of
paper/generated/macros.tex expanded and the LaTeX markup removed, written to paper/abstract_plain.txt.
Rerun after make_tables if any number changes. Usage: .venv/bin/python -m src.abstract_text
"""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent / "paper"


def main():
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (PAPER / "generated/macros.tex").read_text()))
    tex = (PAPER / "sections/abstract.tex").read_text()
    tex = re.sub(r"\\(begin|end)\{abstract\}", "", tex)
    tex = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: macros.get(m.group(1), m.group(0)), tex)
    for a, b in [("$\\times$", "x"), ("\\%", "%"), ("vs.\\ ", "vs. "), ("---", "-"), ("--", "-")]:
        tex = tex.replace(a, b)
    text = " ".join(tex.split())
    left = re.findall(r"\\\w+|[${}]", text)
    if left:
        sys.exit(f"unexpanded LaTeX left in the abstract: {sorted(set(left))}")
    (PAPER / "abstract_plain.txt").write_text(text + "\n")
    print(f"{len(text.split())} words, {len(text)} characters -> paper/abstract_plain.txt")


if __name__ == "__main__":
    main()
