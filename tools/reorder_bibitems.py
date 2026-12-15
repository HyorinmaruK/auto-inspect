"""Reorder the \\bibitem entries of paper.tex into order of first citation.

    python tools/reorder_bibitems.py paper.tex

IEEEtran numbers references by their position in thebibliography, so a list kept in
alphabetical order gives a text whose first citation is, say, [25].  This rewrites the
file in place with the entries in the order the keys first appear in \\cite{...}
commands; entries that are never cited are kept at the end and reported.
"""
import re
import sys


def main(path):
    src = open(path).read()
    head, rest = src.split("\\begin{thebibliography}{99}\n", 1)
    block, tail = rest.split("\\end{thebibliography}", 1)
    items = [i for i in re.split(r"(?m)^(?=\\bibitem\{)", block) if i.strip()]
    by_key = {re.match(r"\\bibitem\{([^}]+)\}", i).group(1): i.rstrip("\n") + "\n" for i in items}

    text = "\n".join(line for line in head.splitlines() if not line.lstrip().startswith("%"))
    text += "\n" + "\n".join(line for line in tail.splitlines() if not line.lstrip().startswith("%"))
    order = []
    for m in re.finditer(r"\\cite\{([^}]+)\}", text):
        for key in (k.strip() for k in m.group(1).split(",")):
            if key not in order:
                order.append(key)
    missing = [k for k in order if k not in by_key]
    unused = [k for k in by_key if k not in order]
    if missing:
        sys.exit(f"cited but not in the bibliography: {missing}")
    new_block = "".join(by_key[k] for k in order + unused)
    open(path, "w").write(head + "\\begin{thebibliography}{99}\n" + new_block + "\\end{thebibliography}" + tail)
    print(f"{len(order)} entries in citation order; uncited kept at the end: {unused}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper.tex")
