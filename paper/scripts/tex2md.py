"""Render paper/main.tex as paper/PAPER.md (faithful text, tables as markdown, numeric citations).

  python paper/scripts/tex2md.py

Handles only the constructs used in main.tex (sections, paragraphs, enumerate, tabular, figures,
align, citations, refs). Math stays in $...$ form.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
tex = (ROOT / "main.tex").read_text(encoding="utf-8")
bib = (ROOT / "refs.bib").read_text(encoding="utf-8")


def parse_bib(b):
    ents = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", b, re.S):
        typ, key, body = m.group(1), m.group(2).strip(), m.group(3)
        f = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body):
            f[fm.group(1).lower()] = fm.group(2)
        ents[key] = (typ, f)
    return ents


BIB = parse_bib(bib)
order = []


def cite_num(keys):
    out = []
    for k in keys:
        if k not in order:
            order.append(k)
        out.append(str(order.index(k) + 1))
    return out


def detex(s):
    s = s.replace("{\\\"e}", "e").replace("{\\\"u}", "u").replace("\\&", "&")
    s = re.sub(r"\{\\\"(\w)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return s


def first_author(k):
    a = BIB[k][1].get("author", "")
    last = detex(a.split(" and ")[0].split(",")[0])
    return last + (" et al." if " and " in a and len(a.split(" and ")) > 2 else
                   (" and " + detex(a.split(" and ")[1].split(",")[0]) if " and " in a else ""))


labels = {}
sec = [0]
fig = [0]
tab = [0]
app = [False]
appn = [0]
# number sections, tables, figures in order for \ref
for m in re.finditer(r"\\(section|appendix|label|begin)\{?([^}\s]*)\}?", tex):
    kind, arg = m.group(1), m.group(2)
    if kind == "appendix":
        app[0] = True
    elif kind == "section":
        pass
for m in re.finditer(r"\\section\*?\{[^}]*\}|\\appendix|\\begin\{(table|figure)\}|\\begin\{minipage\}|\\caption|\\label\{([^}]+)\}", tex):
    t = m.group(0)
    if t.startswith("\\section*"):
        continue
    if t.startswith("\\section"):
        if app[0] is True and appn[0] >= 0 and "APPX" in labels.get("__mode", ""):
            pass
        if labels.get("__mode") == "APPX":
            appn[0] += 1
            cur = chr(ord("A") + appn[0] - 1)
        else:
            sec[0] += 1
            cur = str(sec[0])
        labels["__cur"] = cur
    elif t == "\\appendix":
        labels["__mode"] = "APPX"
    elif t.startswith("\\begin{table"):
        tab[0] += 1
        labels["__float"] = ("Table", tab[0])
    elif t.startswith("\\begin{figure"):
        labels["__float"] = ("Figure", None)
    elif t == "\\caption":
        if labels.get("__float", ("",))[0] == "Figure":
            fig[0] += 1
            labels["__capnum"] = fig[0]
    elif t.startswith("\\label"):
        name = m.group(2)
        if name.startswith("tab:"):
            labels[name] = str(tab[0])
        elif name.startswith("fig:"):
            labels[name] = str(fig[0])
        else:
            labels[name] = labels["__cur"]


def inline(s):
    s = s.replace("\\ours{}", "dSB-32k+T").replace("\\ours", "dSB-32k+T")
    def _cite(m):
        keys = [k.strip() for k in m.group(2).split(",")]
        nums = cite_num(keys)
        if m.group(1) == "t":
            return "; ".join(f"{first_author(k)} [{n}]" for k, n in zip(keys, nums))
        return "[" + ", ".join(nums) + "]"

    s = re.sub(r"\\cite([tp])\{([^}]*)\}", _cite, s)
    s = re.sub(r"(Section|Table|Figure|Appendix)~\\ref\{([^}]+)\}", lambda m: f"{m.group(1)} {labels.get(m.group(2), '?')}", s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"*\1*", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"`\1`", s)
    s = re.sub(r"\\nolinkurl\{([^}]*)\}", lambda m: "`" + m.group(1).replace("_", "\\_") + "`", s)
    s = re.sub(r"\\url\{([^}]*)\}", lambda m: "<" + m.group(1).replace("~", "@@TILDE@@") + ">", s)
    s = s.replace("\\_", "_").replace("\\%", "%").replace("\\,", " ").replace("~", " ").replace("--", "-")
    s = s.replace("{,}", ",").replace("\\&", "&").replace("``", '"').replace("''", '"')
    s = s.replace("$\\pm$", "+/-").replace("\\hfill", "").replace("@@TILDE@@", "~")
    return s


def table_md(body):
    body = re.sub(r"\\(toprule|midrule|bottomrule)", "", body)
    rows = [r.strip() for r in body.split("\\\\") if r.strip()]
    out = []
    for i, r in enumerate(rows):
        cells = [inline(c.strip()) for c in r.split("&")]
        out.append("| " + " | ".join(cells) + " |")
        if i == 0:
            out.append("|" + "@@SEP@@|" * len(cells))
    return "\n".join(out)


body = tex.split("\\begin{document}", 1)[1].split("\\end{document}", 1)[0]
for _m in re.finditer(r"\\cite[tp]\{([^}]*)\}", body):  # number citations in document order
    cite_num([k.strip() for k in _m.group(1).split(",")])
title = re.search(r"\\title\{(.*?)\}\n", tex, re.S).group(1).replace("\\\\", "")
md = [f"# {inline(title)}", "", "Yagnesh Kumar Koduru, Independent Researcher (yagneshkumarkoduru@gmail.com)", "",
      "December 21, 2026", "",
      "*Markdown rendering of `paper/main.tex`, generated by `paper/scripts/tex2md.py`. Labels: all of our numbers are MEASURED; BLS and MOH values are PUBLISHED.*", ""]
body = body.replace("\\maketitle", "")
body = re.sub(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", lambda m: "\n## Abstract\n\n" + m.group(1).strip() + "\n", body, flags=re.S)
cur = [0, 0, False]


def sec_repl(m):
    star, name = m.group(1), m.group(2)
    if star:
        return f"\n## {name}\n"
    if cur[2]:
        cur[1] += 1
        return f"\n## Appendix {chr(ord('A') + cur[1] - 1)}. {name}\n"
    cur[0] += 1
    return f"\n## {cur[0]}. {name}\n"


def appx(m):
    cur[2] = True
    return ""


parts = re.split(r"(\\appendix)", body)
body = re.sub(r"\\section(\*?)\{([^}]*)\}", sec_repl, parts[0]) + re.sub(
    r"\\section(\*?)\{([^}]*)\}", lambda m: (cur.__setitem__(2, True) or sec_repl(m)), "".join(parts[2:]) if len(parts) > 2 else "")
body = re.sub(r"\\label\{[^}]*\}", "", body)


def table_repl(m):
    t = m.group(0)
    cap = re.search(r"\\caption\{(.*?)\}\n", t, re.S)
    tb = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", t, re.S)
    n = table_repl.n = getattr(table_repl, "n", 0) + 1
    return f"\n**Table {n}.** {cap.group(1) if cap else ''}\n\n{table_md(tb.group(1))}\n"


body = re.sub(r"\\begin\{table\}.*?\\end\{table\}", table_repl, body, flags=re.S)


def fig_repl(m):
    t = m.group(0)
    out = []
    for g, c in zip(re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]*)\}", t), re.findall(r"\\caption\{(.*?)\}\n", t, re.S)):
        n = fig_repl.n = getattr(fig_repl, "n", 0) + 1
        png = g.replace(".pdf", ".png")
        out.append(f"\n![Figure {n}]({png})\n\n**Figure {n}.** {c}\n")
    return "\n".join(out)


body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", fig_repl, body, flags=re.S)
body = re.sub(r"\\begin\{align\}(.*?)\\end\{align\}",
              lambda m: "\n$$\n" + m.group(1).replace("&", "").replace("\\\\", "\\\\\n").strip() + "\n$$\n", body, flags=re.S)
body = re.sub(r"\\begin\{enumerate\}(.*?)\\end\{enumerate\}",
              lambda m: "\n" + "\n".join(f"{i + 1}. {it.strip()}" for i, it in enumerate(m.group(1).split("\\item")[1:])) + "\n",
              body, flags=re.S)
body = re.sub(r"\\paragraph\{([^}]*)\}", r"**\1**", body)
body = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", "@@REFS@@", body)
body = re.sub(r"\\(centering|scriptsize|small)\b", "", body)
body = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", body)
body = inline(body).replace("@@SEP@@", "---").replace("\\ ", " ")
body = re.sub(r"\n{3,}", "\n\n", body)


def ref_entry(k):
    typ, f = BIB[k]
    auth = detex(f.get("author", ""))
    auth = ", ".join(a.split(",")[1].strip() + " " + a.split(",")[0].strip() if "," in a else a for a in auth.split(" and "))
    venue = detex(re.sub(r"\\url\{([^}]*)\}", r"\1", f.get("journal", f.get("booktitle", f.get("howpublished", "")))))
    extra = []
    if f.get("volume"):
        extra.append(f["volume"] + (f"({f['number'].replace('--', '-')})" if f.get("number") else ""))
    if f.get("pages"):
        extra.append(f["pages"].replace("--", "-"))
    link = f"https://doi.org/{f['doi']}" if f.get("doi") else f.get("url", "")
    if f.get("eprint"):
        venue = f"arXiv:{f['eprint']}"
    s = f"{auth}. {detex(f.get('title', ''))}. {venue}"
    if extra:
        s += ", " + ":".join(extra)
    if f.get("year"):
        s += f", {f['year']}"
    s += "."
    if link:
        s += f" {link}"
    if f.get("note"):
        s += f" ({detex(f['note'])})"
    return s


refs = "\n## References\n\n" + "\n".join(f"[{i + 1}] {ref_entry(k)}" for i, k in enumerate(order)) + "\n"
body = body.replace("@@REFS@@", refs)
md.append(body.strip())
(ROOT / "PAPER.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("wrote", ROOT / "PAPER.md", "refs", len(order))
