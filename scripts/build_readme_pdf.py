"""Render README.md to docs/README_Token_Prepending.pdf with NotoSans fonts and clickable links."""

import argparse
import html as htmllib
import os
import re

import pymupdf


GITHUB_REPO = "https://github.com/lmhoang06/token_prepending"

CSS = """
@font-face { font-family: "NotoSans"; src: url("noto/NotoSans-Regular.ttf"); font-weight: normal; font-style: normal; }
@font-face { font-family: "NotoSans"; src: url("noto/NotoSans-Bold.ttf"); font-weight: bold; font-style: normal; }
@font-face { font-family: "NotoSans"; src: url("noto/NotoSans-Italic.ttf"); font-weight: normal; font-style: italic; }
@font-face { font-family: "DejaVuMono"; src: url("dejavu/DejaVuSansMono.ttf"); font-weight: normal; font-style: normal; }
@page { size: a4; margin: 0; }
body { font-family: "NotoSans", sans-serif; font-size: 9pt; line-height: 1.45; color: #1e293b; }
.title-box { border-bottom: 1.5px solid #1d4ed8; padding-bottom: 6px; margin-bottom: 10px; }
h1 { font-size: 15.5pt; color: #0f172a; margin: 0 0 3px 0; }
.repo-line { font-size: 8.6pt; color: #334155; }
h2 { font-size: 11pt; color: #1d4ed8; margin: 11px 0 4px 0; border-bottom: 0.75px solid #cbd5e1; padding-bottom: 2px; break-after: avoid; }
h3 { font-size: 9.6pt; color: #0f172a; margin: 7px 0 3px 0; break-after: avoid; }
p, li { margin: 2.5px 0; }
ul, ol { margin: 3px 0 6px 16px; padding: 0; }
a { color: #1d4ed8; text-decoration: underline; }
table { width: 100%; border-collapse: collapse; margin: 4px 0 8px 0; font-size: 8.1pt; break-inside: avoid; }
th { background: #f1f5f9; color: #0f172a; font-weight: bold; text-align: left; padding: 4.5px 6px; border-top: 1.2px solid #334155; border-bottom: 1px solid #64748b; }
td { padding: 4px 6px; border-bottom: 0.5px solid #cbd5e1; vertical-align: top; }
.num { text-align: right; }
code { font-family: "DejaVuMono", monospace; font-size: 7.7pt; background: #f1f5f9; padding: 0.5px 3px; border-radius: 2px; }
pre { font-family: "DejaVuMono", monospace; font-size: 7.5pt; background: #f8fafc; border: 0.7px solid #cbd5e1; border-radius: 3px; padding: 6px 8px; margin: 4px 0 7px 0; white-space: pre-wrap; break-inside: avoid; }
.note { background: #fefce8; border-left: 3px solid #eab308; padding: 5px 8px; font-size: 8.4pt; margin: 4px 0 6px 0; break-inside: avoid; }
"""


def normalize_url(url):
    if url.startswith(("http://", "https://")):
        return url
    kind = "tree/main" if url.endswith("/") else "blob/main"
    return f"{GITHUB_REPO}/{kind}/{url.lstrip('./')}"


def inline_fmt(text):
    tokens = []

    def stash(val):
        idx = len(tokens)
        tokens.append(val)
        return f"@@TOK{idx}@@"

    def repl_link(m):
        label, url = m.group(1), m.group(2)
        full_url = normalize_url(url)
        clean_label = label.strip("`")
        if url.startswith(("http://", "https://")) and clean_label != url:
            if "huggingface.co" in url or "github.com" in url:
                return stash(f'<code>{htmllib.escape(clean_label)}</code> (<a href="{full_url}">{htmllib.escape(full_url)}</a>)')
            return stash(f'<a href="{full_url}">{htmllib.escape(clean_label)}</a>')
        if url.startswith(("http://", "https://")):
            return stash(f'<a href="{full_url}">{htmllib.escape(full_url)}</a>')
        return stash(f'<a href="{full_url}"><code>{htmllib.escape(clean_label)}</code></a>')

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)
    text = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{htmllib.escape(m.group(1))}</code>"), text)
    text = re.sub(r"\*\*([^*]+)\*\*", lambda m: stash(f"<b>{htmllib.escape(m.group(1))}</b>"), text)
    text = re.sub(r"\*([^*]+)\*", lambda m: stash(f"<i>{htmllib.escape(m.group(1))}</i>"), text)
    text = re.sub(r"(https?://[^\s)]+)", lambda m: stash(f'<a href="{m.group(1)}">{htmllib.escape(m.group(1))}</a>'), text)

    out = htmllib.escape(text)
    for idx in range(len(tokens) - 1, -1, -1):
        out = out.replace(f"@@TOK{idx}@@", tokens[idx])
    return out


def md_to_html(md_text):
    lines = md_text.splitlines()
    body = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(htmllib.escape(lines[i]))
                i += 1
            body.append("<pre>" + "\n".join(code_lines) + "</pre>")
            i += 1
            continue

        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:-]+\|", lines[i + 1].strip()):
            hdr = [c.strip() for c in line.strip().strip("|").split("|")]
            aligns = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            num_cols = {idx for idx, a in enumerate(aligns) if a.endswith(":")}
            w0 = ' style="width:27%"' if len(hdr) == 2 else ""
            tbl = [f'<table><tr><th{w0}>' + inline_fmt(hdr[0]) + "</th>" + "".join(
                f'<th class="{"num" if j in num_cols else ""}">{inline_fmt(h)}</th>' for j, h in enumerate(hdr[1:], 1)
            ) + "</tr>"]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cols = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tbl.append("<tr>" + "".join(
                    f'<td class="{"num" if j in num_cols else ""}">{inline_fmt(c)}</td>' for j, c in enumerate(cols)
                ) + "</tr>")
                i += 1
            tbl.append("</table>")
            body.append("".join(tbl))
            continue

        if line.startswith("# "):
            body.append(
                f'<div class="title-box"><h1>{inline_fmt(line[2:])}</h1>'
                f'<div class="repo-line">GitHub nhóm: <a href="{GITHUB_REPO}">{GITHUB_REPO}</a></div></div>'
            )
        elif line.startswith("## "):
            body.append(f"<h2>{inline_fmt(line[3:])}</h2>")
        elif line.startswith("### "):
            body.append(f"<h3>{inline_fmt(line[4:])}</h3>")
        elif line.startswith("> "):
            q = [inline_fmt(line[2:])]
            while i + 1 < len(lines) and lines[i + 1].startswith("> "):
                i += 1
                q.append(inline_fmt(lines[i][2:]))
            body.append('<div class="note">' + "<br>".join(q) + "</div>")
        elif re.match(r"^\d+\.\s+", line):
            items = []
            while i < len(lines) and (re.match(r"^\d+\.\s+", lines[i]) or lines[i].startswith("   ")):
                if re.match(r"^\d+\.\s+", lines[i]):
                    items.append(inline_fmt(re.sub(r"^\d+\.\s+", "", lines[i])))
                else:
                    items[-1] += "<br>" + inline_fmt(lines[i].strip())
                i += 1
            body.append("<ol>" + "".join(f"<li>{it}</li>" for it in items) + "</ol>")
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(inline_fmt(lines[i][2:]))
                i += 1
            body.append("<ul>" + "".join(f"<li>{it}</li>" for it in items) + "</ul>")
            continue
        elif line.strip() != "---" and line.strip():
            body.append(f"<p>{inline_fmt(line)}</p>")
        i += 1
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>" + "\n".join(body) + "</body></html>"


def build_pdf(readme_path, out_pdf, font_dir="/usr/share/fonts/truetype"):
    md_text = open(readme_path, encoding="utf-8").read()
    html_doc = md_to_html(md_text)
    os.makedirs(os.path.dirname(out_pdf) or ".", exist_ok=True)

    link_annots = []
    cur_page = [0]

    def on_pos(pos):
        if pos.href:
            link_annots.append((cur_page[0], pymupdf.Rect(pos.rect), pos.href))

    story = pymupdf.Story(html=html_doc, archive=pymupdf.Archive(font_dir))
    writer = pymupdf.DocumentWriter(out_pdf)
    mediabox = pymupdf.paper_rect("a4")
    where = pymupdf.Rect(38, 36, mediabox.width - 38, mediabox.height - 44)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.element_positions(on_pos)
        story.draw(dev, None)
        writer.end_page()
        cur_page[0] += 1
    writer.close()

    # Add real clickable PDF URI annotations (DocumentWriter does not emit them automatically)
    doc = pymupdf.open(out_pdf)
    total = len(doc)
    for page_num, rect, href in link_annots:
        if 0 <= page_num < total and not rect.is_empty:
            doc[page_num].insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": href})
    for idx, page in enumerate(doc):
        page.insert_text(
            pymupdf.Point(mediabox.width / 2 - 20, mediabox.height - 20),
            f"Trang {idx + 1} / {total}",
            fontsize=8,
            color=(0.45, 0.5, 0.55),
        )
    doc.save(out_pdf + ".tmp", deflate=True, garbage=3)
    doc.close()
    os.replace(out_pdf + ".tmp", out_pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--output", default="docs/README_Token_Prepending.pdf")
    parser.add_argument("--font_dir", default="/usr/share/fonts/truetype")
    args = parser.parse_args()
    build_pdf(args.readme, args.output, args.font_dir)


if __name__ == "__main__":
    main()
