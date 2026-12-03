"""Render README.md to docs/README_Token_Prepending.pdf with Vietnamese NotoSans fonts."""

import argparse
import html as htmllib
import os
import re

import pymupdf


CSS = """
@font-face { font-family: "NotoSans"; src: url("noto/NotoSans-Regular.ttf"); font-weight: normal; font-style: normal; }
@font-face { font-family: "NotoSans"; src: url("noto/NotoSans-Bold.ttf"); font-weight: bold; font-style: normal; }
@font-face { font-family: "NotoSans"; src: url("noto/NotoSans-Italic.ttf"); font-weight: normal; font-style: italic; }
@font-face { font-family: "DejaVuMono"; src: url("dejavu/DejaVuSansMono.ttf"); font-weight: normal; font-style: normal; }
@page { size: a4; margin: 15mm 14mm 15mm 14mm; }
body { font-family: "NotoSans", sans-serif; font-size: 9.2pt; line-height: 1.45; color: #1e293b; }
h1 { font-size: 15.5pt; color: #0f172a; margin: 0 0 6px 0; border-bottom: 2px solid #2563eb; padding-bottom: 5px; }
h2 { font-size: 11.5pt; color: #1d4ed8; margin: 12px 0 5px 0; border-left: 3.5px solid #2563eb; padding-left: 7px; }
h3 { font-size: 10pt; color: #0f172a; margin: 8px 0 3px 0; }
p, li { margin: 3px 0; }
ul, ol { margin: 3px 0 6px 18px; padding: 0; }
a { color: #1d4ed8; text-decoration: none; }
table { width: 100%; border-collapse: collapse; margin: 5px 0 8px 0; font-size: 8.4pt; }
th { background: #eff6ff; color: #1e3a8a; text-align: left; padding: 4.5px 6px; border: 1px solid #cbd5e1; }
td { padding: 4px 6px; border: 1px solid #cbd5e1; vertical-align: top; }
.num { text-align: right; }
code { font-family: "DejaVuMono", monospace; font-size: 7.9pt; background: #f1f5f9; padding: 1px 3px; border-radius: 3px; }
pre { font-family: "DejaVuMono", monospace; font-size: 7.8pt; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 4px; padding: 6px 8px; margin: 4px 0 8px 0; white-space: pre-wrap; }
.note { background: #fefce8; border-left: 3px solid #eab308; padding: 5px 8px; font-size: 8.6pt; margin: 5px 0; }
"""


def inline_fmt(text):
    text = htmllib.escape(text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', text)
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*([^*]+)\*', r'<i>\1</i>', text)
    return text


def md_to_html(md_text):
    lines = md_text.splitlines()
    body = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith('```'):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(htmllib.escape(lines[i]))
                i += 1
            body.append('<pre>' + '\n'.join(code_lines) + '</pre>')
            i += 1
            continue
        if line.startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s:-]+\|', lines[i + 1].strip()):
            hdr = [c.strip() for c in line.strip().strip('|').split('|')]
            aligns = [c.strip() for c in lines[i + 1].strip().strip('|').split('|')]
            num_cols = {idx for idx, a in enumerate(aligns) if a.endswith(':')}
            tbl = ['<table><tr>' + ''.join(f'<th class="{"num" if j in num_cols else ""}">{inline_fmt(h)}</th>' for j, h in enumerate(hdr)) + '</tr>']
            i += 2
            while i < len(lines) and lines[i].startswith('|'):
                cols = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                tbl.append('<tr>' + ''.join(f'<td class="{"num" if j in num_cols else ""}">{inline_fmt(c)}</td>' for j, c in enumerate(cols)) + '</tr>')
                i += 1
            tbl.append('</table>')
            body.append(''.join(tbl))
            continue
        if line.startswith('# '):
            body.append(f'<h1>{inline_fmt(line[2:])}</h1>')
        elif line.startswith('## '):
            body.append(f'<h2>{inline_fmt(line[3:])}</h2>')
        elif line.startswith('### '):
            body.append(f'<h3>{inline_fmt(line[4:])}</h3>')
        elif line.startswith('> '):
            q = [inline_fmt(line[2:])]
            while i + 1 < len(lines) and lines[i + 1].startswith('> '):
                i += 1
                q.append(inline_fmt(lines[i][2:]))
            body.append('<div class="note">' + '<br>'.join(q) + '</div>')
        elif re.match(r'^\d+\.\s+', line):
            items = []
            while i < len(lines) and (re.match(r'^\d+\.\s+', lines[i]) or lines[i].startswith('   ')):
                if re.match(r'^\d+\.\s+', lines[i]):
                    items.append(inline_fmt(re.sub(r'^\d+\.\s+', '', lines[i])))
                else:
                    items[-1] += '<br>' + inline_fmt(lines[i].strip())
                i += 1
            body.append('<ol>' + ''.join(f'<li>{it}</li>' for it in items) + '</ol>')
            continue
        elif line.startswith('- '):
            items = []
            while i < len(lines) and lines[i].startswith('- '):
                items.append(inline_fmt(lines[i][2:]))
                i += 1
            body.append('<ul>' + ''.join(f'<li>{it}</li>' for it in items) + '</ul>')
            continue
        elif line.strip() != '---' and line.strip():
            body.append(f'<p>{inline_fmt(line)}</p>')
        i += 1
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>" + "\n".join(body) + "</body></html>"


def build_pdf(readme_path, out_pdf, font_dir='/usr/share/fonts/truetype'):
    md_text = open(readme_path, encoding='utf-8').read()
    html_doc = md_to_html(md_text)
    os.makedirs(os.path.dirname(out_pdf) or '.', exist_ok=True)
    story = pymupdf.Story(html=html_doc, archive=pymupdf.Archive(font_dir))
    writer = pymupdf.DocumentWriter(out_pdf)
    mediabox = pymupdf.paper_rect('a4')
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(mediabox)
        story.draw(dev, None)
        writer.end_page()
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readme', default='README.md')
    parser.add_argument('--output', default='docs/README_Token_Prepending.pdf')
    parser.add_argument('--font_dir', default='/usr/share/fonts/truetype')
    args = parser.parse_args()
    build_pdf(args.readme, args.output, args.font_dir)


if __name__ == '__main__':
    main()
