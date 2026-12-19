"""Tiny Markdown -> HTML converter (headings, bold, code, lists, tables) for reading notes in a browser.
   python3 md2html.py in.md [out.html]"""
import html, re, sys

def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)

def convert(md):
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        l = lines[i]
        if not l.strip():
            i += 1; continue
        if m := re.match(r"(#{1,4}) (.*)", l):
            n = len(m.group(1)); out.append(f"<h{n}>{inline(m.group(2))}</h{n}>"); i += 1; continue
        if l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            body = [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c) for c in r)]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>"); continue
        if re.match(r"\s*(-|\d+\.) ", l):
            tag = "ol" if re.match(r"\s*\d+\.", l) else "ul"; items = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|")):
                s = lines[i]
                if re.match(r"\s*(-|\d+\.) ", s):
                    items.append(re.sub(r"\s*(-|\d+\.) ", "", s, count=1))
                else:
                    items[-1] += " " + s.strip()
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>"); continue
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||\s*(-|\d+\.) )", lines[i]):
            para.append(lines[i].strip()); i += 1
        out.append(f"<p>{inline(' '.join(para))}</p>")
    return "\n".join(out)

CSS = """body{font:16px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:860px;margin:40px auto;padding:0 24px;color:#222}
h1{font-size:26px;margin-bottom:8px}h2{font-size:20px;margin-top:32px;border-bottom:1px solid #e6e6e6;padding-bottom:4px}
code{background:#f3f3f3;padding:1px 5px;border-radius:4px;font-size:14px}
table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0}th,td{border-bottom:1px solid #e6e6e6;padding:6px 8px;text-align:left;vertical-align:top}
th{color:#6b6b6b;font-weight:600}li{margin:4px 0}"""

if __name__ == "__main__":
    src = sys.argv[1]; dst = sys.argv[2] if len(sys.argv) > 2 else re.sub(r"\.md$", ".html", src)
    md = open(src).read(); title = re.search(r"^# (.*)", md, re.M)
    open(dst, "w").write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title.group(1) if title else src)}</title>"
                         f"<style>{CSS}</style></head><body>{convert(md)}</body></html>")
    print("wrote", dst)
