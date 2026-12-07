"""Markdown, HTML and DOCX: heading levels are explicit, so no layout model is needed."""
import re
from html.parser import HTMLParser
from typing import List, Tuple

Sections = List[Tuple[int, str, str]]

_ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")


def _split(items: List[Tuple[str, object]]) -> Tuple[Sections, str]:
    """items: ("h", (level, title)) or ("t", text) in order -> (sections, preamble)."""
    sections: Sections = []
    preamble: List[str] = []
    cur = None  # [level, title, [texts]]
    for kind, val in items:
        if kind == "h":
            if cur is not None:
                sections.append((cur[0], cur[1], "\n\n".join(cur[2]).strip()))
            cur = [val[0], val[1], []]
        else:
            (preamble if cur is None else cur[2]).append(val)
    if cur is not None:
        sections.append((cur[0], cur[1], "\n\n".join(cur[2]).strip()))
    return sections, "\n\n".join(preamble).strip()


def parse_markdown(text: str) -> Tuple[Sections, str]:
    items: List[Tuple[str, object]] = []
    buf: List[str] = []
    in_fence = False
    lines = text.splitlines()

    def flush():
        if any(l.strip() for l in buf):
            items.append(("t", "\n".join(buf).strip()))
        buf.clear()

    for line in lines:
        if _FENCE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        if not in_fence:
            m = _ATX.match(line)
            if m:
                flush()
                items.append(("h", (len(m.group(1)), m.group(2).strip())))
                continue
            m = _SETEXT.match(line)
            if m and buf and buf[-1].strip():
                # Setext heading: the previous line is the heading text
                title = buf.pop().strip()
                flush()
                items.append(("h", (1 if m.group(1)[0] == "=" else 2, title)))
                continue
        buf.append(line)
    flush()
    return _split(items)


class _HTMLSections(HTMLParser):
    BLOCK = {"p", "div", "li", "tr", "br", "section", "article", "table", "ul", "ol", "pre",
             "blockquote", "dd", "dt", "figcaption", "header", "footer"}
    SKIP = {"script", "style", "noscript", "template", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items: List[Tuple[str, object]] = []
        self.text: List[str] = []
        self.heading_level = 0
        self.heading: List[str] = []
        self.skip = 0

    def _flush_text(self):
        t = re.sub(r"[ \t]+", " ", "".join(self.text))
        t = re.sub(r"\n\s*\n+", "\n\n", t).strip()
        if t:
            self.items.append(("t", t))
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush_text()
            self.heading_level = int(tag[1])
            self.heading = []
        elif tag in self.BLOCK:
            (self.heading if self.heading_level else self.text).append(" " if self.heading_level else "\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif re.fullmatch(r"h[1-6]", tag) and self.heading_level:
            title = " ".join("".join(self.heading).split())
            if title:
                self.items.append(("h", (self.heading_level, title)))
            self.heading_level = 0
        elif tag in self.BLOCK:
            (self.heading if self.heading_level else self.text).append(" " if self.heading_level else "\n")

    def handle_data(self, data):
        if self.skip:
            return
        (self.heading if self.heading_level else self.text).append(data)

    def close(self):
        super().close()
        self._flush_text()


def parse_html(text: str) -> Tuple[Sections, str]:
    p = _HTMLSections()
    p.feed(text)
    p.close()
    return _split(p.items)


def parse_docx(path: str) -> Tuple[Sections, str]:
    try:
        import docx  # python-docx
    except ImportError as e:
        raise ImportError("DOCX support needs python-docx: pip install 'shed-tools[docx]'") from e
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(path)
    items: List[Tuple[str, object]] = []
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, d)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            m = re.fullmatch(r"Heading (\d)", style)
            if m:
                items.append(("h", (int(m.group(1)), text)))
            elif style == "Title":
                items.append(("h", (1, text)))
            else:
                items.append(("t", text))
        elif tag == "tbl":
            table = Table(child, d)
            rows = [" | ".join(c.text.strip() for c in row.cells) for row in table.rows]
            if rows:
                items.append(("t", "\n".join(rows)))
    return _split(items)
