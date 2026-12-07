"""Turn an SHT into what an agent sees: a numbered TOC and per-section text.

Ported from SHTRAG `agents/utils.py:get_toc_level`, `agents/listing.py`, and the
per-document functions of `agents/merge_toc_{numbered,textspan,greptext}_clean.py`.

SHTRAG branched on dataset names; those branches are now two options:

    include_list_items  list items are TOC entries         (paper: contract)
    strip_numbering     drop "1.2", "Item 3.", "(a)" ...   (paper: contract, finance, qasper)

`PAPER_PRESETS` gives the exact settings used for each paper dataset.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ._text import get_grep_successor_head_id, get_nondummy_ancestors, get_successor_head_id


@dataclass(frozen=True)
class TocOptions:
    include_list_items: bool = False
    strip_numbering: bool = False


PAPER_PRESETS = {
    "civic": TocOptions(include_list_items=False, strip_numbering=False),
    "contract": TocOptions(include_list_items=True, strip_numbering=True),
    "finance": TocOptions(include_list_items=False, strip_numbering=True),
    "qasper": TocOptions(include_list_items=False, strip_numbering=True),
}

# ---------------------------------------------------------------------------
# Leading-numbering removal (verbatim from SHTRAG agents/listing.py)
# ---------------------------------------------------------------------------
ROMAN_UPPER = r'M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})'
ROMAN_LOWER = r'm{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})'
NUMERIC = r'[1-9][0-9]?'
NUMERIC_MULTI = r'[1-9][0-9]?(?:[.\-][1-9][0-9]?)+'
ALPHA_UPPER = r'[A-Z]'
ALPHA_LOWER = r'[a-z]'
NUMERIC_SUFFIX = r'[1-9][0-9]?[A-Za-z]'
NUM = rf'(?:{NUMERIC_MULTI}|{NUMERIC_SUFFIX}|{NUMERIC}|{ALPHA_UPPER}|{ALPHA_LOWER}|{ROMAN_UPPER}|{ROMAN_LOWER})'
BULLET = r'[・\-–—*+•‣⁃○∙◦⦾⦿•‣◦⁃∙○●-]'
PREFIXES = ["item", "section", "article", "ariticle", "note", "part", "chapter"]
PREFIX_PATTERN = r'(?:' + '|'.join(PREFIXES) + r')'
PATTERNS = [
    rf'^[ \t]*{BULLET}+[ \t]+',
    rf'^[ \t]*{PREFIX_PATTERN}[ \t]+{NUM}[ \t]*[.:]?[ \t]*',
    rf'^[ \t]*\([ \t]*{NUM}[ \t]*\)[ \t]*',
    rf'^[ \t]*{NUM}[ \t]*[\.\)][ \t]*',
    rf'^[ \t]*{NUM}[ \t]+',
    rf'^[ \t]*§[ \t]*{NUM}[ \t]*',
]
COMPILED = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


def strip_leading_numbering(text: str) -> str:
    """Iteratively remove stacked leading numbering/prefixes, then `str.capitalize()`."""
    text = text.strip()
    while True:
        for pattern in COMPILED:
            new_text = pattern.sub('', text, count=1)
            if new_text != text:
                text = new_text.strip()
                break
        else:
            break
    return text.capitalize()


# ---------------------------------------------------------------------------
# TOC numbering
# ---------------------------------------------------------------------------
def _head_types(opts: TocOptions) -> List[str]:
    return ['head', 'list'] if opts.include_list_items else ['head']


def _banned_types(opts: TocOptions) -> List[str]:
    return ['text'] if opts.include_list_items else ['text', 'list']


def get_toc_level(nodes: List[Dict], opts: TocOptions) -> Dict[int, List[int]]:
    """Map each TOC node id to its TOC number, e.g. [2, 1] for "2.1". -1 (root) maps to []."""
    m_id_to_node = {node["id"]: node for node in nodes}
    m_parent_span = {-1: 0}
    m_id_level = {-1: []}
    banned_type = _banned_types(opts)

    for node in nodes:
        if node['is_dummy'] == True:
            continue
        if node['type'] in banned_type:
            continue

        assert node['heading'].strip() != ""
        nondummy_ancestors = get_nondummy_ancestors(nodes, node['id'])
        parent_id = -1
        for tmp_id in nondummy_ancestors[::-1]:
            if m_id_to_node[tmp_id]['is_dummy'] == False and m_id_to_node[tmp_id]['type'] not in banned_type:
                parent_id = tmp_id
                break

        parent_level = m_id_level[parent_id]
        level = [l for l in parent_level] + [m_parent_span[parent_id] + 1]
        m_parent_span[parent_id] += 1
        m_parent_span[node['id']] = 0
        m_id_level[node['id']] = level

    return m_id_level


def _level_str(level: List[int]) -> str:
    return ".".join(str(num).strip() for num in level)


def _fmt_heading(heading: str, opts: TocOptions) -> str:
    return strip_leading_numbering(heading.strip()) if opts.strip_numbering else heading.strip()


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------
def toc_headings(nodes: List[Dict], opts: TocOptions = TocOptions()) -> Dict[str, str]:
    """{section_id: heading} -- the lines of the numbered TOC (SHTRAG `toc_numbered_clean`)."""
    m_id_level = get_toc_level(nodes, opts)
    banned_type = _banned_types(opts)
    m_id_to_node = {node["id"]: node for node in nodes}
    out: Dict[str, str] = {}
    for node in nodes:
        if node['id'] not in m_id_level:
            continue
        raw_heading = node['heading'].strip()
        heading = raw_heading
        if opts.include_list_items and len(raw_heading) <= 4:
            # A bare "1." or "(a)" list marker: show the start of the text that follows.
            next_id = None
            cur_id = node['id'] + 1
            while cur_id in m_id_to_node:
                if m_id_to_node[cur_id]['is_dummy'] == False:
                    if m_id_to_node[cur_id]['type'] in banned_type:
                        next_id = cur_id
                    break
                cur_id += 1
            if next_id is not None:
                next_node_txt = " ".join(m_id_to_node[next_id]['texts'])
                suffix = "..." if len(next_node_txt) > 80 else ""
                heading = raw_heading + " " + next_node_txt[:80] + suffix
        # One line per section: line breaks inside a heading would split its TOC entry.
        out[_level_str(m_id_level[node['id']])] = " ".join(_fmt_heading(heading, opts).split())
    return out


def format_toc(headings: Dict[str, str]) -> str:
    """Render `toc_headings` as "1.2 | Heading" lines."""
    return "\n".join(f"{sid} | {h}" for sid, h in headings.items())


def _span(nodes: List[Dict], node_id: int, end: int, opts: TocOptions, include_own_heading: bool) -> Tuple[str, str]:
    head_types = _head_types(opts)
    own_heading = _fmt_heading(nodes[node_id]['heading'], opts)
    text = own_heading + "\n" if (include_own_heading and nodes[node_id]['type'] == 'head') else (own_heading if include_own_heading else "")
    for ni in range(node_id + 1, end):
        n = nodes[ni]
        if n['is_dummy']:
            continue
        if n['type'] == 'text':
            text += " ".join(n['texts']).strip() + "\n"
        else:
            if not include_own_heading:
                assert n['type'] not in head_types
            text += n['heading'].strip()
            if n['type'] == 'head':
                text += "\n"
    return own_heading, text.strip()


def section_texts(nodes: List[Dict], opts: TocOptions = TocOptions()) -> Dict[str, str]:
    """{section_id: heading + full text including subsections} (SHTRAG `toc_textspan_clean`).

    This is what the paper's agent got back from `read_section`.
    """
    head_types = _head_types(opts)
    out: Dict[str, str] = {}
    for node_id, level in get_toc_level(nodes, opts).items():
        if node_id == -1:
            continue
        end = get_successor_head_id(nodes, node_id, head_types)
        out[_level_str(level)] = _span(nodes, node_id, end, opts, include_own_heading=True)[1]
    return out


def section_own_texts(nodes: List[Dict], opts: TocOptions = TocOptions()) -> Dict[str, Dict[str, str]]:
    """{section_id: {"heading", "text"}} where text stops at the next heading of any level
    (SHTRAG `toc_greptext_clean`)."""
    head_types = _head_types(opts)
    out: Dict[str, Dict[str, str]] = {}
    for node_id, level in get_toc_level(nodes, opts).items():
        if node_id == -1:
            continue
        end = get_grep_successor_head_id(nodes, node_id, head_types)
        heading, text = _span(nodes, node_id, end, opts, include_own_heading=False)
        out[_level_str(level)] = {"heading": heading, "text": text}
    return out
