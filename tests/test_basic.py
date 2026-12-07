import asyncio
import json
import os

import fitz
import pytest

from shed_tools import Document, TocOptions
from shed_tools.builder import build_sht_from_levels
from shed_tools.layout import markup, outline
from shed_tools.toc import section_own_texts, section_texts, strip_leading_numbering, toc_headings

MD = """Intro paragraph before any heading.

# Methods

We did things.

## Data

```
# not a heading (code)
```

Collected data.

## Model

Trained a model.

# Results

It worked.
"""


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SHED_CACHE_DIR", str(tmp_path / "cache"))


def test_markdown_toc_and_sections(tmp_path):
    p = tmp_path / "doc.md"
    p.write_text(MD)
    doc = Document.load(p)
    assert doc.backend == "markdown"
    assert doc.toc().splitlines() == [
        "0 | (front matter: text before the first heading)",
        "1 | Methods", "1.1 | Data", "1.2 | Model", "2 | Results",
    ]
    assert doc.read_section("1.1").startswith("Data\n")
    assert "# not a heading (code)" in doc.read_section("1.1")
    full = doc.read_section("1")
    assert "We did things." in full and "Trained a model." in full and "It worked." not in full
    own = doc.read_section_own("1")
    assert own["text"].startswith("We did things.") and "Collected" not in own["text"]
    assert doc.read_section("0") == "Intro paragraph before any heading."
    assert doc.toc(max_depth=1).splitlines()[1:] == ["1 | Methods", "2 | Results"]
    with pytest.raises(KeyError):
        doc.read_section("9")


def test_html(tmp_path):
    p = tmp_path / "doc.html"
    p.write_text("<html><head><title>x</title><style>h1{}</style></head><body>"
                 "<h1>Top</h1><p>alpha</p><h3>Deep</h3><p>beta <b>bold</b></p><h2>Mid</h2><p>gamma</p>"
                 "</body></html>")
    doc = Document.load(p)
    # h3 directly under h1, then h2 is a sibling of it (nearest shallower ancestor rule)
    assert doc.toc().splitlines() == ["1 | Top", "1.1 | Deep", "1.2 | Mid"]
    assert "beta bold" in doc.read_section("1.1")


def test_docx(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("Agreement", level=1)
    d.add_paragraph("Preamble text.")
    d.add_heading("Definitions", level=2)
    d.add_paragraph("Words mean things.")
    p = tmp_path / "c.docx"
    d.save(p)
    doc = Document.load(p)
    assert doc.toc().splitlines() == ["1 | Agreement", "1.1 | Definitions"]
    assert "Words mean things." in doc.read_section("1.1")


def _pdf_with_outline(path):
    doc = fitz.open()
    for i, (title, body) in enumerate([("Introduction", "Intro body."), ("Background", "Bg body."),
                                       ("Conclusion", "End body.")]):
        page = doc.new_page()
        page.insert_text((72, 72), title, fontsize=16)
        page.insert_text((72, 110), body, fontsize=11)
    doc.set_toc([[1, "Introduction", 1], [2, "Background", 2], [1, "Conclusion", 3]])
    doc.save(path)


def test_pdf_outline(tmp_path):
    p = tmp_path / "o.pdf"
    _pdf_with_outline(p)
    assert outline.read_outline(str(p)) == [[1, "Introduction", 1], [2, "Background", 2], [1, "Conclusion", 3]]
    doc = Document.load(p, backend="outline")
    assert doc.toc().splitlines() == ["1 | Introduction", "1.1 | Background", "2 | Conclusion"]
    assert doc.read_section_own("1.1")["text"] == "Bg body."
    assert "Bg body." in doc.read_section("1") and "End body." not in doc.read_section("1")


def test_cache_roundtrip(tmp_path):
    p = tmp_path / "doc.md"
    p.write_text(MD)
    a = Document.load(p)
    b = Document.load(p)  # from cache
    assert a.tree == b.tree


def test_levels_builder_matches_toc_functions():
    tree = build_sht_from_levels([(1, "A", "a."), (3, "B", "b."), (2, "C", "c.")])
    nodes = tree["nodes"]
    assert toc_headings(nodes) == {"1": "A", "1.1": "B", "1.2": "C"}
    assert section_texts(nodes)["1"] == "A\na.\nB\nb.\nC\nc."
    assert section_own_texts(nodes)["1.1"] == {"heading": "B", "text": "b."}


def test_strip_leading_numbering():
    assert strip_leading_numbering("Item 1A. Risk Factors") == "Risk factors"
    assert strip_leading_numbering("4.2 CNN Topology") == "Cnn topology"


def test_mcp_server_tools(tmp_path):
    from shed_tools import mcp_server
    p = tmp_path / "doc.md"
    p.write_text(MD)

    async def run():
        names = {t.name for t in await mcp_server.mcp.list_tools()}
        assert names == {"index_document", "get_toc", "read_section", "list_documents"}
        out = await mcp_server.mcp.call_tool("index_document", {"path": str(p)})
        assert not out.is_error
        assert "1.1 | Data" in out.content[0].text
        out = await mcp_server.mcp.call_tool("read_section", {"doc_id": str(p), "section_id": "1.2"})
        assert "Trained a model." in out.content[0].text

    asyncio.run(run())


def test_read_section_paging(tmp_path, monkeypatch):
    from shed_tools import mcp_server
    monkeypatch.setattr(mcp_server, "DEFAULT_PART_CHARS", 10)
    p = tmp_path / "doc.md"
    p.write_text("# H\n\n" + "x" * 25)
    mcp_server.index_document(str(p))
    first = mcp_server.read_section(str(p), "1", part=1)
    assert first.startswith("[part 1/3 of section 1]")
    assert first.endswith("[end of part 1/3 of section 1; call read_section with part=2 for the next part]")
    assert mcp_server.read_section(str(p), "1", part=3).endswith("this is the last part]")
    assert "does not exist" in mcp_server.read_section(str(p), "1", part=4)


def test_mcp_server_has_paper_prompts(tmp_path):
    from shed_tools import mcp_server
    from shed_tools.prompts import SECTION_ID_DESCRIPTION, TOC_INSTRUCTIONS

    p = tmp_path / "doc.md"
    p.write_text(MD)

    async def run():
        assert TOC_INSTRUCTIONS in mcp_server.mcp.instructions
        tools = {t.name: t for t in await mcp_server.mcp.list_tools()}
        schema = tools["read_section"].input_schema["properties"]["section_id"]
        assert schema["description"] == SECTION_ID_DESCRIPTION

    asyncio.run(run())
    out = mcp_server.index_document(str(p))
    assert out.startswith("doc_id: ")  # the TOC rules are in the server instructions only
    assert "TABLE OF CONTENTS (TOC):\n" in out


def test_mcp_text_comes_from_skill():
    """Every tool and argument the MCP server exposes has a description from SKILL.md, and the
    server instructions hold the skill's intro, workflow and TOC instructions but not its Tools."""
    from shed_tools import mcp_server, prompts

    instructions = mcp_server.mcp.instructions
    assert instructions == prompts.MCP_INSTRUCTIONS
    assert instructions.startswith("SHED builds")
    assert "## Workflow" in instructions and "## Reading the TOC" in instructions
    assert "## Tools" not in instructions and "### `" not in instructions
    assert prompts.TOC_INSTRUCTIONS in instructions

    async def run():
        tools = await mcp_server.mcp.list_tools()
        assert {t.name for t in tools} == set(prompts.TOOLS)
        for t in tools:
            assert t.description == prompts.tool_description(t.name)
            for arg, schema in t.input_schema["properties"].items():
                assert schema.get("description") == prompts.arg_description(t.name, arg), (t.name, arg)

    asyncio.run(run())


def test_toc_one_line_per_section_and_section_subtree(tmp_path):
    from shed_tools.layout import markup  # noqa: F401  (HTML backend)

    p = tmp_path / "doc.html"
    p.write_text("<h1>Title</h1><p>x</p><h2>Part one<br>and\ntwo</h2><p>y</p>"
                 "<h3>Deep</h3><p>z</p><h2>Other</h2><p>w</p>")
    doc = Document.load(str(p))
    toc = doc.toc()
    assert "1.1 | Part one and two" in toc.splitlines()
    assert all(" | " in line for line in toc.splitlines())
    assert doc.toc(section_id="1.1").splitlines() == ["1.1 | Part one and two", "1.1.1 | Deep"]
    assert doc.toc(section_id="1.1", max_depth=1).splitlines() == ["1.1 | Part one and two"]
    assert doc.toc(max_depth=2).splitlines() == ["1 | Title", "1.1 | Part one and two", "1.2 | Other"]
    with pytest.raises(KeyError):
        doc.toc(section_id="9")


def test_auto_prefers_bookmarks_even_when_huridocs_is_up(tmp_path, monkeypatch):
    from shed_tools.document import _resolve_backend
    from shed_tools.layout import huridocs

    monkeypatch.setattr(huridocs, "is_up", lambda *a, **k: True)
    with_bookmarks = tmp_path / "o.pdf"
    _pdf_with_outline(with_bookmarks)
    assert _resolve_backend(str(with_bookmarks), "auto") == "outline"

    without = tmp_path / "plain.pdf"
    d = fitz.open()
    d.new_page().insert_text((72, 72), "Hello")
    d.save(str(without))
    assert _resolve_backend(str(without), "auto") == "huridocs"


def test_plugin_versions_match_package():
    """The Claude Code/Codex and Antigravity plugins carry the package's version."""
    import json
    from pathlib import Path

    import shed_tools

    root = Path(__file__).parent.parent
    versions = {
        "plugin/.claude-plugin/plugin.json": json.loads((root / "plugin/.claude-plugin/plugin.json").read_text())["version"],
        ".claude-plugin/marketplace.json": json.loads((root / ".claude-plugin/marketplace.json").read_text())["plugins"][0]["version"],
        ".antigravity-plugin/plugin.json": json.loads((root / ".antigravity-plugin/plugin.json").read_text())["version"],
    }
    assert set(versions.values()) == {shed_tools.__version__}, versions
