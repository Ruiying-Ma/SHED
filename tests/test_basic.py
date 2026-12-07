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
    assert out.startswith(TOC_INSTRUCTIONS)
    assert "TABLE OF CONTENTS (TOC):\n" in out


def test_toc_instructions_only_for_clients_without_server_instructions(tmp_path):
    from types import SimpleNamespace

    from shed_tools import mcp_server
    from shed_tools.prompts import TOC_INSTRUCTIONS

    p = tmp_path / "doc.md"
    p.write_text(MD)

    def ctx(name):
        info = SimpleNamespace(name=name)
        session = SimpleNamespace(client_params=SimpleNamespace(client_info=info))
        return SimpleNamespace(request_context=SimpleNamespace(session=session))

    for name in mcp_server.CLIENTS_WITH_INSTRUCTIONS:
        assert mcp_server.index_document(str(p), ctx=ctx(name)).startswith("doc_id: ")
    assert mcp_server.index_document(str(p), ctx=ctx("cursor")).startswith(TOC_INSTRUCTIONS)
    assert mcp_server.index_document(str(p)).startswith(TOC_INSTRUCTIONS)  # no client info


def test_skill_has_current_toc_instructions():
    from pathlib import Path

    from shed_tools.prompts import TOC_INSTRUCTIONS

    skill = (Path(__file__).parent.parent / "plugin/skills/shed/SKILL.md").read_text()
    assert TOC_INSTRUCTIONS.replace("TOC INSTRUCTIONS:\n", "", 1) in skill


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


def test_skill_has_current_workflow():
    from pathlib import Path

    from shed_tools.prompts import MCP_AGENT_PROMPT

    skill = (Path(__file__).parent.parent / "plugin/skills/shed/SKILL.md").read_text()
    assert MCP_AGENT_PROMPT in skill
