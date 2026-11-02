"""MCP server: lets any MCP client (Claude Code, Claude Desktop, Cursor, Codex, ...) navigate
documents by their table of contents.

    shed-tools serve            # stdio transport

Tools: index_document, get_toc, read_section, search_sections, list_documents.
"""
import functools
import json
import os
from typing import Dict, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__
from .document import Document, cache_dir
from .toc import TocOptions

# Long sections are returned in pages so one call can't flood the agent's context.
DEFAULT_PAGE_CHARS = int(os.environ.get("SHED_PAGE_CHARS", "20000"))

mcp = MCPServer(
    "shed",
    version=__version__,
    instructions=(
        "SHED gives you a document's table of contents (TOC) so you can read only the sections you "
        "need instead of the whole document. Workflow: call index_document(path) once; read the TOC "
        "it returns; call read_section(doc_id, section_id) for the sections relevant to the task; use "
        "search_sections to find terms the TOC doesn't reveal. Answer from the TOC alone when it suffices."
    ),
)

_docs: Dict[str, Document] = {}


def _doc_id(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _registry_path():
    return cache_dir() / "indexed.json"


def _registry() -> Dict[str, Dict]:
    try:
        with open(_registry_path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _register(key: str, doc: Document, fast: bool):
    # Remember how each document was indexed, so later calls (even after a server restart)
    # rebuild the same TOC instead of re-resolving backend="auto".
    reg = _registry()
    reg[key] = {"backend": doc.backend, "fast": fast,
                "include_list_items": doc.toc_options.include_list_items,
                "strip_numbering": doc.toc_options.strip_numbering}
    tmp = _registry_path().with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(reg, f, indent=1)
    os.replace(tmp, _registry_path())


def _load(key: str, backend: str, fast: bool, include_list_items: bool, strip_numbering: bool) -> Document:
    doc = Document.load(key, backend=backend, fast=fast,
                        toc_options=TocOptions(include_list_items=include_list_items,
                                               strip_numbering=strip_numbering))
    _docs[key] = doc
    _register(key, doc, fast)
    return doc


def _get(doc_id: str) -> Document:
    key = _doc_id(doc_id)
    if key not in _docs:
        opts = _registry().get(key) or {"backend": "auto", "fast": True,
                                        "include_list_items": False, "strip_numbering": False}
        _load(key, **opts)
    return _docs[key]


def _agent_errors(fn):
    """Turn expected failures into messages the agent can act on."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except KeyError as e:
            raise ToolError(e.args[0] if e.args else str(e)) from None
        except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
            raise ToolError(f"{type(e).__name__}: {e}") from None
    return wrapper


@mcp.tool()
@_agent_errors
def index_document(path: str, backend: str = "auto", fast: bool = True,
                   include_list_items: bool = False, strip_numbering: bool = False) -> str:
    """Build the section hierarchy of a document and return its numbered table of contents.

    Args:
        path: path to a PDF, Markdown, HTML or DOCX file
        backend: "auto" (default), "huridocs" (SHED layout analysis, best for PDFs without
            bookmarks; needs Docker), "outline" (PDF bookmarks), "markdown", "html", "docx"
        fast: for "huridocs", use the fast models (default). Set false to use the slower VGT
            model, which the paper used and which can find different headers
        include_list_items: also list numbered clauses/list items as sections (useful for contracts)
        strip_numbering: remove the document's own numbering ("1.2", "Item 7.") from headings

    Returns a header line with the doc_id, then one "section_id | heading" line per section.
    Indexing is cached, so calling this again is cheap.
    """
    key = _doc_id(path)
    doc = _load(key, backend, fast, include_list_items, strip_numbering)
    s = doc.summary()
    header = (f"doc_id: {key}\nbackend: {s['backend']}  sections: {s['num_sections']}  "
              f"max depth: {s['max_depth']}\n\nTABLE OF CONTENTS (section_id | heading):\n")
    toc = doc.toc()
    if not toc:
        toc = "(the document is empty)"
    return header + toc


@mcp.tool()
@_agent_errors
def get_toc(doc_id: str, max_depth: Optional[int] = None) -> str:
    """Return the numbered table of contents of an indexed document.

    Args:
        doc_id: the doc_id (or path) returned by index_document
        max_depth: only show sections up to this depth (1 = top level); useful for very long documents
    """
    return _get(doc_id).toc(max_depth=max_depth)


@mcp.tool()
@_agent_errors
def read_section(doc_id: str, section_id: str, page: int = 1) -> str:
    """Return the heading and full text of a section, including its subsections.

    Args:
        doc_id: the doc_id (or path) returned by index_document
        section_id: the number before "|" in the TOC, e.g. "2.1"
        page: long sections are split into pages; ask for page 2, 3, ... to continue
    """
    text = _get(doc_id).read_section(section_id)
    n = DEFAULT_PAGE_CHARS
    pages = max(1, -(-len(text) // n))
    if page < 1 or page > pages:
        return f"Section {section_id} has {pages} page(s); page {page} does not exist."
    chunk = text[(page - 1) * n: page * n]
    if pages > 1:
        chunk += f"\n\n[page {page}/{pages} of section {section_id}" + (
            f"; call read_section with page={page + 1} for more]" if page < pages else "]")
    return chunk


@mcp.tool()
@_agent_errors
def search_sections(doc_id: str, query: str, regex: bool = False, max_results: int = 20) -> str:
    """Find sections whose heading or text contains `query` (case-insensitive).

    Returns one line per matching section: "section_id | heading | snippet".
    Use read_section to read a match in full.
    """
    hits = _get(doc_id).search(query, regex=regex, max_results=max_results)
    if not hits:
        return f"No section matches {query!r}."
    return "\n".join(f"{h['section_id']} | {h['heading']} | {h['snippet']}" for h in hits)


@mcp.tool()
def list_documents() -> str:
    """List the documents indexed in this session."""
    if not _docs:
        return "No documents indexed yet. Call index_document(path)."
    return "\n".join(f"{k}  ({d.summary()['num_sections']} sections, {d.backend})" for k, d in _docs.items())


def main():
    mcp.run()


if __name__ == "__main__":
    main()
