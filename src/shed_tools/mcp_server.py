"""MCP server: lets any MCP client (Claude Code, Claude Desktop, Cursor, Codex, ...) navigate
documents by their table of contents.

    shed-tools serve            # stdio transport

Tools: index_document, get_toc, read_section, list_documents.
"""
import functools
import json
import os
from typing import Annotated, Dict, Optional

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from . import __version__
from .prompts import MCP_INSTRUCTIONS, SECTION_ID_DESCRIPTION, TOC_INSTRUCTIONS
from .document import Document, cache_dir
from .toc import TocOptions

# Long sections are returned in parts so one call can't flood the agent's context.
DEFAULT_PART_CHARS = int(os.environ.get("SHED_PART_CHARS", "20000"))

mcp = MCPServer(
    "shed",
    version=__version__,
    instructions=MCP_INSTRUCTIONS,
)

_docs: Dict[str, Document] = {}

# MCP clients known to give the server instructions (which include the TOC instructions) to the
# model. For them, index_document leaves the TOC instructions out of its result, so the model
# does not read them twice. Every other client gets them in the result, which all clients show.
CLIENTS_WITH_INSTRUCTIONS = {"claude-code", "codex-mcp-client"}


def _client_name(ctx: Optional[Context]) -> Optional[str]:
    try:
        params = ctx.request_context.session.client_params
        return params.client_info.name
    except Exception:  # no request (direct call), or the client sent no client info
        return None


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
                   include_list_items: bool = False, strip_numbering: bool = False,
                   ctx: Optional[Context] = None) -> str:
    """Build the section hierarchy of a document and return its numbered table of contents.

    Args:
        path: path to a PDF, Markdown, HTML or DOCX file
        backend: "auto" (default), "huridocs" (SHED layout analysis, best for PDFs without
            bookmarks; needs Docker), "outline" (PDF bookmarks), "markdown", "html", "docx"
        fast: for "huridocs", use the fast models (default). Set false to use the slower VGT
            model, which the paper used and which can find different headers
        include_list_items: also list numbered clauses/list items as sections (useful for contracts)
        strip_numbering: remove the document's own numbering ("1.2", "Item 7.") from headings

    Returns how to read the TOC, the doc_id, then one "section_id | heading" line per section.
    Indexing is cached, so calling this again is cheap.
    """
    key = _doc_id(path)
    doc = _load(key, backend, fast, include_list_items, strip_numbering)
    s = doc.summary()
    rules = "" if _client_name(ctx) in CLIENTS_WITH_INSTRUCTIONS else TOC_INSTRUCTIONS + "\n\n"
    header = (f"{rules}doc_id: {key}\nbackend: {s['backend']}  sections: {s['num_sections']}  "
              f"max depth: {s['max_depth']}\n\nTABLE OF CONTENTS (TOC):\n")
    toc = doc.toc()
    if not toc:
        toc = "(the document is empty)"
    return header + toc


@mcp.tool()
@_agent_errors
def get_toc(
    doc_id: Annotated[str, Field(description="The doc_id (or path) returned by index_document.")],
    max_depth: Annotated[Optional[int], Field(description="The number of TOC levels to show, counted from the top level, or from `section_id` when given (1 = only that level).")] = None,
    section_id: Annotated[Optional[str], Field(description="Show only this section and its subsections, e.g. to expand one part of a TOC shown with `max_depth`.")] = None,
) -> str:
    """Return the numbered table of contents (TOC) of an indexed document, or of one of its sections.

    For a very long document, call it with max_depth=2 to see the top levels, then call it with
    section_id to see the subsections of a part that looks relevant.
    """
    return _get(doc_id).toc(max_depth=max_depth, section_id=section_id)


@mcp.tool()
@_agent_errors
def read_section(
    doc_id: Annotated[str, Field(description="The doc_id (or path) returned by index_document.")],
    section_id: Annotated[str, Field(description=SECTION_ID_DESCRIPTION)],
    part: Annotated[int, Field(description="Long sections are split into parts of about 20,000 characters, counted from the start of the section; part 1 is the beginning. A section that is split says so at the start and end of each part, e.g. [part 1/3 of section 2.1].")] = 1,
) -> str:
    """Retrieve the content of a specific section in the document: its heading and text, including all of its subsections."""
    text = _get(doc_id).read_section(section_id)
    n = DEFAULT_PART_CHARS
    parts = max(1, -(-len(text) // n))
    if part < 1 or part > parts:
        return f"Section {section_id} has {parts} part(s); part {part} does not exist."
    chunk = text[(part - 1) * n: part * n]
    if parts > 1:
        more = f"; call read_section with part={part + 1} for the next part" if part < parts else "; this is the last part"
        chunk = (f"[part {part}/{parts} of section {section_id}]\n\n" + chunk +
                 f"\n\n[end of part {part}/{parts} of section {section_id}{more}]")
    return chunk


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
