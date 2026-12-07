"""MCP server: lets any MCP client (Claude Code, Claude Desktop, Cursor, Codex, ...) navigate
documents by their table of contents.

    shed-tools serve            # stdio transport

Tools: index_document, get_toc, read_section, list_documents.
"""
import functools
import json
import os
from typing import Annotated, Dict, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from . import __version__
from .prompts import MCP_INSTRUCTIONS, arg_description, tool_description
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


@mcp.tool(description=tool_description("index_document"))
@_agent_errors
def index_document(
    path: Annotated[str, Field(description=arg_description("index_document", "path"))],
    backend: Annotated[str, Field(description=arg_description("index_document", "backend"))] = "auto",
    fast: Annotated[bool, Field(description=arg_description("index_document", "fast"))] = True,
    include_list_items: Annotated[bool, Field(description=arg_description("index_document", "include_list_items"))] = False,
    strip_numbering: Annotated[bool, Field(description=arg_description("index_document", "strip_numbering"))] = False,
) -> str:
    key = _doc_id(path)
    doc = _load(key, backend, fast, include_list_items, strip_numbering)
    s = doc.summary()
    header = (f"doc_id: {key}\nbackend: {s['backend']}  sections: {s['num_sections']}  "
              f"max depth: {s['max_depth']}\n\nTABLE OF CONTENTS (TOC):\n")
    toc = doc.toc()
    if not toc:
        toc = "(the document is empty)"
    return header + toc


@mcp.tool(description=tool_description("get_toc"))
@_agent_errors
def get_toc(
    doc_id: Annotated[str, Field(description=arg_description("get_toc", "doc_id"))],
    max_depth: Annotated[Optional[int], Field(description=arg_description("get_toc", "max_depth"))] = None,
    section_id: Annotated[Optional[str], Field(description=arg_description("get_toc", "section_id"))] = None,
) -> str:
    return _get(doc_id).toc(max_depth=max_depth, section_id=section_id)


@mcp.tool(description=tool_description("read_section"))
@_agent_errors
def read_section(
    doc_id: Annotated[str, Field(description=arg_description("read_section", "doc_id"))],
    section_id: Annotated[str, Field(description=arg_description("read_section", "section_id"))],
    part: Annotated[int, Field(description=arg_description("read_section", "part"))] = 1,
) -> str:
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


@mcp.tool(description=tool_description("list_documents"))
def list_documents() -> str:
    if not _docs:
        return "No documents indexed yet. Call index_document(path)."
    return "\n".join(f"{k}  ({d.summary()['num_sections']} sections, {d.backend})" for k, d in _docs.items())


def main():
    mcp.run()


if __name__ == "__main__":
    main()
