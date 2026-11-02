"""Command line interface.

    shed-tools toc DOC [--max-depth N]          print the numbered table of contents
    shed-tools read DOC SECTION_ID              print a section (with subsections)
    shed-tools search DOC QUERY                 find sections mentioning QUERY
    shed-tools tree DOC [-o out.json]           dump the raw SHT (SHTRAG sht_skeleton format)
    shed-tools serve                            run the MCP server (stdio)
    shed-tools huridocs start|stop|status       manage the layout-analysis container
"""
import argparse
import json
import sys

from .document import BACKENDS, Document
from .toc import PAPER_PRESETS, TocOptions


def _add_doc_args(p):
    p.add_argument("doc", help="PDF, Markdown, HTML or DOCX file")
    p.add_argument("--backend", choices=BACKENDS, default="auto")
    p.add_argument("--fast", action=argparse.BooleanOptionalAction, default=True,
                   help="Huridocs fast models (default); --no-fast uses the VGT model the paper used")
    p.add_argument("--layout", help="precomputed Huridocs JSON for this PDF (skips the service)")
    p.add_argument("--include-list-items", action="store_true", help="list items become sections (contracts)")
    p.add_argument("--strip-numbering", action="store_true", help='drop "1.2", "Item 7." etc. from headings')
    p.add_argument("--preset", choices=sorted(PAPER_PRESETS), help="TOC options used for a paper dataset")
    p.add_argument("--no-cache", action="store_true")


def _load(a) -> Document:
    opts = PAPER_PRESETS[a.preset] if a.preset else TocOptions(a.include_list_items, a.strip_numbering)
    return Document.load(a.doc, backend=a.backend, fast=a.fast, layout=a.layout,
                         toc_options=opts, use_cache=not a.no_cache)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shed-tools", description="SHED: document TOCs for agents")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("toc", help="print the numbered table of contents")
    _add_doc_args(p)
    p.add_argument("--max-depth", type=int)

    p = sub.add_parser("read", help="print a section, including subsections")
    _add_doc_args(p)
    p.add_argument("section_id")
    p.add_argument("--own", action="store_true", help="only the text before the next heading")

    p = sub.add_parser("search", help="find sections mentioning a term")
    _add_doc_args(p)
    p.add_argument("query")
    p.add_argument("--regex", action="store_true")

    p = sub.add_parser("tree", help="dump the raw SHT as JSON")
    _add_doc_args(p)
    p.add_argument("-o", "--output")

    sub.add_parser("serve", help="run the MCP server over stdio")

    p = sub.add_parser("huridocs", help="manage the Huridocs layout-analysis container")
    p.add_argument("action", choices=["start", "stop", "status"])

    a = ap.parse_args(argv)

    if a.cmd == "serve":
        from .mcp_server import main as serve
        serve()
        return 0
    if a.cmd == "huridocs":
        from .layout import huridocs
        if a.action == "start":
            print(huridocs.ensure_service(auto_start=True))
        elif a.action == "stop":
            huridocs.stop_container()
        else:
            print(json.dumps(huridocs.status(), indent=2))
        return 0

    try:
        doc = _load(a)
        if a.cmd == "toc":
            print(doc.toc(max_depth=a.max_depth))
        elif a.cmd == "read":
            print(json.dumps(doc.read_section_own(a.section_id), indent=2, ensure_ascii=False)
                  if a.own else doc.read_section(a.section_id))
        elif a.cmd == "search":
            for h in doc.search(a.query, regex=a.regex):
                print(f"{h['section_id']} | {h['heading']} | {h['snippet']}")
        elif a.cmd == "tree":
            out = json.dumps(doc.tree, indent=4, ensure_ascii=False)
            if a.output:
                with open(a.output, "w") as f:
                    f.write(out)
            else:
                print(out)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
        print(f"shed-tools: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
