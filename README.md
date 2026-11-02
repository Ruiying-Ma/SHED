# SHED

SHED (Semantic Hierarchy Extraction for Documents) is a document retrieval tool for AI agents. It extracts the section hierarchy of a long document and serves the document by section, so an agent can retrieve exactly the parts it needs.

## Contents

- [How it works](#how-it-works)
- [Install](#install)
- [Use with an agent](#use-with-an-agent) (Claude Code, other MCP clients)
- [Use from the command line](#use-from-the-command-line)
- [Use from Python](#use-from-python)
- [Options](#options)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation](#citation)

## How it works

SHED has two steps.

1. **Indexing (offline).** SHED builds the document's section tree and a numbered table of contents, e.g. `2.1 | Methods`. Indexing runs locally with no LLM calls, and the result is cached.
2. **Retrieval (online).** SHED serves three operations on an indexed document.

| Operation | Returns |
|---|---|
| `get_toc` | The numbered table of contents |
| `read_section(section_id)` | The text of a section, including its subsections |
| `search_sections(query)` | The sections whose heading or text contains the query |

SHED finds headings differently for each format.

| Format | How headings are found |
|---|---|
| PDF without bookmarks | The [Huridocs](https://github.com/huridocs/pdf-document-layout-analysis) layout model (Docker) finds header boxes, and SHED groups them into levels by visual pattern |
| PDF with bookmarks | From the bookmarks |
| Markdown, HTML, DOCX | From the heading tags or styles |

## Install

SHED needs Python 3.10 or later. Install it with pip, or run it with uv without installing it.

```bash
pip install shed-tools
uvx shed-tools --help
```

For DOCX files, install the optional extra with `pip install "shed-tools[docx]"`.

PDFs without bookmarks also need [Docker](https://docs.docker.com/get-docker/), because the Huridocs layout model runs in a container. SHED starts the container for you the first time you index such a PDF, and the first start downloads about 6.5 GB. You can also manage the container yourself.

```bash
shed-tools huridocs start     # start the layout service on port 5060
shed-tools huridocs status
shed-tools huridocs stop
```

## Use with an agent

### Claude Code

Add the marketplace and install the plugin. The plugin includes the MCP server and a skill that tells Claude how to read documents section by section.

```
/plugin marketplace add ucbepic/shed
/plugin install shed@shed
```

### Other MCP clients

Add the server to your client's MCP configuration, e.g. in Claude Desktop, Cursor or VS Code.

```json
{
  "mcpServers": {
    "shed": {
      "command": "uvx",
      "args": ["shed-tools", "serve"]
    }
  }
}
```

For Codex, add the same server to `~/.codex/config.toml`.

```toml
[mcp_servers.shed]
command = "uvx"
args = ["shed-tools", "serve"]
```

The server provides these tools.

| Tool | What it does |
|---|---|
| `index_document(path)` | Builds the section tree and returns a `doc_id` and the numbered table of contents |
| `get_toc(doc_id, max_depth)` | Returns the table of contents, optionally only the top levels |
| `read_section(doc_id, section_id, page)` | Returns a section with its subsections, split into pages when it is long |
| `search_sections(doc_id, query)` | Lists the sections whose heading or text contains the query |
| `list_documents()` | Lists the documents indexed in this session |

## Use from the command line

```bash
shed-tools toc report.pdf                 # numbered table of contents
shed-tools toc report.pdf --max-depth 2
shed-tools read report.pdf 2.1            # section 2.1 with its subsections
shed-tools search report.pdf "revenue"    # sections that mention "revenue"
shed-tools tree report.pdf -o tree.json   # the raw section tree
```

## Use from Python

```python
from shed_tools import Document

doc = Document.load("report.pdf")
print(doc.toc())
print(doc.read_section("2.1"))
for hit in doc.search("revenue"):
    print(hit["section_id"], hit["heading"], hit["snippet"])
```

To use SHED in your own agent framework, give the agent a tool that calls `doc.read_section`. The [examples](examples/) folder has a LangChain agent that does this.

## Options

| Option | Default | Effect |
|---|---|---|
| `backend` | `auto` | One of `huridocs`, `outline` (PDF bookmarks), `markdown`, `html` or `docx`. With `auto`, SHED picks the backend from the file type. For a PDF, it uses Huridocs when the service is running, the PDF's bookmarks when it has them, and otherwise it starts Huridocs. |
| `fast` | on | Uses the Huridocs LightGBM models, which are much quicker on a CPU. Turn it off (`--no-fast` on the command line, `fast=False` in Python) to use the VGT model, which the paper used. The two models can find different headers. |
| `include_list_items` | off | Makes numbered list items, e.g. contract clauses, into sections. |
| `strip_numbering` | off | Removes the document's own numbering, e.g. "Item 7." or "1.2", from headings. |

Text that comes before the first heading, such as a title page or an abstract, is available as section `0`.

SHED caches each index in `~/.cache/shed`, keyed by the file's content, so indexing the same file again is fast. Set `SHED_CACHE_DIR` to change the location, and set `SHED_HURIDOCS_URL` to use a Huridocs server that you run yourself.

## Reproducing the paper

SHED is the official implementation of the paper [Robust Hierarchical Structures for Agentic Document Analysis](https://arxiv.org/abs/2609.33322) (Ma, Lin, Parameswaran, 2026). In the paper, agents that used SHED's tables of contents were 3% to 23% more accurate than baseline agents, and they cost up to 10x less.

The `huridocs` backend with `fast` turned off reproduces the trees used in the paper, because the paper used the Huridocs VGT model. The regression test in `tests/regression.py` rebuilds paper documents from their stored Huridocs output, and it compares the result with the paper's stored trees and tables of contents. On a sample of 60 documents from the four paper datasets, every table of contents and every section text matched. Fifty trees matched exactly, and the other ten differed in one of two known ways.

- Eight trees were built in 2024 by an earlier version of the text chunker, which dropped "sentences" that contained only punctuation. With that chunker, they match exactly.
- Two trees record a slightly different font color, because an older PyMuPDF release reported colors differently. Their structure is the same.

To run the test, point it at the paper's data folder.

```bash
SHED_REGRESSION_DATA=/path/to/SHTRAG/data python tests/regression.py --per-dataset 15
```

## Citation

```bibtex
@article{ma2026shed,
  title   = {Robust Hierarchical Structures for Agentic Document Analysis},
  author  = {Ma, Ruiying and Lin, Yiming and Parameswaran, Aditya G.},
  journal = {arXiv preprint arXiv:2609.33322},
  year    = {2026}
}
```

## License

SHED is released under the MIT License. The Huridocs layout service that SHED runs in Docker is a separate project under the Apache 2.0 License.
