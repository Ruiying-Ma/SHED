<div align="center">

# SHED

[![arXiv](https://img.shields.io/badge/arXiv-2609.33322-b31b1b)](https://arxiv.org/abs/2609.33322)
[![Works with](https://img.shields.io/badge/Works%20with-Claude%20Code%2C%20Cursor%2C%20Codex-blue)](#use-with-an-agent)
[![MCP server](https://img.shields.io/badge/MCP-server-orange)](#other-mcp-clients)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](#install)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](https://github.com/Ruiying-Ma/SHED/blob/main/LICENSE)

</div>

SHED (Semantic Hierarchy Extraction for Documents) is a non-LLM document retrieval tool for AI agents. It extracts the section hierarchy of a long document and serves the document by section, so an agent can retrieve exactly the parts it needs.

## Contents

- [How it works](#how-it-works)
  - [Example](#example)
  - [Supported formats](#supported-formats)
- [Install](#install)
- [Use with an agent](#use-with-an-agent)
  - [Claude Code](#claude-code)
  - [Other MCP clients](#other-mcp-clients)
- [Use from the command line](#use-from-the-command-line)
- [Use from Python](#use-from-python)
- [Options](#options)
- [Citation](#citation)
- [License](#license)

## How it works

SHED has two steps.

1. **Indexing (offline).** SHED builds the document's section tree and a numbered table of contents, e.g. `2.1 | Methods`. Indexing runs locally with no LLM calls, and the result is cached.
2. **Retrieval (online).** SHED serves two operations on an indexed document.

| Operation | Returns |
|---|---|
| `get_toc` | The numbered table of contents |
| `read_section(section_id)` | The text of a section, including its subsections |

### Example

[`examples/report.pdf`](https://github.com/Ruiying-Ma/SHED/blob/main/examples/report.pdf) is a one-page report. SHED infers the hierarchy from the heading styles.

<img src="https://raw.githubusercontent.com/Ruiying-Ma/SHED/main/examples/report.png" alt="The example report" width="420">

`get_toc` returns the numbered table of contents. The number before `|` is the section id added by SHED.

```
1 | Water Main Replacement Plan
1.1 | Introduction
1.2 | Condition Survey
1.2.1 | Data Collection
1.2.2 | Risk Model
1.3 | Findings
1.3.1 | Cost
1.3.2 | Highest-Risk Pipes
1.4 | Recommendations
```

`read_section("1.3")` returns the Findings section with its subsections.

```
Findings
Cost
Replacing all segments rated 4 or 5 costs an estimated 86 million dollars, or about 8.6 million dollars per year over ten years.
Highest-Risk Pipes
Cast iron mains installed before 1960 account for 71 percent of the leaks recorded since 2015, although they make up only 23 percent of the network.
```

### Supported formats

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
/plugin marketplace add Ruiying-Ma/SHED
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
| `get_toc(doc_id, max_depth, section_id)` | Returns the table of contents, optionally only the top levels or only one section's part |
| `read_section(doc_id, section_id, part)` | Returns a section with its subsections, split into parts of about 20,000 characters when it is long |
| `list_documents()` | Lists the documents indexed in this session |

## Use from the command line

```bash
shed-tools toc report.pdf                 # numbered table of contents
shed-tools toc report.pdf --max-depth 2
shed-tools toc report.pdf --section 1.2   # section 1.2 and its subsections
shed-tools read report.pdf 2.1            # section 2.1 with its subsections
shed-tools tree report.pdf -o tree.json   # the raw section tree
```

## Use from Python

```python
from shed_tools import Document

doc = Document.load("report.pdf")
print(doc.toc())
print(doc.read_section("2.1"))
```

To use SHED in your own agent framework, give the agent a tool that calls `doc.read_section`, and use the prompts of the paper's agent, which come with SHED:

```python
from shed_tools.prompts import SYSTEM_PROMPT, SECTION_ID_DESCRIPTION, user_message

system_prompt = "Answer the query using only the information in the document.\n\n" + SYSTEM_PROMPT
first_message = user_message("What was the 2023 revenue?", doc.toc())
# describe your read_section tool's section_id argument with SECTION_ID_DESCRIPTION
```

The MCP server and the Claude Code skill already include these prompts. The [examples](https://github.com/Ruiying-Ma/SHED/tree/main/examples) folder has a LangChain agent that uses them.

## Options

| Option | Default | Effect |
|---|---|---|
| `backend` | `auto` | One of `huridocs`, `outline` (PDF bookmarks), `markdown`, `html` or `docx`. With `auto`, SHED picks the backend from the file type. For a PDF, it uses Huridocs when the service is running, the PDF's bookmarks when it has them, and otherwise it starts Huridocs. |
| `fast` | on | Uses the Huridocs LightGBM models, which are much quicker on a CPU. Turn it off (`--no-fast` on the command line, `fast=False` in Python) to use the VGT model, which the paper used. The two models can find different headers. |
| `include_list_items` | off | Makes numbered list items, e.g. contract clauses, into sections. |
| `strip_numbering` | off | Removes the document's own numbering, e.g. "Item 7." or "1.2", from headings. |

Text that comes before the first heading, such as a title page or an abstract, is available as section `0`.

SHED caches each index in `~/.cache/shed`, keyed by the file's content, so indexing the same file again is fast. Set `SHED_CACHE_DIR` to change the location, and set `SHED_HURIDOCS_URL` to use a Huridocs server that you run yourself.

## Citation

SHED implements the paper [Robust Hierarchical Structures for Agentic Document Analysis](https://arxiv.org/abs/2609.33322).

```bibtex
@article{ma2026robust,
  title={Robust Hierarchical Structures for Agentic Document Analysis},
  author={Ma, Ruiying and Lin, Yiming and Parameswaran, Aditya G},
  journal={arXiv preprint arXiv:2609.33322},
  year={2026}
}
```

## License

SHED is released under the MIT License. The Huridocs layout service that SHED runs in Docker is a separate project under the Apache 2.0 License.
