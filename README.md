<div align="center">

# SHED

[![arXiv](https://img.shields.io/badge/arXiv-2609.33322-b31b1b)](https://arxiv.org/abs/2609.33322)
[![Works with Claude Code, Codex and Antigravity](https://raw.githubusercontent.com/Ruiying-Ma/SHED/main/assets/works-with.svg)](#use-with-an-agent)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](#install)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](https://github.com/Ruiying-Ma/SHED/blob/main/LICENSE)

</div>

SHED (Semantic Hierarchy Extraction for Documents) is a non-LLM document retrieval tool for AI agents. It extracts the section hierarchy of a long document and serves the document by section, so an agent can retrieve exactly the parts it needs.

## Contents

- [How it works](#how-it-works)
  - [Example](#example)
  - [Supported formats](#supported-formats)
- [Install](#install)
- [Tools](#tools)
- [Use with an agent](#use-with-an-agent)
  - [Claude Code](#claude-code)
  - [Codex](#codex)
  - [Antigravity](#antigravity)
- [Use from the command line](#use-from-the-command-line)
- [Use from Python](#use-from-python)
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

SHED caches each index in `~/.cache/shed`, keyed by the file's content, so indexing the same file again is fast. Set `SHED_CACHE_DIR` to change the location, and set `SHED_HURIDOCS_URL` to use a Huridocs server that you run yourself.

## Tools

SHED provides four tools. The MCP server offers them to agents, and the command line and the Python API offer the same operations.

| Tool | What it does |
|---|---|
| `index_document(path)` | Builds the section tree and returns a `doc_id` and the numbered table of contents |
| `get_toc(doc_id, max_depth, section_id)` | Returns the table of contents, optionally only the top levels or only one section's part |
| `read_section(doc_id, section_id, part)` | Returns a section with its subsections, split into parts of about 20,000 characters when it is long |
| `list_documents()` | Lists the documents indexed in this session |

The details of each tool, with its options, are in [SKILL.md](https://github.com/Ruiying-Ma/SHED/blob/main/plugin/skills/shed/SKILL.md). It is the guide that agents read, both through the Claude Code plugin and through the MCP server.

## Use with an agent

Add the marketplace and install the plugin. The plugin includes the MCP server and a skill that tells the agent how to read documents section by section.

### Claude Code
To install, log in Claude Code and run the following commands inside the session:
```
$ claude
/plugin marketplace add Ruiying-Ma/SHED
/plugin install shed@shed
```

To uninstall (inside your Claude Code session):

```
/plugin uninstall shed@shed
/plugin marketplace remove shed
```

### Codex

Run in CLI:

```bash
$ codex plugin marketplace add Ruiying-Ma/SHED
$ codex plugin add shed@shed
```

To uninstall (in CLI):

```bash
$ codex plugin remove shed@shed
$ codex plugin marketplace remove shed
```

To add only the MCP server, without the skill, run `codex mcp add shed -- uvx shed-tools serve`, and remove it with `codex mcp remove shed`.

### Antigravity

Run in CLI:

```bash
$ agy plugin install https://github.com/Ruiying-Ma/SHED
```

To uninstall (in CLI):

```bash
$ agy plugin uninstall shed
```


## Use from the command line

```bash
shed-tools toc report.pdf                 # numbered table of contents
shed-tools toc report.pdf --max-depth 2
shed-tools toc report.pdf --section 1.2   # section 1.2 and its subsections
shed-tools read report.pdf 2.1            # section 2.1 with its subsections
shed-tools tree report.pdf -o tree.json   # the raw section tree
```

The indexing options of `index_document` are available as `--backend`, `--no-fast`, `--include-list-items` and `--strip-numbering`.

## Use from Python

```python
from shed_tools import Document, TocOptions

doc = Document.load("report.pdf")          # index_document
print(doc.toc())                           # get_toc
print(doc.toc(max_depth=2))
print(doc.toc(section_id="1.2"))
print(doc.read_section("1.3"))             # read_section (the whole section, not split into parts)

contract = Document.load("contract.pdf", toc_options=TocOptions(include_list_items=True))
```

`Document.load` takes the same options as `index_document`: `backend`, `fast`, and `toc_options` for `include_list_items` and `strip_numbering`.

To use SHED in your own agent framework, give the agent the table of contents and a tool that calls `doc.read_section`. The [examples](https://github.com/Ruiying-Ma/SHED/tree/main/examples) folder has a LangChain agent that does this with the prompts of the paper's agent.

## Citation

Our paper [Robust Hierarchical Structures for Agentic Document Analysis](https://arxiv.org/abs/2609.33322) describes the method and reports its analysis and experimental results. If you use SHED or results from the paper, please cite it.

```bibtex
@article{ma2026robust,
  title={Robust Hierarchical Structures for Agentic Document Analysis},
  author={Ma, Ruiying and Lin, Yiming and Parameswaran, Aditya G},
  journal={arXiv preprint arXiv:2609.33322},
  year={2026}
}
```

The paper's data and results are available as [`shed_data.zip`](https://github.com/Ruiying-Ma/SHED/releases/download/data-v1/shed_data.zip) (714 MB) on the [data-v1 release](https://github.com/Ruiying-Ma/SHED/releases/tag/data-v1). It covers seven QA datasets (Civic, Contracts, Finance, Papers, CFR, ETSI and FERC), with the PDFs, SHED's table of contents for each PDF, the questions and ground-truth answers, and every method's answers and scores. Its `README.md` describes each file.

## License

SHED is released under the MIT License. The Huridocs layout service that SHED runs in Docker is a separate project under the Apache 2.0 License.
