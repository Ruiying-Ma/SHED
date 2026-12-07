"""Prompts for an agent that reads a document through SHED's table of contents.

These are the prompts of the agent in the SHED paper (arXiv:2609.33322). The MCP server and the
Claude Code skill use them, so an agent gets them without any setup. To build your own agent,
use SYSTEM_PROMPT as (part of) the system prompt, put the TOC from `Document.toc()` in the user
message after the query, and describe the `section_id` argument of your read_section tool with
SECTION_ID_DESCRIPTION:

    from shed_tools.prompts import SYSTEM_PROMPT, SECTION_ID_DESCRIPTION, user_message

Add your own task instructions (answer format, domain hints) before SYSTEM_PROMPT; the paper's
agent used a short task description such as "Answer the query using only the information
provided in the document."
"""

TOC_INSTRUCTIONS = """TOC INSTRUCTIONS:
- Each line of TOC represents a single section in the document.
- The lines are listed in the document's reading order.
- Each line begins with a number prefix that indicates the section's hierarchy level. The prefix is separated from the section title by `|`.
- The section title itself may contain numbers. The hierarchy level is determined **only** by the number prefix, **not** by any numbers in the section title.
- Section `0`, when present, holds the text that comes before the first heading, such as a title page, an abstract or a contract preamble.

**Example:**

```
1 | Title
1.1 | 1 Section A
1.1.1 | 1.1 Subsection A1
1.2 | Section B
```

- `1 | Title` indicates that "Title" is the top-level section.
- `1.1 | 1 Section A` indicates that "1 Section A" is a second-level section under "Title".
- `1.1.1 | 1.1 Subsection A1` indicates that "1.1 Subsection A1" is a subsection under "1 Section A".
- `1.2 | Section B` indicates that "Section B" is another second-level section under "Title".
- Numbers inside the titles (e.g., "1 Section A" or "1.1 Subsection A1") are part of the section name and **do not affect the hierarchy**. The hierarchy is determined **only** by the number prefix before the `|`.

You can use the TOC to understand the document's structure and help answer the query."""

TOC_PROMPT = "You are also given the document's table of contents (TOC).\n\n" + TOC_INSTRUCTIONS

AGENT_PROMPT = """Initially, you are only provided with:
- The query
- The table of contents of the document

You can use the tool `read_section(section_id)` to retrieve the content of a specific section in the document. The `section_id` corresponds to the number prefix in the TOC (the part before `|`).
Use the TOC to identify relevant sections, and call `read_section` **as needed** to retrieve their content. Then, answer the query following the instructions above."""

SYSTEM_PROMPT = TOC_PROMPT + "\n\n" + AGENT_PROMPT

SECTION_ID_DESCRIPTION = (
    "The number prefix in the TOC (the part before `|`) that identifies the section to read. "
    "For example, if the TOC entry is `1.1.1 | 1.1 Subsection A1`, the `section_id` would be `1.1.1`."
)

# The MCP server's version: there the agent gets the TOC by calling index_document, and
# read_section also takes the doc_id that index_document returns.
MCP_AGENT_PROMPT = """Call `index_document(path)` to get the document's table of contents (TOC) and its `doc_id`.

You can use the tool `read_section(doc_id, section_id)` to retrieve the content of a specific section in the document. The `section_id` corresponds to the number prefix in the TOC (the part before `|`).
Use the TOC to identify relevant sections, and call `read_section` **as needed** to retrieve their content. Then, answer the query."""

MCP_INSTRUCTIONS = (
    "SHED gives you a document's table of contents (TOC) so you can read only the sections you "
    "need instead of the whole document.\n\n" + MCP_AGENT_PROMPT + "\n\n" + TOC_INSTRUCTIONS
)


def user_message(query: str, toc: str) -> str:
    """The first user message of the paper's agent: the query, then the TOC."""
    return f"QUERY:\n{query.strip()}\n\nTABLE OF CONTENTS (TOC):\n{toc.strip()}"
