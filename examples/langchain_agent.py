"""A LangChain agent that answers a question about a document by reading sections on demand.

    pip install shed-tools langchain langchain-anthropic
    export ANTHROPIC_API_KEY=...
    python examples/langchain_agent.py report.pdf "What was the 2023 revenue?"

This mirrors the agent used in the SHED paper: the agent sees the table of contents
and calls read_section for the parts it needs. The prompts are the ones the paper's
agent used; only the task description is made domain-neutral.
"""
import sys

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

from shed_tools import Document

path, question = sys.argv[1], sys.argv[2]
doc = Document.load(path)

TASK_PROMPT = """You are a helpful assistant for analyzing documents. Your task is to answer a query using only the information provided in the document.

INSTRUCTIONS:
- Your answer must contain no more than 3 sentences.
- If the query cannot be answered based on the provided document, respond with 'Unanswerable'.
- Use only the information in the document.
- Return only the exact answer to the query; do not include any additional text."""

TOC_PROMPT = """You are also given the document's table of contents (TOC).

TOC INSTRUCTIONS:
- Each line of TOC represents a single section in the document.
- The lines are listed in the document's reading order.
- Each line begins with a number prefix that indicates the section's hierarchy level. The prefix is separated from the section title by `|`.
- The section title itself may contain numbers. The hierarchy level is determined **only** by the number prefix, **not** by any numbers in the section title.

**Example:**

```
1 | Title
2 | 1 Section A
2.1 | 1.1 Subsection A1
2 | Section B
```

- `1 | Title` indicates that "Title" is the top-level section.
- `2 | 1 Section A` indicates that "1 Section A" is a second-level section under "Title".
- `2.1 | 1.1 Subsection A1` indicates that "1.1 Subsection A1" is a subsection under "1 Section A".
- `2 | Section B` indicates that "Section B" is another second-level section under "Title."
- Numbers inside the titles (e.g., "1 Section A" or "1.1 Subsection A1") are part of the section name and **do not affect the hierarchy**. The hierarchy is determined **only** by the number prefix before the the `|`.

You can use the TOC to understand the document's structure and help answer the query."""

AGENT_PROMPT = """Initially, you are only provided with:
- The query
- The table of contents of the document

You can use the tool `read_section(section_id)` to retrieve the content of a specific section in the document. The `section_id` corresponds to the number prefix in the TOC (the part before `|`).
Use the TOC to identify relevant sections, and call `read_section` **as needed** to retrieve their content. Then, answer the query following the instructions above.

RULES:
- Use tool calls to solve the task.
- Do not output any plain-text message until you are ready to provide the final answer.
- Any plain-text output will be treated as the final answer and will immediately terminate execution.
- Before the final answer, you may only produce tool calls.
- When you have obtained enough information, output a single plain-text answer with no additional text.
- Use tool calls **only when necessary**. If the query can be answered using the TOC alone, return the answer directly without calling any tools."""


READ_SECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "section_id": {"type": "string", "description": "The number prefix in the TOC (the part before `|`) that identifies the section to read. For example, if the TOC entry is `2.1 | 1.1 Subsection A1`, the `section_id` would be `2.1`."},
    },
    "required": ["section_id"],
}


@tool(args_schema=READ_SECTION_SCHEMA)
def read_section(section_id: str) -> str:
    """Given the `section_id`, return the content of the corresponding section in the document."""
    try:
        return doc.read_section(section_id).strip()
    except KeyError as e:  # show the error to the agent so it can try another id, as in the paper
        return f"Error: {e}"


agent = create_agent(
    model=init_chat_model("anthropic:claude-sonnet-5-5"),
    tools=[read_section],
    system_prompt=f"{TASK_PROMPT}\n\n{TOC_PROMPT}\n\n{AGENT_PROMPT}",
)
result = agent.invoke({"messages": [{
    "role": "user",
    "content": f"QUERY:\n{question}\n\nTABLE OF CONTENTS (TOC):\n{doc.toc()}",
}]})
print(result["messages"][-1].content)
