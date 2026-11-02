"""A LangChain agent that answers a question about a document by reading sections on demand.

    pip install shed-tools langchain langchain-anthropic
    export ANTHROPIC_API_KEY=...
    python examples/langchain_agent.py report.pdf "What was the 2023 revenue?"

This mirrors the agent used in the SHED paper: the agent sees the table of contents
and calls read_section for the parts it needs.
"""
import sys

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

from shed_tools import Document

path, question = sys.argv[1], sys.argv[2]
doc = Document.load(path)


@tool
def read_section(section_id: str) -> str:
    """Return the heading and text of a section (with its subsections). `section_id` is the
    number before "|" in the table of contents, e.g. "2.1"."""
    return doc.read_section(section_id)


@tool
def search_sections(query: str) -> str:
    """List the sections whose heading or text contains `query`."""
    hits = doc.search(query)
    return "\n".join(f"{h['section_id']} | {h['heading']} | {h['snippet']}" for h in hits) or "No matches."


agent = create_agent(
    model=init_chat_model("anthropic:claude-sonnet-5-5"),
    tools=[read_section, search_sections],
    system_prompt=(
        "Answer the question about the document. You are given its table of contents. "
        "Call read_section only for sections that can contain the answer, and answer from the "
        "table of contents alone when you can. Cite the section ids you used."
    ),
)
result = agent.invoke({"messages": [{
    "role": "user",
    "content": f"QUESTION:\n{question}\n\nTABLE OF CONTENTS:\n{doc.toc()}",
}]})
print(result["messages"][-1].content)
