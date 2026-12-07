"""A LangChain agent that answers a question about a document by reading sections on demand.

    pip install shed-tools langchain langchain-anthropic
    export ANTHROPIC_API_KEY=...
    python examples/langchain_agent.py report.pdf "What was the 2023 revenue?"

This mirrors the agent used in the SHED paper: the agent sees the table of contents
and calls read_section for the parts it needs. The prompts are the paper agent's; the
TOC instructions and the section_id description are the ones SHED's MCP server uses.
"""
import sys

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

from shed_tools import Document
from shed_tools.prompts import SECTION_ID_DESCRIPTION, TOC_INSTRUCTIONS

path, question = sys.argv[1], sys.argv[2]
doc = Document.load(path)

TASK_PROMPT = """You are a helpful assistant for analyzing documents. Your task is to answer a query using only the information provided in the document.

INSTRUCTIONS:
- Your answer must contain no more than 3 sentences.
- If the query cannot be answered based on the provided document, respond with 'Unanswerable'.
- Use only the information in the document.
- Return only the exact answer to the query; do not include any additional text."""

AGENT_PROMPT = """Initially, you are only provided with:
- The query
- The table of contents (TOC) of the document

You can use the tool `read_section(section_id)` to retrieve the content of a specific section in the document. The `section_id` corresponds to the number prefix in the TOC (the part before `|`).
Use the TOC to identify relevant sections, and call `read_section` **as needed** to retrieve their content. Then, answer the query following the instructions above."""

READ_SECTION_SCHEMA = {
    "type": "object",
    "properties": {"section_id": {"type": "string", "description": SECTION_ID_DESCRIPTION}},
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
    system_prompt=f"{TASK_PROMPT}\n\nTOC INSTRUCTIONS:\n{TOC_INSTRUCTIONS}\n\n{AGENT_PROMPT}",
)
result = agent.invoke({"messages": [{
    "role": "user",
    "content": f"QUERY:\n{question}\n\nTABLE OF CONTENTS (TOC):\n{doc.toc()}",
}]})
print(result["messages"][-1].content)
