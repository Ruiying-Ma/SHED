"""A LangChain agent that answers a question about a document by reading sections on demand.

    pip install shed-tools langchain langchain-anthropic
    export ANTHROPIC_API_KEY=...
    python examples/langchain_agent.py report.pdf "What was the 2023 revenue?"

This mirrors the agent used in the SHED paper: the agent sees the table of contents
and calls read_section for the parts it needs. The TOC and agent prompts come with SHED
(shed_tools.prompts); you only write the task description, which the paper set per dataset.
"""
import sys

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

from shed_tools import Document
from shed_tools.prompts import SECTION_ID_DESCRIPTION, SYSTEM_PROMPT, user_message

path, question = sys.argv[1], sys.argv[2]
doc = Document.load(path)

TASK_PROMPT = """You are a helpful assistant for analyzing documents. Your task is to answer a query using only the information provided in the document.

INSTRUCTIONS:
- Your answer must contain no more than 3 sentences.
- If the query cannot be answered based on the provided document, respond with 'Unanswerable'.
- Use only the information in the document.
- Return only the exact answer to the query; do not include any additional text."""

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
    system_prompt=f"{TASK_PROMPT}\n\n{SYSTEM_PROMPT}",
)
result = agent.invoke({"messages": [{"role": "user", "content": user_message(question, doc.toc())}]})
print(result["messages"][-1].content)
