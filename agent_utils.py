# Updated imports for modern LangChain
from langchain.agents import initialize_agent, Tool
from langchain.agents.agent_types import AgentType
from langchain_openai import ChatOpenAI  # Updated import
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
import json

# Your existing imports
from chroma_utils import query_chroma
from pdf_utils import extract_text_from_pdf


class SearchInput(BaseModel):
    question: str = Field(description="The question to search for")
    doc_id: str = Field(description="The document ID to search in")


def search_chunks_tool(question: str, doc_id: str) -> str:
    result = query_chroma(question, doc_id=doc_id)
    return "\n".join(result["documents"][0])

def summarize_tool(context: str) -> str:
    return f"Summary: {context[:300]}..."


def get_agent():
    tools = [
        StructuredTool.from_function(
            func=search_chunks_tool,
            name="search_chunks",
            description="Search document chunks by providing question and doc_id",
            args_schema=SearchInput
        ),
        Tool.from_function(
            func=summarize_tool,
            name="summarize_context",
            description="Summarize a given piece of text"
        )
    ]

    llm = ChatOpenAI(model="gpt-4", temperature=0.3)  # Updated parameter name

    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.OPENAI_FUNCTIONS,
        verbose=True
    )
    return agent