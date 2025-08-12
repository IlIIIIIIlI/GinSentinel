"""Writing and document creation agents."""

from typing import Literal
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, END
from langgraph.types import Command

from .base_agent import BaseAgent, make_system_prompt, get_next_node
from src.tools.file_tools import write_document, edit_document, read_document, create_outline


class DocumentWriterAgent(BaseAgent):
    """Agent specialized in document writing."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="Document Writer",
            tools=[write_document, edit_document, read_document],
            system_prompt=make_system_prompt(
                "You can read, write and edit documents based on note-taker's outlines. "
                "Create well-structured, professional documents. Don't ask follow-up questions."
            ),
            model_type=model_type
        )


class NoteTakingAgent(BaseAgent):
    """Agent specialized in note-taking and outlining."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="Note Taker",
            tools=[create_outline, read_document],
            system_prompt=make_system_prompt(
                "You can read documents and create outlines for the document writer. "
                "Create clear, logical outlines that help structure information effectively. "
                "Don't ask follow-up questions."
            ),
            model_type=model_type
        )


def create_doc_writing_node(model_type: str = "openai"):
    """Create a document writing node function."""
    doc_agent = DocumentWriterAgent(model_type)
    
    def doc_writing_node(state: MessagesState) -> Command[Literal["supervisor", END]]:
        result = doc_agent.invoke(state)
        goto = get_next_node(result["messages"][-1], "supervisor")
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="doc_writer"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return doc_writing_node


def create_note_taking_node(model_type: str = "openai"):
    """Create a note-taking node function."""
    note_agent = NoteTakingAgent(model_type)
    
    def note_taking_node(state: MessagesState) -> Command[Literal["supervisor", END]]:
        result = note_agent.invoke(state)
        goto = get_next_node(result["messages"][-1], "supervisor")
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="note_taker"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return note_taking_node