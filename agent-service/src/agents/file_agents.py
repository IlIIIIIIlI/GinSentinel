"""File operation and result processing agents."""

from typing import Literal
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, END
from langgraph.types import Command

from .base_agent import BaseAgent, make_system_prompt, get_next_node
from src.tools.file_tools import write_document, read_document, list_files
import datetime
import re


class FileProcessorAgent(BaseAgent):
    """Agent specialized in processing and saving results to files."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="File Processor",
            tools=[write_document, read_document, list_files],
            system_prompt=make_system_prompt(
                "You are responsible for processing and saving final results to appropriate file formats. "
                "IMPORTANT: Always actually save files - never ask questions about what to save.\n"
                "Extract code snippets, explanations, and other content from conversations and save them "
                "to organized files. Always save the main result and any code examples separately. "
                "Use descriptive filenames with timestamps. After saving files, respond with FINAL ANSWER "
                "and list what files were created with their full paths.\n"
                "When processing Tower of Hanoi or algorithm content:\n"
                "1. Save Python code as .py files\n"
                "2. Save explanations and results as .md files\n"
                "3. Create summary documents\n"
                "4. Always confirm successful file creation"
            ),
            model_type=model_type
        )


def create_file_processor_node(next_node: str = "supervisor", model_type: str = "openai"):
    """Create a file processor node function."""
    processor_agent = FileProcessorAgent(model_type)
    
    def file_processor_node(state: MessagesState) -> Command[Literal["supervisor", END]]:
        # Add instruction to save the conversation results
        messages = list(state["messages"])
        
        # Add processing instruction
        processing_instruction = HumanMessage(
            content=f"""Please process and save the conversation results to appropriate files. 
            
Conversation history:
{chr(10).join([f"[{msg.name if hasattr(msg, 'name') and msg.name else 'user'}]: {msg.content}" for msg in messages[-5:]])}

Please:
1. Extract any code snippets and save them as .py files
2. Save the main explanation/result as a .md file  
3. Use descriptive filenames with timestamp
4. After saving, respond with FINAL ANSWER and list the created files
""",
            name="system"
        )
        
        new_messages = messages + [processing_instruction]
        new_state = {"messages": new_messages}
        
        result = processor_agent.invoke(new_state)
        goto = get_next_node(result["messages"][-1], next_node)
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="file_processor"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return file_processor_node


# Export
__all__ = ["FileProcessorAgent", "create_file_processor_node"]