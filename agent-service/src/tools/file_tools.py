"""File manipulation tools for the multi-agent system."""

from typing import List, Dict, Optional, Annotated
from pathlib import Path
from langchain_core.tools import tool
from src.config.settings import settings


@tool
def create_outline(
    points: Annotated[List[str], "List of main points or sections."],
    file_name: Annotated[str, "File path to save the outline."],
) -> Annotated[str, "Path of the saved outline file."]:
    """Create and save an outline."""
    file_path = settings.WORKING_DIRECTORY / file_name
    
    try:
        with file_path.open("w", encoding="utf-8") as file:
            for i, point in enumerate(points, 1):
                file.write(f"{i}. {point}\n")
        return f"Outline saved to {file_name}"
    except Exception as e:
        return f"Error creating outline: {str(e)}"


@tool
def read_document(
    file_name: Annotated[str, "File path to read the document from."],
    start: Annotated[Optional[int], "The start line. Default is 0"] = None,
    end: Annotated[Optional[int], "The end line. Default is None"] = None,
) -> str:
    """Read the specified document."""
    file_path = settings.WORKING_DIRECTORY / file_name
    
    try:
        with file_path.open("r", encoding="utf-8") as file:
            lines = file.readlines()
        
        if start is None:
            start = 0
        
        return "".join(lines[start:end])
    except FileNotFoundError:
        return f"File {file_name} not found."
    except Exception as e:
        return f"Error reading document: {str(e)}"


@tool
def write_document(
    content: Annotated[str, "Text content to be written into the document."],
    file_name: Annotated[str, "File path to save the document."],
) -> Annotated[str, "Path of the saved document file."]:
    """Create and save a text document."""
    file_path = settings.WORKING_DIRECTORY / file_name
    
    try:
        with file_path.open("w", encoding="utf-8") as file:
            file.write(content)
        return f"Document saved to {file_name}"
    except Exception as e:
        return f"Error writing document: {str(e)}"


@tool
def edit_document(
    file_name: Annotated[str, "Path of the document to be edited."],
    inserts: Annotated[
        Dict[int, str],
        "Dictionary where key is the line number (1-indexed) and value is the text to insert."
    ],
) -> Annotated[str, "Path of the edited document file."]:
    """Edit a document by inserting text at specific line numbers."""
    file_path = settings.WORKING_DIRECTORY / file_name
    
    try:
        with file_path.open("r", encoding="utf-8") as file:
            lines = file.readlines()
        
        # Sort inserts by line number in reverse order to maintain line positions
        sorted_inserts = sorted(inserts.items(), reverse=True)
        
        for line_number, text in sorted_inserts:
            if 1 <= line_number <= len(lines) + 1:
                lines.insert(line_number - 1, text + "\n")
            else:
                return f"Error: Line number {line_number} is out of range."
        
        with file_path.open("w", encoding="utf-8") as file:
            file.writelines(lines)
        
        return f"Document edited and saved to {file_name}"
    except Exception as e:
        return f"Error editing document: {str(e)}"


@tool
def list_files() -> str:
    """List all files in the working directory."""
    try:
        files = [f.name for f in settings.WORKING_DIRECTORY.iterdir() if f.is_file()]
        if not files:
            return "No files found in the working directory."
        return "Files in working directory:\n" + "\n".join(f"- {file}" for file in files)
    except Exception as e:
        return f"Error listing files: {str(e)}"


# Export tools
__all__ = ["create_outline", "read_document", "write_document", "edit_document", "list_files"]