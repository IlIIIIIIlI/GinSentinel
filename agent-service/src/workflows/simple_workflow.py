"""Simple multi-agent workflow with researcher and chart generator."""

from langgraph.graph import StateGraph, MessagesState, START

# Add the src directory to the path to enable imports
import sys
import os
from pathlib import Path

# Get the src directory (parent of workflows directory)
src_dir = str(Path(__file__).parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from src.agents.research_agents import create_research_node
from src.agents.chart_agents import create_chart_node
from src.config.settings import settings


def create_simple_workflow(model_type: str = "openai"):
    """Create a simple workflow with researcher and chart generator.
    
    This implements the pattern from the second document where a researcher
    and chart generator collaborate directly.
    
    Args:
        model_type: Type of LLM to use
        
    Returns:
        Compiled workflow graph
    """
    # Create the workflow
    workflow = StateGraph(MessagesState)
    
    # Create agent nodes
    research_node = create_research_node("chart_generator", model_type)
    chart_node = create_chart_node("researcher", model_type)
    
    # Add nodes to the graph
    workflow.add_node("researcher", research_node)
    workflow.add_node("chart_generator", chart_node)
    
    # Set entry point
    workflow.add_edge(START, "researcher")
    
    # Compile the workflow
    return workflow.compile()


def run_simple_workflow(user_request: str, model_type: str = "openai"):
    """Run the simple workflow with a user request.
    
    Args:
        user_request: The user's request
        model_type: Type of LLM to use
        
    Returns:
        Generator yielding workflow states
    """
    graph = create_simple_workflow(model_type)
    
    return graph.stream(
        {"messages": [("user", user_request)]},
        {"recursion_limit": settings.MAX_RECURSION_LIMIT},
    )


if __name__ == "__main__":
    # Example usage
    user_query = "First, get the UK's GDP over the past 5 years, then make a line chart of it. Once you make the chart, finish."
    
    print("Starting simple workflow...")
    for step in run_simple_workflow(user_query):
        print(step)
        print("---")