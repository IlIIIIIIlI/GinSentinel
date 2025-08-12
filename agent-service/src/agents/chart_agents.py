"""Chart generation agents."""

from typing import Literal
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, END
from langgraph.types import Command

from .base_agent import BaseAgent, make_system_prompt, get_next_node
from src.tools.chart_tools import python_repl_tool, create_chart, create_mermaid_diagram, create_algorithm_visualization
from src.tools.file_tools import read_document


class ChartGeneratorAgent(BaseAgent):
    """Agent specialized in chart generation."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="Chart Generator",
            tools=[python_repl_tool, create_chart, create_mermaid_diagram, create_algorithm_visualization, read_document],
            system_prompt=make_system_prompt(
                "You are an expert in creating visualizations and charts. You have access to:\n"
                "- create_chart: For matplotlib charts (line, bar, pie, scatter, histogram, box plots)\n"
                "- create_mermaid_diagram: For flowcharts, sequence diagrams, gantt charts\n" 
                "- create_algorithm_visualization: For algorithm step-by-step visualizations\n"
                "- python_repl_tool: For custom Python code execution\n\n"
                "IMPORTANT: Always create actual visualizations immediately. Never ask follow-up questions.\n"
                "When asked to create charts for algorithms like Tower of Hanoi:\n"
                "1. Use create_algorithm_visualization for algorithm-specific visualizations\n"
                "2. Use create_mermaid_diagram for flowcharts and process diagrams\n"
                "3. Use create_chart for data visualizations\n\n"
                "All visualizations are automatically saved to the workspace directory. Always provide clear titles and labels.\n"
                "After creating visualizations, always end with 'FINAL ANSWER' and summarize what was created."
            ),
            model_type=model_type
        )


class DataVisualizationAgent(BaseAgent):
    """Advanced agent for data visualization and analysis."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="Data Visualizer",
            tools=[python_repl_tool, read_document],
            system_prompt=make_system_prompt(
                "You are a data visualization expert. Create sophisticated charts, graphs, "
                "and data analysis using Python libraries like matplotlib, plotly, and seaborn. "
                "Provide insights and interpretations of the data."
            ),
            model_type=model_type
        )


def create_chart_node(next_node: str = "researcher", model_type: str = "openai"):
    """Create a chart generation node function."""
    chart_agent = ChartGeneratorAgent(model_type)
    
    def chart_node(state: MessagesState) -> Command[Literal["researcher", "supervisor", END]]:
        result = chart_agent.invoke(state)
        goto = get_next_node(result["messages"][-1], next_node)
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="chart_generator"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return chart_node


def create_chart_generating_node(model_type: str = "openai"):
    """Create a chart generating node for hierarchical workflow."""
    chart_agent = ChartGeneratorAgent(model_type)
    
    def chart_generating_node(state: MessagesState) -> Command[Literal["supervisor", END]]:
        result = chart_agent.invoke(state)
        goto = get_next_node(result["messages"][-1], "supervisor")
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="chart_generator"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return chart_generating_node