"""Base agent class and utilities for the multi-agent system."""

from typing import List, Literal, Any, Dict
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.graph import MessagesState, END
from langgraph.types import Command
from src.config.settings import settings


def get_llm(model_type: str = "openai"):
    """Get the appropriate LLM based on model type."""
    if model_type == "openai":
        return ChatOpenAI(model=settings.DEFAULT_LLM_MODEL)
    elif model_type == "anthropic":
        return ChatAnthropic(model=settings.ANTHROPIC_MODEL)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def make_system_prompt(suffix: str) -> str:
    """Create a system prompt for an agent with a specific suffix."""
    return settings.BASE_SYSTEM_PROMPT + f"\n{suffix}"


def get_next_node(last_message: BaseMessage, goto: str):
    """Determine the next node based on the last message content."""
    if "FINAL ANSWER" in last_message.content:
        # Any agent decided the work is done
        return END
    return goto


class BaseAgent:
    """Base class for all agents."""
    
    def __init__(
        self,
        name: str,
        tools: List[Any],
        system_prompt: str,
        model_type: str = "openai"
    ):
        self.name = name
        self.tools = tools
        self.system_prompt = system_prompt
        self.llm = get_llm(model_type)
        self.agent = create_react_agent(
            self.llm,
            tools=self.tools,
            prompt=self.system_prompt
        )
    
    def create_node_function(self, next_nodes: List[str]):
        """Create a node function for this agent."""
        def node_function(state: MessagesState) -> Command:
            result = self.agent.invoke(state)
            
            # Determine next node
            if len(next_nodes) == 1:
                goto = get_next_node(result["messages"][-1], next_nodes[0])
            else:
                # If multiple next nodes, default to the first one or END
                goto = get_next_node(result["messages"][-1], next_nodes[0])
            
            # Wrap in a human message
            result["messages"][-1] = HumanMessage(
                content=result["messages"][-1].content,
                name=self.name.lower().replace(" ", "_")
            )
            
            return Command(
                update={"messages": result["messages"]},
                goto=goto,
            )
        
        return node_function
    
    def invoke(self, state: MessagesState) -> Dict[str, Any]:
        """Invoke the agent directly."""
        return self.agent.invoke(state)