"""Research agents for search and web scraping."""

from typing import Literal
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, END
from langgraph.types import Command

from .base_agent import BaseAgent, make_system_prompt, get_next_node, get_llm
from src.tools.search_tools import tavily_tool, scrape_webpages


class SearchAgent(BaseAgent):
    """Agent specialized in web search."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="Search Agent",
            tools=[tavily_tool],
            system_prompt=make_system_prompt(
                "You can only do research using web search. You are working with other agents "
                "who can help with web scraping and analysis. Focus on finding relevant information."
            ),
            model_type=model_type
        )


class WebScrapingAgent(BaseAgent):
    """Agent specialized in web scraping."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="Web Scraping Agent",
            tools=[scrape_webpages],
            system_prompt=make_system_prompt(
                "You can scrape web pages for detailed information. You work with search agents "
                "who provide you with URLs to scrape. Extract and summarize relevant content."
            ),
            model_type=model_type
        )


class ResearchAgent(BaseAgent):
    """Combined research agent with both search and scraping capabilities."""
    
    def __init__(self, model_type: str = "openai"):
        super().__init__(
            name="Researcher",
            tools=[tavily_tool, scrape_webpages],
            system_prompt=make_system_prompt(
                "You are a research specialist. Use web search to find information and "
                "scrape web pages for detailed content. Provide comprehensive research results."
            ),
            model_type=model_type
        )


def create_search_node(model_type: str = "openai"):
    """Create a search node function."""
    search_agent = SearchAgent(model_type)
    
    def search_node(state: MessagesState) -> Command[Literal["web_scraper", "supervisor", END]]:
        result = search_agent.invoke(state)
        goto = get_next_node(result["messages"][-1], "web_scraper")
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="search"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return search_node


def create_web_scraper_node(model_type: str = "openai"):
    """Create a web scraper node function."""
    scraper_agent = WebScrapingAgent(model_type)
    
    def web_scraper_node(state: MessagesState) -> Command[Literal["search", "supervisor", END]]:
        result = scraper_agent.invoke(state)
        goto = get_next_node(result["messages"][-1], "supervisor")
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="web_scraper"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return web_scraper_node


def create_research_node(next_node: str = "chart_generator", model_type: str = "openai"):
    """Create a research node function for simple workflow."""
    research_agent = ResearchAgent(model_type)
    
    def research_node(state: MessagesState) -> Command[Literal["chart_generator", END]]:
        result = research_agent.invoke(state)
        goto = get_next_node(result["messages"][-1], next_node)
        
        result["messages"][-1] = HumanMessage(
            content=result["messages"][-1].content, 
            name="researcher"
        )
        
        return Command(
            update={"messages": result["messages"]},
            goto=goto,
        )
    
    return research_node