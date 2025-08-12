"""Search and web scraping tools for the multi-agent system."""

from typing import List, Annotated
from langchain_tavily import TavilySearch
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.tools import tool
from config.settings import settings


# Initialize Tavily search tool
tavily_tool = TavilySearch(max_results=settings.SEARCH_MAX_RESULTS)


@tool
def scrape_webpages(urls: Annotated[List[str], "List of URLs to scrape"]) -> str:
    """Use requests and BeautifulSoup to scrape the provided web pages for detailed information.
    
    Args:
        urls: List of URLs to scrape
        
    Returns:
        Scraped content from all URLs
    """
    try:
        loader = WebBaseLoader(urls)
        docs = loader.load()
        
        return "\n\n".join([
            f'<Document name="{doc.metadata.get("title", "")}">\n{doc.page_content}\n</Document>'
            for doc in docs
        ])
    except Exception as e:
        return f"Error scraping URLs: {str(e)}"


# Export tools for easy access
__all__ = ["tavily_tool", "scrape_webpages"]