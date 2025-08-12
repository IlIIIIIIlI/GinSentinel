"""Tests for tool functionality."""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestFileTools:
    """Test file manipulation tools."""
    
    def test_create_outline_tool(self):
        """Test outline creation tool."""
        from tools.file_tools import create_outline
        from config.settings import settings
        
        test_points = ["Introduction", "Main Content", "Conclusion"]
        result = create_outline.invoke({"points": test_points, "file_name": "test_outline.txt"})
        
        # Check file was created
        file_path = settings.WORKING_DIRECTORY / "test_outline.txt"
        assert file_path.exists()
        
        # Check content
        with file_path.open('r') as f:
            content = f.read()
        
        assert "1. Introduction" in content
        assert "2. Main Content" in content
        assert "3. Conclusion" in content
        
        # Cleanup
        file_path.unlink(missing_ok=True)
    
    def test_write_read_document(self):
        """Test document writing and reading."""
        from tools.file_tools import write_document, read_document
        
        test_content = "This is a test document.\nWith multiple lines."
        filename = "test_doc.txt"
        
        # Write document
        write_result = write_document.invoke({"content": test_content, "file_name": filename})
        assert "saved" in write_result.lower()
        
        # Read document
        read_result = read_document.invoke({"file_name": filename})
        assert read_result == test_content
        
        # Cleanup
        from config.settings import settings
        (settings.WORKING_DIRECTORY / filename).unlink(missing_ok=True)


class TestSearchTools:
    """Test search and web scraping tools."""
    
    @patch('langchain_tavily.TavilySearch')
    def test_tavily_search_initialization(self, mock_tavily):
        """Test that Tavily search tool initializes correctly."""
        from tools.search_tools import tavily_tool
        from config.settings import settings
        
        mock_tavily.assert_called_with(max_results=settings.SEARCH_MAX_RESULTS)
    
    @patch('langchain_community.document_loaders.WebBaseLoader')
    def test_scrape_webpages_tool(self, mock_loader):
        """Test web scraping tool."""
        from tools.search_tools import scrape_webpages
        
        # Mock the loader and documents
        mock_doc = MagicMock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {"title": "Test Title"}
        
        mock_loader_instance = MagicMock()
        mock_loader_instance.load.return_value = [mock_doc]
        mock_loader.return_value = mock_loader_instance
        
        # Test the function
        urls = ["https://example.com"]
        result = scrape_webpages.invoke({"urls": urls})
        
        assert "Test content" in result
        assert "Test Title" in result
        mock_loader.assert_called_with(urls)


class TestChartTools:
    """Test chart generation tools."""
    
    @patch('langchain_experimental.utilities.PythonREPL')
    def test_python_repl_tool(self, mock_repl):
        """Test Python REPL tool."""
        from tools.chart_tools import python_repl_tool
        
        # Mock REPL
        mock_repl_instance = MagicMock()
        mock_repl_instance.run.return_value = "Output: 42"
        mock_repl.return_value = mock_repl_instance
        
        # Test the tool
        code = "print(2 + 2)"
        result = python_repl_tool.invoke({"code": code})
        
        assert "Successfully executed" in result
        assert code in result
        assert "Output: 42" in result
    
    def test_create_simple_chart_tool(self):
        """Test simple chart creation tool."""
        from tools.chart_tools import create_simple_chart
        
        test_data = {
            "x": [1, 2, 3, 4],
            "y": [10, 20, 15, 25]
        }
        
        with patch('tools.chart_tools.python_repl_tool') as mock_repl:
            mock_repl.invoke.return_value = "Chart created successfully"
            
            result = create_simple_chart.invoke({
                "data": test_data,
                "chart_type": "line",
                "title": "Test Chart"
            })
            
            assert result == "Chart created successfully"
            mock_repl.invoke.assert_called_once()


class TestToolIntegration:
    """Test tool integration and error handling."""
    
    def test_file_tool_error_handling(self):
        """Test file tools handle errors gracefully."""
        from tools.file_tools import read_document
        
        # Try to read non-existent file
        result = read_document.invoke({"file_name": "nonexistent.txt"})
        assert "not found" in result.lower() or "error" in result.lower()
    
    def test_search_tool_error_handling(self):
        """Test search tools handle errors gracefully."""
        from tools.search_tools import scrape_webpages
        
        # Test with invalid URL
        result = scrape_webpages.invoke({"urls": ["invalid-url"]})
        assert "error" in result.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])