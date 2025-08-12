"""Tests for agent functionality."""

import pytest
import os
import sys
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from agents.research_agents import SearchAgent, WebScrapingAgent, ResearchAgent
from agents.writing_agents import DocumentWriterAgent, NoteTakingAgent
from agents.chart_agents import ChartGeneratorAgent
from config.settings import settings


class TestAgentInitialization:
    """Test agent initialization and basic functionality."""
    
    def test_search_agent_creation(self):
        """Test SearchAgent can be created."""
        with patch('agents.base_agent.get_llm') as mock_llm:
            mock_llm.return_value = MagicMock()
            agent = SearchAgent()
            
            assert agent.name == "Search Agent"
            assert len(agent.tools) == 1
            assert "research" in agent.system_prompt.lower()
    
    def test_web_scraping_agent_creation(self):
        """Test WebScrapingAgent can be created."""
        with patch('agents.base_agent.get_llm') as mock_llm:
            mock_llm.return_value = MagicMock()
            agent = WebScrapingAgent()
            
            assert agent.name == "Web Scraping Agent"
            assert len(agent.tools) == 1
            assert "scrape" in agent.system_prompt.lower()
    
    def test_research_agent_creation(self):
        """Test ResearchAgent can be created."""
        with patch('agents.base_agent.get_llm') as mock_llm:
            mock_llm.return_value = MagicMock()
            agent = ResearchAgent()
            
            assert agent.name == "Researcher"
            assert len(agent.tools) == 2  # search and scrape tools
            assert "research" in agent.system_prompt.lower()
    
    def test_document_writer_agent_creation(self):
        """Test DocumentWriterAgent can be created."""
        with patch('agents.base_agent.get_llm') as mock_llm:
            mock_llm.return_value = MagicMock()
            agent = DocumentWriterAgent()
            
            assert agent.name == "Document Writer"
            assert len(agent.tools) == 3  # write, edit, read tools
            assert "document" in agent.system_prompt.lower()
    
    def test_note_taking_agent_creation(self):
        """Test NoteTakingAgent can be created."""
        with patch('agents.base_agent.get_llm') as mock_llm:
            mock_llm.return_value = MagicMock()
            agent = NoteTakingAgent()
            
            assert agent.name == "Note Taker"
            assert len(agent.tools) == 2  # outline and read tools
            assert "outline" in agent.system_prompt.lower()
    
    def test_chart_generator_agent_creation(self):
        """Test ChartGeneratorAgent can be created."""
        with patch('agents.base_agent.get_llm') as mock_llm:
            mock_llm.return_value = MagicMock()
            agent = ChartGeneratorAgent()
            
            assert agent.name == "Chart Generator"
            assert len(agent.tools) == 3  # python repl, simple chart, read tools
            assert "chart" in agent.system_prompt.lower()


class TestAgentConfiguration:
    """Test agent configuration options."""
    
    @patch('agents.base_agent.get_llm')
    def test_model_type_selection(self, mock_get_llm):
        """Test different model types can be selected."""
        mock_get_llm.return_value = MagicMock()
        
        # Test OpenAI model
        agent1 = ResearchAgent("openai")
        mock_get_llm.assert_called_with("openai")
        
        # Test Anthropic model
        agent2 = ResearchAgent("anthropic")
        mock_get_llm.assert_called_with("anthropic")
    
    @patch('agents.base_agent.get_llm')
    def test_node_function_creation(self, mock_get_llm):
        """Test that agents can create node functions."""
        mock_get_llm.return_value = MagicMock()
        agent = ResearchAgent()
        
        node_function = agent.create_node_function(["next_node"])
        assert callable(node_function)


class TestWorkingDirectory:
    """Test working directory functionality."""
    
    def test_working_directory_creation(self):
        """Test that working directory is created."""
        assert settings.WORKING_DIRECTORY.exists()
        assert settings.WORKING_DIRECTORY.is_dir()
    
    def test_working_directory_path(self):
        """Test working directory path is correct."""
        assert str(settings.WORKING_DIRECTORY).endswith("workspace")


if __name__ == "__main__":
    pytest.main([__file__])