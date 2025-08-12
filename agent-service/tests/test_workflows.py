"""Tests for workflow functionality."""

import pytest
from unittest.mock import patch, MagicMock
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestSimpleWorkflow:
    """Test simple workflow functionality."""
    
    @patch('workflows.simple_workflow.create_research_node')
    @patch('workflows.simple_workflow.create_chart_node')
    def test_simple_workflow_creation(self, mock_chart_node, mock_research_node):
        """Test that simple workflow can be created."""
        from workflows.simple_workflow import create_simple_workflow
        
        # Mock node creation functions
        mock_research_node.return_value = MagicMock()
        mock_chart_node.return_value = MagicMock()
        
        # Create workflow
        workflow = create_simple_workflow("anthropic")
        
        # Verify nodes were created with correct parameters
        mock_research_node.assert_called_once_with("chart_generator", "anthropic")
        mock_chart_node.assert_called_once_with("researcher", "anthropic")
        
        # Verify workflow is compiled
        assert workflow is not None
    
    @patch('workflows.simple_workflow.create_simple_workflow')
    def test_run_simple_workflow(self, mock_create_workflow):
        """Test running simple workflow."""
        from workflows.simple_workflow import run_simple_workflow
        
        # Mock workflow
        mock_workflow = MagicMock()
        mock_workflow.stream.return_value = [{"step": 1}, {"step": 2}]
        mock_create_workflow.return_value = mock_workflow
        
        # Run workflow
        user_request = "Test request"
        results = list(run_simple_workflow(user_request, "anthropic"))
        
        # Verify workflow was called correctly
        mock_create_workflow.assert_called_once_with("anthropic")
        mock_workflow.stream.assert_called_once()
        
        # Verify results
        assert len(results) == 2
        assert results[0] == {"step": 1}
        assert results[1] == {"step": 2}


class TestHierarchicalWorkflow:
    """Test hierarchical workflow functionality."""
    
    @patch('workflows.hierarchical_workflow.create_research_team_graph')
    @patch('workflows.hierarchical_workflow.create_writing_team_graph')
    @patch('workflows.hierarchical_workflow.create_teams_supervisor_node')
    def test_hierarchical_workflow_creation(self, mock_supervisor, mock_writing_team, mock_research_team):
        """Test hierarchical workflow creation."""
        from workflows.hierarchical_workflow import create_hierarchical_workflow
        
        # Mock components
        mock_research_team.return_value = MagicMock()
        mock_writing_team.return_value = MagicMock()
        mock_supervisor.return_value = MagicMock()
        
        # Create workflow
        workflow = create_hierarchical_workflow("openai")
        
        # Verify components were created
        mock_research_team.assert_called_once_with("openai")
        mock_writing_team.assert_called_once_with("openai")
        mock_supervisor.assert_called_once_with("openai")
        
        assert workflow is not None
    
    @patch('workflows.hierarchical_workflow.create_hierarchical_workflow')
    def test_run_hierarchical_workflow(self, mock_create_workflow):
        """Test running hierarchical workflow."""
        from workflows.hierarchical_workflow import run_hierarchical_workflow
        
        # Mock workflow
        mock_workflow = MagicMock()
        mock_workflow.stream.return_value = [{"team": "research"}, {"team": "writing"}]
        mock_create_workflow.return_value = mock_workflow
        
        # Run workflow
        user_request = "Create a report"
        results = list(run_hierarchical_workflow(user_request, "openai"))
        
        # Verify workflow was called correctly
        mock_create_workflow.assert_called_once_with("openai")
        mock_workflow.stream.assert_called_once()
        
        # Verify results
        assert len(results) == 2


class TestWorkflowComponents:
    """Test individual workflow components."""
    
    @patch('supervisors.supervisor.create_research_supervisor_node')
    @patch('agents.research_agents.create_search_node')
    @patch('agents.research_agents.create_web_scraper_node')
    def test_research_team_graph(self, mock_scraper, mock_search, mock_supervisor):
        """Test research team graph creation."""
        from workflows.hierarchical_workflow import create_research_team_graph
        
        # Mock components
        mock_supervisor.return_value = MagicMock()
        mock_search.return_value = MagicMock()
        mock_scraper.return_value = MagicMock()
        
        # Create research team graph
        graph = create_research_team_graph("openai")
        
        # Verify components were created with correct model type
        mock_supervisor.assert_called_once_with("openai")
        mock_search.assert_called_once_with("openai")
        mock_scraper.assert_called_once_with("openai")
        
        assert graph is not None
    
    @patch('supervisors.supervisor.create_writing_supervisor_node')
    @patch('agents.writing_agents.create_doc_writing_node')
    @patch('agents.writing_agents.create_note_taking_node')
    @patch('agents.chart_agents.create_chart_generating_node')
    def test_writing_team_graph(self, mock_chart, mock_notes, mock_doc, mock_supervisor):
        """Test writing team graph creation."""
        from workflows.hierarchical_workflow import create_writing_team_graph
        
        # Mock components
        mock_supervisor.return_value = MagicMock()
        mock_doc.return_value = MagicMock()
        mock_notes.return_value = MagicMock()
        mock_chart.return_value = MagicMock()
        
        # Create writing team graph
        graph = create_writing_team_graph("openai")
        
        # Verify components were created
        mock_supervisor.assert_called_once_with("openai")
        mock_doc.assert_called_once_with("openai")
        mock_notes.assert_called_once_with("openai")
        mock_chart.assert_called_once_with("anthropic")  # Chart uses Anthropic
        
        assert graph is not None


class TestWorkflowErrorHandling:
    """Test workflow error handling."""
    
    def test_workflow_with_invalid_model_type(self):
        """Test workflow creation with invalid model type."""
        from workflows.simple_workflow import create_simple_workflow
        
        # This should not raise an error at creation time
        # Error handling should be at the agent level
        workflow = create_simple_workflow("invalid_model")
        assert workflow is not None
    
    @patch('workflows.simple_workflow.create_simple_workflow')
    def test_workflow_execution_error_handling(self, mock_create_workflow):
        """Test workflow handles execution errors."""
        from workflows.simple_workflow import run_simple_workflow
        
        # Mock workflow that raises an exception
        mock_workflow = MagicMock()
        mock_workflow.stream.side_effect = Exception("Test error")
        mock_create_workflow.return_value = mock_workflow
        
        # This should raise the exception (no internal error handling in this function)
        with pytest.raises(Exception) as exc_info:
            list(run_simple_workflow("test", "anthropic"))
        
        assert "Test error" in str(exc_info.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])