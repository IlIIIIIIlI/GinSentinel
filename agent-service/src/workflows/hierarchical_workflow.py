"""Enhanced hierarchical multi-agent workflow with teams and supervisors."""

from typing import Literal
import time
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.types import Command

from src.supervisors.supervisor import (
    EnhancedState, 
    create_teams_supervisor_node,
    create_research_supervisor_node, 
    create_writing_supervisor_node
)
from src.agents.research_agents import create_search_node, create_web_scraper_node
from src.agents.writing_agents import create_doc_writing_node, create_note_taking_node
from src.agents.chart_agents import create_chart_generating_node
from src.agents.file_agents import create_file_processor_node
from src.config.settings import settings
from src.utils.execution_reporter import start_workflow_reporting, get_current_reporter, finish_workflow_reporting


def create_research_team_graph(model_type: str = "openai"):
    """Create the enhanced research team subgraph."""
    research_builder = StateGraph(EnhancedState)
    
    # Create supervisor and worker nodes
    research_supervisor = create_research_supervisor_node(model_type)
    search_node = create_search_node(model_type)
    web_scraper_node = create_web_scraper_node(model_type)
    
    # Add nodes
    research_builder.add_node("supervisor", research_supervisor)
    research_builder.add_node("search", search_node)
    research_builder.add_node("web_scraper", web_scraper_node)
    
    # Set entry point
    research_builder.add_edge(START, "supervisor")
    
    return research_builder.compile()


def create_writing_team_graph(model_type: str = "openai"):
    """Create the enhanced writing team subgraph."""
    writing_builder = StateGraph(EnhancedState)
    
    # Create supervisor and worker nodes
    writing_supervisor = create_writing_supervisor_node(model_type)
    doc_writing_node = create_doc_writing_node(model_type)
    note_taking_node = create_note_taking_node(model_type)
    chart_generating_node = create_chart_generating_node("openai")  # Use openai for charts
    file_processor_node = create_file_processor_node(model_type)
    
    # Add nodes
    writing_builder.add_node("supervisor", writing_supervisor)
    writing_builder.add_node("doc_writer", doc_writing_node)
    writing_builder.add_node("note_taker", note_taking_node)
    writing_builder.add_node("chart_generator", chart_generating_node)
    writing_builder.add_node("file_processor", file_processor_node)
    
    # Set entry point
    writing_builder.add_edge(START, "supervisor")
    
    return writing_builder.compile()


def create_hierarchical_workflow(model_type: str = "openai"):
    """Create the complete enhanced hierarchical workflow.
    
    This implements intelligent supervision with state tracking.
    
    Args:
        model_type: Type of LLM to use for supervisors
        
    Returns:
        Compiled workflow graph
    """
    # Create team subgraphs
    research_graph = create_research_team_graph(model_type)
    writing_graph = create_writing_team_graph(model_type)
    
    # Create enhanced team interface functions
    def call_research_team(state: EnhancedState) -> Command[Literal["supervisor"]]:
        """Call the research team with enhanced intelligent state tracking."""
        reporter = get_current_reporter()
        if reporter:
            reporter.start_node("research_team", "Research Team", {"task": "research", "input_length": len(str(state.get("messages", [])))})
        
        print("🔍 Calling research team...")
        start_time = time.time()
        response = research_graph.invoke({"messages": state["messages"][-1:]})
        end_time = time.time()
        
        # Get response content
        response_content = response["messages"][-1].content if response["messages"] else ""
        
        # 智能检测research完成状态
        research_status = "complete" if (
            len(response_content) > 200 and
            any(keyword in response_content.lower() for keyword in [
                'tower of hanoi', 'algorithm', 'recursive solution', 'hanoi tower',
                'research complete', 'information gathered', 'search results'
            ])
        ) else "error" if "error" in response_content.lower() else "processing"
        
        # Enhanced state tracking with intelligent completion detection
        new_state = {
            "messages": [
                HumanMessage(
                    content=response_content, 
                    name="research_team"
                )
            ],
            "completed_tasks": state.get("completed_tasks", set()) | {"research"} if research_status == "complete" else state.get("completed_tasks", set()),
            "research_status": research_status,
            "research_data": response_content if research_status == "complete" else state.get("research_data", ""),
            "execution_context": {
                **state.get("execution_context", {}), 
                "research_completed": research_status == "complete",
                "research_output_length": len(response_content)
            }
        }
        
        if reporter:
            reporter.end_node(
                output_data={
                    "status": research_status,
                    "output_length": len(response_content),
                    "content_preview": response_content[:100] + "..." if len(response_content) > 100 else response_content
                },
                status="completed" if research_status == "complete" else "error" if research_status == "error" else "processing"
            )
            reporter.add_state_transition(
                "research_team", 
                "supervisor", 
                f"Research {research_status}", 
                {"research_status": research_status}
            )
        
        return Command(
            update=new_state,
            goto="supervisor",
        )
    
    def call_writing_team(state: EnhancedState) -> Command[Literal["supervisor"]]:
        """Call the writing team with enhanced intelligent state tracking."""
        reporter = get_current_reporter()
        current_task = "writing"
        
        # 判断当前任务类型
        if state.get("charts_status") in ["pending", "processing"]:
            current_task = "chart_generation"
        elif state.get("file_processing_status") == "pending":
            current_task = "file_processing"
        elif state.get("writing_status") == "pending":
            current_task = "final_writing"
            
        if reporter:
            reporter.start_node("writing_team", f"Writing Team ({current_task})", {
                "task": current_task,
                "charts_status": state.get("charts_status"),
                "file_processing_status": state.get("file_processing_status"),
                "writing_status": state.get("writing_status")
            })
        
        print(f"✍️ Calling writing team for {current_task}...")
        start_time = time.time()
        response = writing_graph.invoke({"messages": state["messages"][-1:]})
        end_time = time.time()
        
        # Get response content
        response_content = response["messages"][-1].content if response["messages"] else ""
        response_lower = response_content.lower()
        
        # 获取当前状态
        current_charts_status = state.get("charts_status", "pending")
        current_writing_status = state.get("writing_status", "pending")
        current_file_processing_status = state.get("file_processing_status", "pending")
        
        # 检测charts完成 - 需要实际文件或完整实现
        charts_status = current_charts_status
        chart_files = []
        has_chart_code = any(keyword in response_lower for keyword in [
            'matplotlib', 'plt.', 'networkx', 'plt.show', 'plt.savefig',
            'import matplotlib', 'import networkx', 'visualization',
            'def visualize', 'chart', 'plot'
        ])
        
        if has_chart_code:
            # 检查是否有完整的图表实现（包括保存功能）
            has_complete_chart = any(save_keyword in response_lower for save_keyword in [
                'plt.savefig', 'savefig', 'plt.show', 'matplotlib'
            ]) and len(response_content) > 1000  # 足够详细的实现
            
            # 检查实际创建的文件
            import os
            from src.config.settings import settings
            try:
                workspace_dir = settings.WORKING_DIRECTORY
                if workspace_dir.exists():
                    for filename in os.listdir(workspace_dir):
                        if filename.endswith(('.png', '.jpg', '.gif', '.svg', '.mmd', '.html')):
                            chart_files.append(filename)
            except Exception:
                pass
            
            # 如果有完整的图表代码OR实际创建了文件，都认为完成
            if has_complete_chart or chart_files:
                charts_status = "complete"
                print(f"✅ Charts completed: {'files: ' + str(chart_files) if chart_files else 'complete implementation'}")
            else:
                charts_status = "processing"
                print("🔄 Chart code detected but implementation incomplete")
        
        # 检测file processing完成 - 更智能的检测
        file_processing_status = current_file_processing_status
        if any(keyword in response_lower for keyword in [
            'file saved', 'exported to', 'saved to file', 'exported successfully',
            'saved to workspace', 'exported to workspace', 'file has been created',
            'document exported', 'chart exported to file', 'download the', 'view the diagram',
            'files created', 'resources provide', 'you can view', 'complete'
        ]) and any(file_keyword in response_lower for file_keyword in [
            '.mmd', '.md', '.png', '.jpg', '.gif', '.svg', '.html', 'file', 'diagram'
        ]):
            file_processing_status = "complete"
            print("✅ File processing completed - files exported and available")
        
        # 检测writing完成
        writing_status = current_writing_status
        if 'final answer' in response_lower and len(response_content) > 500:
            writing_status = "complete"
            print("✅ Writing completed")
        
        # Enhanced state tracking with intelligent completion detection
        new_state = {
            "messages": [
                HumanMessage(
                    content=response_content, 
                    name="writing_team"
                )
            ],
            "completed_tasks": state.get("completed_tasks", set()),
            "charts_status": charts_status,
            "writing_status": writing_status,
            "file_processing_status": file_processing_status,
            "chart_files": chart_files,
            "final_result": response_content if writing_status == "complete" else state.get("final_result", ""),
            "execution_context": {
                **state.get("execution_context", {}), 
                "writing_completed": writing_status == "complete",
                "charts_completed": charts_status == "complete",
                "file_processing_completed": file_processing_status == "complete",
                "writing_output_length": len(response_content)
            }
        }
        
        # 更新completed_tasks基于实际完成状态
        if charts_status == "complete":
            new_state["completed_tasks"] = new_state["completed_tasks"] | {"charts"}
        if writing_status == "complete":
            new_state["completed_tasks"] = new_state["completed_tasks"] | {"writing"}
        if file_processing_status == "complete":
            new_state["completed_tasks"] = new_state["completed_tasks"] | {"file_processing"}
        
        if reporter:
            reporter.end_node(
                output_data={
                    "task": current_task,
                    "charts_status": charts_status,
                    "writing_status": writing_status,
                    "file_processing_status": file_processing_status,
                    "files_created": chart_files,
                    "output_length": len(response_content),
                    "content_preview": response_content[:150] + "..." if len(response_content) > 150 else response_content
                },
                status="completed"
            )
            reporter.add_state_transition(
                "writing_team", 
                "supervisor", 
                f"{current_task} completed",
                {
                    "charts_status": charts_status,
                    "writing_status": writing_status,
                    "file_processing_status": file_processing_status
                }
            )
        
        return Command(
            update=new_state,
            goto="supervisor",
        )
    
    # Create the top-level graph
    super_builder = StateGraph(EnhancedState)
    
    # Create enhanced top-level supervisor
    teams_supervisor = create_teams_supervisor_node(model_type)
    
    # Add nodes
    super_builder.add_node("supervisor", teams_supervisor)
    super_builder.add_node("research_team", call_research_team)
    super_builder.add_node("writing_team", call_writing_team)
    
    # Set entry point
    super_builder.add_edge(START, "supervisor")
    
    return super_builder.compile()


def run_hierarchical_workflow(user_request: str, model_type: str = "openai"):
    """Run the enhanced hierarchical workflow with detailed execution reporting.
    
    Args:
        user_request: The user's request
        model_type: Type of LLM to use
        
    Returns:
        Final result string (not generator)
    """
    print(f"🚀 Starting enhanced hierarchical workflow...")
    print(f"📝 User request: {user_request}")
    
    # Start detailed reporting
    reporter = start_workflow_reporting("Enhanced Hierarchical Workflow")
    
    # Analyze user requirements
    requirements = settings.analyze_user_requirements(user_request)
    print(f"🔍 Detected requirements: {requirements}")
    
    graph = create_hierarchical_workflow(model_type)
    
    # Initialize enhanced state with intelligent fields
    initial_state = {
        "messages": [("user", user_request)],
        "user_requirements": requirements,
        "completed_tasks": set(),
        "execution_context": {"start_time": __import__("time").time()},
        # 智能状态字段初始化
        "research_status": "pending",
        "charts_status": "not_needed" if not requirements.get("charts_needed", False) else "pending",
        "writing_status": "pending",
        "file_processing_status": "not_needed" if not requirements.get("file_processing_needed", False) else "pending",
        # 结果字段初始化
        "research_data": "",
        "chart_files": [],
        "documents_created": [],
        "final_result": ""
    }
    
    step_count = 0
    final_result = ""
    
    try:
        for step in graph.stream(
            initial_state,
            {"recursion_limit": settings.MAX_RECURSION_LIMIT},
        ):
            step_count += 1
            
            print(f"\n🔄 Step {step_count}:")
            
            # Track supervisor decisions
            if "supervisor" in step and step["supervisor"].get("next"):
                decision = step["supervisor"]["next"]
                print(f"  🎯 Supervisor Decision: {decision}")
                if reporter:
                    reporter.add_state_transition(
                        "supervisor",
                        decision,
                        f"Supervisor decision: {decision}",
                        step.get("supervisor", {})
                    )
            
            # Show step details
            for node_name, node_data in step.items():
                if isinstance(node_data, dict):
                    # Show status updates
                    if any(key.endswith('_status') for key in node_data.keys()):
                        print(f"  🧠 Status Updates:")
                        for key, value in node_data.items():
                            if key.endswith('_status'):
                                status_emoji = "✅" if value == "complete" else "🔄" if value == "processing" else "⏳" if value == "pending" else "❌"
                                print(f"     {status_emoji} {key.replace('_', ' ').title()}: {value}")
                    
                    # Extract final result
                    if node_data.get("final_result"):
                        final_result = node_data["final_result"]
                    # Check for messages with final answer
                    if "messages" in node_data and node_data["messages"]:
                        latest_message = node_data["messages"][-1]
                        if hasattr(latest_message, 'content'):
                            if "FINAL ANSWER" in latest_message.content:
                                final_result = latest_message.content
                            # Show message preview
                            content_preview = latest_message.content[:200] + "..." if len(latest_message.content) > 200 else latest_message.content
                            agent_name = getattr(latest_message, 'name', node_name)
                            print(f"  📝 {agent_name}: {content_preview}")
            
            print("  " + "-" * 50)
            
    except Exception as e:
        print(f"❌ Workflow error: {str(e)}")
        if reporter:
            reporter.finish_workflow(f"Error: {str(e)}")
        raise
    
    # Finish reporting and show detailed report
    if reporter:
        reporter.finish_workflow(final_result)
        print(f"\n📊 Generating detailed execution report...")
        
        # Show detailed console report with ASCII progress bars
        reporter.print_detailed_report()
        
        # Export JSON report
        try:
            json_filename = reporter.export_json_report()
            print(f"📄 JSON report saved: workspace/{json_filename.split('/')[-1]}")
        except Exception as e:
            print(f"⚠️  Could not save JSON report: {e}")
    
    print(f"\n🎉 Workflow completed successfully!")
    print(f"📈 Performance Summary:")
    print(f"   • Total Steps: {step_count}")
    print(f"   • LangGraph Nodes Executed: {len(reporter.workflow_execution.nodes_executed) if reporter else 'N/A'}")
    print(f"   • State Transitions: {len(reporter.workflow_execution.state_transitions) if reporter else 'N/A'}")
    print(f"   • Total Duration: {reporter.workflow_execution.total_duration_str if reporter else 'N/A'}")
    
    return final_result  # Return string, not generator


if __name__ == "__main__":
    # Example usage
    user_query = "show me how to solve hanoi tower using python, using web search and create some charts"
    
    print("Starting enhanced hierarchical workflow...")
    for step in run_hierarchical_workflow(user_query):
        print("=" * 50)
        print(f"Step {step.get('step_number', '?')}:")
        
        # Show requirements analysis
        if step.get('requirements_analysis'):
            print(f"Requirements: {step['requirements_analysis']}")
        
        # Show regular step info
        for key, value in step.items():
            if key not in ['step_number', 'requirements_analysis', 'timestamp']:
                if key == "messages" and value:
                    latest_message = value[-1]
                    agent_name = latest_message.name if hasattr(latest_message, 'name') and latest_message.name else 'system'
                    print(f"[{key}] {agent_name}:")
                    content = latest_message.content[:200] + "..." if len(latest_message.content) > 200 else latest_message.content
                    print(f"  {content}")
                else:
                    print(f"[{key}]: {value}")
        print("=" * 50)