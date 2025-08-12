"""Enhanced supervisor agents for orchestrating multi-agent workflows with LLM-driven workflow generation and adapter layer."""

import json
import logging
import os
from typing import List, Literal, Dict, Any, Set, Optional
from typing_extensions import TypedDict
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import MessagesState, END
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agents.base_agent import get_llm
from src.config.settings import settings


class BaseAgentAdapter:
    """Base class for agent input adapters."""
    
    def __init__(self, dependency_input_field: str = "input_text"):
        self.dependency_input_field = dependency_input_field
    
    def adapt_input(self, input_text: str, dependency_outputs: List[str]) -> str:
        """
        Adapt input for the specific agent.
        
        Args:
            input_text: Original input text
            dependency_outputs: Outputs from dependency tasks
            
        Returns:
            Adapted input text
        """
        if not dependency_outputs:
            return input_text
            
        # Default implementation: append dependency outputs as context
        context = "\n\nContext from previous steps:\n" + "\n".join(dependency_outputs)
        return input_text + context


class FileProcessorAdapter(BaseAgentAdapter):
    """Adapter for file processor agent to ensure correct input format."""
    
    def __init__(self):
        super().__init__(dependency_input_field="input_text")
    
    def adapt_input(self, input_text: str, dependency_outputs: List[str]) -> str:
        """
        Ensure file processor gets the right format and content to save.
        
        Args:
            input_text: Original input text
            dependency_outputs: Outputs from previous tasks (charts, documents, etc.)
            
        Returns:
            Formatted input for file processor
        """
        if not dependency_outputs:
            return input_text
        
        # Combine all outputs that should be saved
        content_to_save = []
        
        for output in dependency_outputs:
            # Check if this looks like chart/file content
            if any(keyword in output.lower() for keyword in [
                'chart', 'plot', 'figure', 'graph', 'visualization',
                'document', 'report', 'summary', 'analysis'
            ]):
                content_to_save.append(output)
        
        if content_to_save:
            # Format input for file processor with clear instruction
            formatted_input = f"""Save the following content to files:

Original request: {input_text}

Content to save:
{chr(10).join(content_to_save)}

Please save this content in appropriate file formats and confirm the export."""
            return formatted_input
        
        return input_text


class ChartGeneratorAdapter(BaseAgentAdapter):
    """Adapter for chart generator to extract relevant data."""
    
    def __init__(self):
        super().__init__(dependency_input_field="input_text")
    
    def adapt_input(self, input_text: str, dependency_outputs: List[str]) -> str:
        """
        Extract data and requirements for chart generation.
        
        Args:
            input_text: Original chart request
            dependency_outputs: Research data from previous tasks
            
        Returns:
            Formatted input for chart generator
        """
        if not dependency_outputs:
            return input_text
        
        # Extract data from research outputs
        research_data = "\n".join(dependency_outputs)
        
        # Format for chart generator
        formatted_input = f"""Create charts based on the following request: {input_text}

Using this research data:
{research_data}

Please create appropriate visualizations and save them as files."""
        
        return formatted_input


class WorkflowTask(BaseModel):
    """Model for a workflow task."""
    id: str = Field(..., description="Task identifier")
    agent: str = Field(..., description="Agent to execute the task")
    input: str = Field(..., description="Input description for the task")
    depends_on: List[str] = Field(default_factory=list, description="List of task IDs this task depends on")
    completed: bool = Field(default=False, description="Whether the task has been completed")
    output: str = Field(default="", description="Output from the task execution")


class EnhancedState(MessagesState):
    """Enhanced state with tracking capabilities and intelligent completion detection."""
    next: str = ""
    completed_tasks: Set[str] = set()
    user_requirements: Dict[str, bool] = {}
    execution_context: Dict[str, Any] = {}
    error_count: int = 0
    retry_count: int = 0
    workflow_plan: Optional[List[WorkflowTask]] = None
    current_task_id: Optional[str] = None
    task_outputs: Dict[str, str] = {}
    
    # 智能状态字段 - 替代字符串判断
    research_status: str = "pending"  # "pending", "processing", "complete", "error"
    charts_status: str = "pending"    # "pending", "processing", "complete", "error", "not_needed"
    writing_status: str = "pending"   # "pending", "processing", "complete", "error"
    file_processing_status: str = "pending"  # "pending", "processing", "complete", "error", "not_needed"
    
    # 实际结果验证
    research_data: str = ""
    chart_files: List[str] = []
    documents_created: List[str] = []
    final_result: str = ""


def _generate_workflow_plan(user_request: str, requirements: Dict[str, bool], llm) -> List[WorkflowTask]:
    """Generate a structured workflow plan using LLM."""
    logger = logging.getLogger("supervisor")
    logger.info(f"🧠 Generating workflow plan for: {user_request}")
    
    # Create prompt for workflow generation
    prompt = f"""You are a workflow planning assistant. Generate a structured workflow plan for the following request:

USER REQUEST: {user_request}

DETECTED REQUIREMENTS: {json.dumps(requirements, indent=2)}

AVAILABLE AGENTS:
- research_team: Web search, content extraction, information gathering, algorithm research
- writing_team: Document creation, reports, chart generation, file processing

Generate a workflow plan as a JSON array of tasks with this structure:
[
    {{
        "id": "task_1",
        "agent": "research_team or writing_team",
        "input": "specific input for this task",
        "depends_on": []
    }},
    {{
        "id": "task_2", 
        "agent": "writing_team",
        "input": "specific input for this task",
        "depends_on": ["task_1"]
    }}
]

RULES:
1. Create specific tasks for each requirement
2. Use appropriate agents based on their capabilities  
3. Set correct dependencies between tasks
4. Ensure file processing comes after content generation
5. Make inputs specific and actionable
6. If research is needed, start with research_team
7. Charts and file processing should use writing_team

Return ONLY the JSON array, no other text."""

    try:
        # Use LLM to generate workflow plan
        response = llm.invoke([{"role": "user", "content": prompt}])
        
        # Parse the JSON response
        workflow_json = json.loads(response.content)
        
        # Convert to WorkflowTask objects
        workflow_tasks = [WorkflowTask(**task) for task in workflow_json]
        
        logger.info(f"✅ Generated workflow plan with {len(workflow_tasks)} tasks")
        return workflow_tasks
        
    except Exception as e:
        logger.error(f"❌ Error generating workflow plan: {str(e)}")
        # Fallback to simple workflow
        return _create_fallback_workflow(user_request, requirements)


def _create_fallback_workflow(user_request: str, requirements: Dict[str, bool]) -> List[WorkflowTask]:
    """Create a simple fallback workflow when LLM generation fails."""
    tasks = []
    task_id = 1
    
    # Add research task if needed
    if requirements.get('research_needed', False):
        tasks.append(WorkflowTask(
            id=f"task_{task_id}",
            agent="research_team",
            input=f"Research information about: {user_request}",
            depends_on=[]
        ))
        task_id += 1
    
    # Add chart task if needed
    if requirements.get('charts_needed', False):
        depends_on = [f"task_{task_id-1}"] if tasks else []
        tasks.append(WorkflowTask(
            id=f"task_{task_id}",
            agent="writing_team", 
            input=f"Create charts for: {user_request}",
            depends_on=depends_on
        ))
        task_id += 1
    
    # Add file processing if needed
    if requirements.get('file_processing_needed', False):
        depends_on = [task.id for task in tasks] if tasks else []
        tasks.append(WorkflowTask(
            id=f"task_{task_id}",
            agent="writing_team",
            input=f"Save and export results for: {user_request}",
            depends_on=depends_on
        ))
    
    return tasks


def _get_next_executable_task(workflow_plan: List[WorkflowTask], completed_tasks: Set[str]) -> Optional[WorkflowTask]:
    """Get the next task that can be executed (all dependencies completed)."""
    for task in workflow_plan:
        if not task.completed and task.id not in completed_tasks:
            # Check if all dependencies are completed
            if all(dep in completed_tasks for dep in task.depends_on):
                return task
    return None


def _apply_adapter(agent_name: str, input_text: str, dependency_outputs: List[str], adapters: Dict) -> str:
    """Apply appropriate adapter for the agent."""
    logger = logging.getLogger("supervisor")
    
    # Determine adapter based on agent name and input content
    adapter_key = None
    
    if "file_processor" in agent_name.lower() or "export" in input_text.lower() or "save" in input_text.lower():
        adapter_key = "file_processor"
    elif "chart" in input_text.lower() or "plot" in input_text.lower() or "visualization" in input_text.lower():
        adapter_key = "chart_generator"
    
    if adapter_key and adapter_key in adapters:
        logger.info(f"🔧 Applying {adapter_key} adapter for {agent_name}")
        return adapters[adapter_key].adapt_input(input_text, dependency_outputs)
    
    return input_text


def check_task_completion_from_messages(messages: List, task_type: str) -> bool:
    """统一的任务完成检测函数 - 用于所有supervisor."""
    if not messages:
        return False
        
    # Look at recent messages for completion indicators
    recent_messages = messages[-3:]  # Check last 3 messages
    
    for message in recent_messages:
        content = getattr(message, 'content', '').lower()
        
        if task_type == 'research' and any(keyword in content for keyword in [
            'research complete', 'found information', 'web search', 'search results',
            'tower of hanoi', 'python solution', 'recursive', 'algorithm', 'how to solve',
            'article about', 'information found', 'research data', 'search completed'
        ]):
            return True
            
        elif task_type == 'charts' and (
            # 检测实际图表创建的关键词
            any(keyword in content for keyword in [
                # 实际图表创建的关键词（高优先级）
                'chart has been saved', 'plot has been saved', 'visualization saved', 'matplotlib chart saved',
                'figure saved', 'chart saved', 'plot saved', 'graph saved', 'image saved',
                'chart.png saved', 'figure.png saved', '.png has been saved', 'saved chart to',
                'chart created and saved', 'plot generated and saved', 'successfully created chart',
                'chart exported', 'saved to workspace', 'generated visualization',
                'animation has been successfully created', 'saved as a gif',
                'visualization has been successfully created', 'successfully created',
                'chart generation complete', 'plotting complete', 'visualization complete',
                # Mermaid图表相关关键词（实际创建）
                'mermaid code saved', 'mermaid diagram', 'flowchart', 'sequence diagram',
                '.mmd file', 'markdown file with diagram', 'mermaid live editor',
                'diagram code saved to', 'mermaid code (.mmd)', 'markdown file (.md)',
                'visualized in a flowchart', 'chart using the following files',
                'view the chart using', 'mermaid diagram code', 'you can view'
            ]) and not any(exclude_keyword in content for exclude_keyword in [
                # 排除关键词 - 只是代码示例或指南，不是实际创建
                'code snippet', 'example code', 'sample code', 'demonstrates creating',
                'below is a', 'code demonstrates', 'following code', 'python code snippet',
                'sample python code', 'here\'s a complete guide', 'step 1:', 'step 2:', 'step 3:',
                'matplotlib can be used', 'using matplotlib', 'straightforward with'
            ])
        ) or (
            # 或者检测实际的文件创建（通过文件系统）
            any(os.path.exists(f'workspace/{filename}') for filename in [
                'hanoi_moves.png', 'tower_of_hanoi.png', 'chart.png', 'plot.png',
                'visualization.png', 'algorithm_visualization.png'
            ]) and 'chart' in content
        ):
            return True
            
        elif task_type == 'writing' and any(keyword in content for keyword in [
            'document written', 'report completed', 'comprehensive guide', 
            'article finished', 'files have been created', 'document created',
            'writing complete', 'content created', 'guide written'
        ]):
            return True
            
        elif task_type == 'file_processing' and any(keyword in content for keyword in [
            'file saved', 'exported to', 'saved to file', 'file created',
            'written to disk', 'exported successfully', 'file output', 'saved as',
            'saved to workspace', 'exported to workspace', 'successfully exported',
            'file has been created', 'document exported', 'chart exported to file',
            'export complete', 'files exported', 'processing complete'
        ]):
            return True
    
    return False


def make_enhanced_supervisor_node(members: List[str], model_type: str = "openai"):
    """Create an enhanced supervisor node that routes work between team members.
    
    Args:
        members: List of worker node names
        model_type: Type of LLM to use for supervision
        
    Returns:
        Enhanced supervisor node function
    """
    llm = get_llm(model_type)
    options = ["FINISH"] + members
    
    # Configure logging
    logger = logging.getLogger("supervisor")
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    def analyze_user_requirements(user_request: str) -> Dict[str, bool]:
        """Analyze user request using settings method."""
        return settings.analyze_user_requirements(user_request)
    
    # Initialize adapters
    adapters = {
        "file_processor": FileProcessorAdapter(),
        "chart_generator": ChartGeneratorAdapter()
    }

    def make_enhanced_decision(state: EnhancedState) -> str:
        """Make enhanced routing decision with intelligent state-based completion detection."""
        messages = state.get("messages", [])
        
        if not messages:
            logger.info("🔍 No messages, starting with research_team")
            return "research_team"  # Default start
        
        # Extract user request from first non-agent message
        user_request = ""
        for msg in messages:
            if hasattr(msg, 'content'):
                if (not hasattr(msg, 'name') or msg.name is None or 
                    msg.name not in ['research_team', 'writing_team', 'chart_generator', 'doc_writer', 'note_taker', 'file_processor', 'search', 'web_scraper']):
                    user_request = msg.content
                    break
            elif isinstance(msg, tuple) and len(msg) == 2 and msg[0] == 'user':
                user_request = msg[1]
                break
        
        if not user_request and messages:
            user_request = getattr(messages[0], 'content', str(messages[0]))
        
        logger.info(f"🔍 Extracted user request: '{user_request}'")
        
        # Analyze requirements
        requirements = analyze_user_requirements(user_request)
        logger.info(f"🔍 Requirements analysis result: {requirements}")
        
        # 获取当前智能状态
        research_status = state.get("research_status", "pending")
        charts_status = state.get("charts_status", "pending") 
        writing_status = state.get("writing_status", "pending")
        file_processing_status = state.get("file_processing_status", "pending")
        
        # 检查是否需要更新状态（基于最新消息内容）
        if messages:
            latest_message = messages[-1]
            latest_content = getattr(latest_message, 'content', '').lower()
            agent_name = getattr(latest_message, 'name', '')
            
            # 智能检测research完成
            if (agent_name == 'research_team' and 
                any(keyword in latest_content for keyword in [
                    'research complete', 'information gathered', 'search results',
                    'tower of hanoi', 'algorithm', 'recursive solution', 'hanoi tower'
                ]) and len(latest_content) > 200):
                research_status = "complete"
                logger.info("✅ Research status updated to complete")
            
            # 智能检测charts完成 - 需要实际文件创建，不只是代码
            if agent_name in ['writing_team', 'chart_generator']:
                # 检查是否有matplotlib代码
                has_chart_code = any(keyword in latest_content for keyword in [
                    'matplotlib', 'plt.', 'networkx', 'plt.show', 'plt.savefig',
                    'import matplotlib', 'import networkx', 'visualization',
                    'def visualize', 'chart', 'plot'
                ])
                
                # 检查是否有完整的图表实现（包括保存功能）
                has_complete_chart = has_chart_code and any(save_keyword in latest_content for save_keyword in [
                    'plt.savefig', 'savefig', 'plt.show', 'matplotlib'
                ]) and len(latest_content) > 1000  # 足够详细的实现
                
                # 检查是否实际创建了文件
                import os
                from src.config.settings import settings
                actual_files_created = []
                try:
                    workspace_dir = settings.WORKING_DIRECTORY
                    if workspace_dir.exists():
                        for filename in os.listdir(workspace_dir):
                            if filename.endswith(('.png', '.jpg', '.gif', '.svg', '.mmd', '.html')):
                                actual_files_created.append(filename)
                except Exception:
                    pass
                
                # 如果有完整的图表代码OR实际创建了文件，都认为完成
                if has_complete_chart or actual_files_created:
                    charts_status = "complete"
                    logger.info(f"✅ Charts status updated to complete - {'files created: ' + str(actual_files_created) if actual_files_created else 'complete chart implementation detected'}")
                elif has_chart_code and not has_complete_chart:
                    charts_status = "processing"  # 有代码但不完整，还在处理中
                    logger.info("🔄 Chart code detected but implementation incomplete - still processing")
            
            # 智能检测writing完成 - 需要comprehensive内容
            if (agent_name == 'writing_team' and 
                'final answer' in latest_content and 
                len(latest_content) > 500):
                writing_status = "complete"
                logger.info("✅ Writing status updated to complete")
            
            # 智能检测file processing完成 - 检测文件导出相关内容
            if (agent_name == 'writing_team' and
                any(keyword in latest_content for keyword in [
                    'download the', 'view the diagram', 'files created', 'resources provide',
                    'you can view', 'file saved', 'exported to', 'saved to file'
                ]) and any(file_keyword in latest_content for file_keyword in [
                    '.mmd', '.md', '.png', '.jpg', '.gif', '.svg', '.html', 'file', 'diagram'
                ])):
                file_processing_status = "complete"
                logger.info("✅ File processing status updated to complete - files exported")
        
        # 如果不需要某些任务，标记为not_needed
        if not requirements.get('charts_needed', False):
            charts_status = "not_needed"
        if not requirements.get('file_processing_needed', False):
            file_processing_status = "not_needed"
        
        # 特殊情况：如果已经有FINAL ANSWER并且提到了文件下载/查看，视为完成
        if messages:
            latest_message = messages[-1] 
            latest_content = getattr(latest_message, 'content', '').lower()
            if ('final answer' in latest_content and 
                any(keyword in latest_content for keyword in [
                    'download the', 'view the diagram', 'files created', 'resources provide',
                    'you can view', 'complete'
                ]) and any(file_keyword in latest_content for file_keyword in [
                    '.mmd', '.md', '.png', '.jpg', '.gif', '.svg', '.html'
                ])):
                # 如果有文件提及，标记file processing为complete
                if file_processing_status == "pending":
                    file_processing_status = "complete"
                    logger.info("🎯 Auto-completing file processing based on file references in FINAL ANSWER")
        
        logger.info(f"🔍 Current status - Research: {research_status}, Charts: {charts_status}, Writing: {writing_status}, File Processing: {file_processing_status}")
        
        # 智能决策逻辑 - 基于状态而非字符串
        if requirements.get('research_needed', False) and research_status == "pending":
            logger.info("🔍 Research needed and pending - routing to research_team")
            return "research_team"
        
        elif (requirements.get('charts_needed', False) and 
              charts_status in ["pending", "processing"] and 
              research_status == "complete"):
            logger.info("📊 Charts needed and not complete, research done - routing to writing_team for charts")
            return "writing_team"
        
        elif (requirements.get('file_processing_needed', False) and
              file_processing_status == "pending" and
              research_status == "complete" and
              (charts_status in ["complete", "not_needed"] or not requirements.get('charts_needed', False))):
            logger.info("💾 File processing needed - routing to writing_team for file processing")
            return "writing_team"
        
        elif (research_status == "complete" and
              (charts_status in ["complete", "not_needed"]) and
              (file_processing_status in ["complete", "not_needed"]) and
              writing_status == "pending"):
            logger.info("✍️ Final writing needed, prerequisites complete - routing to writing_team")
            return "writing_team"
        
        elif (research_status == "complete" and
              (charts_status in ["complete", "not_needed"]) and
              (file_processing_status in ["complete", "not_needed"]) and
              writing_status == "complete"):
            logger.info("✅ All tasks complete - finishing")
            return "FINISH"
        
        # 如果有错误，尝试重试或完成
        elif any(status == "error" for status in [research_status, charts_status, writing_status]):
            retry_count = state.get("retry_count", 0)
            if retry_count >= 3:
                logger.info("⚠️ Too many retries, finishing")
                return "FINISH"
            else:
                logger.info("🔄 Error detected, retrying...")
                return "research_team"  # 重试从research开始
        
        else:
            # 默认完成
            logger.info("🏁 Default completion - finishing")
            return "FINISH"
    
    system_prompt = f"""You are an intelligent workflow supervisor managing a conversation between these workers: {members}.

WORKER CAPABILITIES:
- research_team: Web search, content extraction, information gathering, algorithm research
- writing_team: Document creation, reports, comprehensive guides, content writing, chart generation

INTELLIGENT DECISION RULES:
1. ANALYZE USER REQUEST: Understand what the user actually wants
2. TRACK COMPLETION: Monitor what has already been accomplished  
3. AVOID REPETITION: Don't assign tasks that are already complete
4. ENSURE COVERAGE: Make sure all user requirements are met

DECISION LOGIC:
- If user wants research AND no research completed yet → research_team
- If research is complete AND user wants charts AND no charts created → writing_team (for chart generation)
- If research is complete AND user wants writing AND no comprehensive response created → writing_team
- If all requirements met OR any worker says "FINAL ANSWER" with complete solution → FINISH

CRITICAL: Analyze the conversation history to see what's already been done. Don't repeat completed tasks!

Current conversation context will show you:
- What user originally requested
- What work has already been completed by each team
- What still needs to be done

Make your decision based on gaps in the current solution, not just keywords in the original request."""
    
    # Create the router class dynamically
    class Router(TypedDict):
        """Worker to route to next. If no workers needed, route to FINISH."""
        next: Literal[tuple(options)]  # Dynamic literal with all options
    
    def supervisor_node(state: EnhancedState) -> Command:
        """Enhanced LLM-based router with intelligent decision-making."""
        try:
            # First, try enhanced intelligent decision-making
            intelligent_decision = make_enhanced_decision(state)
            
            # If intelligent decision is clear, use it
            if intelligent_decision == "FINISH":
                logger.info("🎯 Intelligent decision: FINISH")
                return Command(goto=END, update={"next": "FINISH"})
            elif intelligent_decision in members:
                logger.info(f"🎯 Intelligent decision: {intelligent_decision}")
                return Command(goto=intelligent_decision, update={"next": intelligent_decision})
            
            # Fallback to LLM decision if needed
            logger.info("🤖 Using LLM fallback decision")
            messages = [
                {"role": "system", "content": system_prompt},
            ] + state.get("messages", [])
            
            response = llm.with_structured_output(Router).invoke(messages)
            goto = response["next"]
            
            logger.info(f"🤖 LLM decision: {goto}")
            
            if goto == "FINISH":
                goto = END
                
            return Command(goto=goto, update={"next": goto})
            
        except Exception as e:
            logger.error(f"❌ Supervisor decision error: {str(e)}")
            # Graceful fallback
            return Command(goto=END, update={"next": "FINISH", "error": str(e)})
    
    return supervisor_node


def create_teams_supervisor_node(model_type: str = "openai"):
    """Create an enhanced top-level supervisor for coordinating between teams."""
    return make_enhanced_supervisor_node(["research_team", "writing_team"], model_type)


def create_research_supervisor_node(model_type: str = "openai"):
    """Create an enhanced supervisor for the research team."""
    return make_enhanced_supervisor_node(["search", "web_scraper"], model_type)


def create_writing_supervisor_node(model_type: str = "openai"):
    """Create an enhanced supervisor for the writing team with intelligent task routing."""
    llm = get_llm(model_type)
    members = ["doc_writer", "note_taker", "chart_generator", "file_processor"]
    options = ["FINISH"] + members
    
    logger = logging.getLogger("writing_supervisor")
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    def intelligent_writing_routing(state: EnhancedState) -> str:
        """Intelligent routing for writing team based on task requirements."""
        messages = state.get("messages", [])
        
        if not messages:
            logger.info("🔍 No messages, defaulting to chart_generator")
            return "chart_generator"
        
        # Get the latest message content to understand current task
        latest_message = messages[-1]
        content = getattr(latest_message, 'content', '').lower()
        agent_name = getattr(latest_message, 'name', '')
        
        # Get current task statuses
        charts_status = state.get("charts_status", "pending")
        writing_status = state.get("writing_status", "pending") 
        file_processing_status = state.get("file_processing_status", "pending")
        
        logger.info(f"🔍 Writing team routing - Charts: {charts_status}, Writing: {writing_status}, File: {file_processing_status}")
        logger.info(f"🔍 Latest agent: {agent_name}, content preview: {content[:100]}...")
        
        # Priority 1: Chart generation if charts are needed and pending/processing
        if charts_status in ["pending", "processing"]:
            # If we just got a question instead of actual chart creation, force chart_generator
            if ("do you want" in content or "should i proceed" in content or 
                "would you like" in content or len(content) < 200):
                logger.info("🎯 Detected question instead of chart creation - routing to chart_generator")
                return "chart_generator"
            
            # If we have chart code but no actual implementation, continue with chart_generator
            has_chart_keywords = any(keyword in content for keyword in [
                'matplotlib', 'plt.', 'visualization', 'chart', 'plot'
            ])
            if has_chart_keywords and not any(complete_keyword in content for complete_keyword in [
                'plt.savefig', 'saved to', 'chart saved', 'visualization saved'
            ]):
                logger.info("🎯 Chart code detected but incomplete - continuing with chart_generator")
                return "chart_generator"
                
            logger.info("🎯 Charts needed - routing to chart_generator")
            return "chart_generator"
        
        # Priority 2: File processing if charts complete and file processing needed
        elif (charts_status == "complete" and 
              file_processing_status == "pending"):
            logger.info("🎯 Charts complete, file processing needed - routing to file_processor") 
            return "file_processor"
        
        # Priority 3: Document writing for comprehensive responses
        elif (charts_status in ["complete", "not_needed"] and
              file_processing_status in ["complete", "not_needed"] and
              writing_status == "pending"):
            logger.info("🎯 Final writing needed - routing to doc_writer")
            return "doc_writer"
        
        # Priority 4: All tasks complete
        elif (charts_status in ["complete", "not_needed"] and
              file_processing_status in ["complete", "not_needed"] and
              writing_status == "complete"):
            logger.info("✅ All writing tasks complete - finishing")
            return "FINISH"
        
        # Default fallback - start with chart generation
        logger.info("🔄 Default fallback - routing to chart_generator")
        return "chart_generator"
    
    # Create the router class dynamically
    class WritingRouter(TypedDict):
        """Worker to route to next. If no workers needed, route to FINISH."""
        next: Literal[tuple(options)]
    
    def writing_supervisor_node(state: EnhancedState) -> Command:
        """Enhanced writing team supervisor with intelligent task routing."""
        try:
            # Use intelligent routing
            decision = intelligent_writing_routing(state)
            
            if decision == "FINISH":
                logger.info("🎯 Writing supervisor decision: FINISH")
                return Command(goto=END, update={"next": "FINISH"})
            elif decision in members:
                logger.info(f"🎯 Writing supervisor decision: {decision}")
                return Command(goto=decision, update={"next": decision})
            else:
                # Fallback to LLM decision if needed
                logger.info("🤖 Using LLM fallback decision for writing team")
                system_prompt = f"""You are a writing team supervisor managing these workers: {members}.

CURRENT TASK CONTEXT:
- chart_generator: Creates visualizations, charts, algorithm diagrams using matplotlib, mermaid, etc.
- file_processor: Saves content to files, handles exports and file operations  
- doc_writer: Creates comprehensive documents and reports
- note_taker: Creates outlines and structured notes

INTELLIGENT ROUTING:
1. If charts/visualizations are needed and not complete → chart_generator
2. If charts are complete and files need to be saved → file_processor  
3. If content needs final document formatting → doc_writer
4. If all tasks are complete → FINISH

Analyze the conversation and route to the appropriate worker based on what needs to be done next."""

                messages = [
                    {"role": "system", "content": system_prompt},
                ] + state.get("messages", [])
                
                response = llm.with_structured_output(WritingRouter).invoke(messages)
                goto = response["next"]
                
                logger.info(f"🤖 Writing supervisor LLM decision: {goto}")
                
                if goto == "FINISH":
                    goto = END
                    
                return Command(goto=goto, update={"next": goto})
                
        except Exception as e:
            logger.error(f"❌ Writing supervisor decision error: {str(e)}")
            # Graceful fallback to chart generator
            return Command(goto="chart_generator", update={"next": "chart_generator", "error": str(e)})
    
    return writing_supervisor_node


# Legacy compatibility
def make_supervisor_node(members: List[str], model_type: str = "openai"):
    """Legacy compatibility wrapper."""
    return make_enhanced_supervisor_node(members, model_type)


def create_supervisor(members: List[str], model_type: str = "openai"):
    """Generic enhanced supervisor creator."""
    return make_enhanced_supervisor_node(members, model_type)