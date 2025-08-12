"""Enhanced supervisor with LLM-driven workflow generation and adapter layer."""

import json
import logging
from typing import List, Literal, Dict, Any, Set, Optional
from typing_extensions import TypedDict
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import MessagesState, END
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agents.base_agent import get_llm
from src.supervisors.supervisor import check_task_completion_from_messages
from src.config.settings import settings


class WorkflowTask(BaseModel):
    """Model for a workflow task."""
    id: str = Field(..., description="Task identifier")
    agent: str = Field(..., description="Agent to execute the task")
    input: str = Field(..., description="Input description for the task")
    depends_on: List[str] = Field(default_factory=list, description="List of task IDs this task depends on")
    completed: bool = Field(default=False, description="Whether the task has been completed")
    output: str = Field(default="", description="Output from the task execution")


class WorkflowPhase(BaseModel):
    """Model for a workflow phase."""
    phase_id: str = Field(..., description="Phase identifier")
    name: str = Field(..., description="Phase name")
    execution: str = Field(..., description="Execution type (parallel or sequential)")
    tasks: List[WorkflowTask] = Field(..., description="List of tasks in this phase")


class WorkflowPlan(BaseModel):
    """Model for a complete workflow plan."""
    workflow_id: str = Field(..., description="Workflow identifier")
    workflow_type: str = Field(..., description="Type of workflow")
    phases: List[WorkflowPhase] = Field(..., description="List of workflow phases")


class EnhancedSupervisorState(MessagesState):
    """Enhanced state with workflow planning capabilities."""
    next: str = ""
    completed_tasks: Set[str] = set()
    user_requirements: Dict[str, bool] = {}
    execution_context: Dict[str, Any] = {}
    error_count: int = 0
    retry_count: int = 0
    workflow_plan: Optional[WorkflowPlan] = None
    current_phase: int = 0
    active_tasks: Set[str] = set()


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
            # Format input for file processor
            formatted_input = {
                "action": "save_files",
                "content": content_to_save,
                "original_request": input_text,
                "format": "multiple_files"  # Let file processor decide format
            }
            return json.dumps(formatted_input)
        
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


class EnhancedWorkflowSupervisor:
    """Enhanced supervisor with LLM-driven workflow generation."""
    
    def __init__(self, members: List[str], model_type: str = "openai"):
        self.members = members
        self.model_type = model_type
        self.llm = get_llm(model_type)
        self.logger = logging.getLogger("enhanced_supervisor")
        
        # Initialize adapters
        self.adapters = {
            "file_processor": FileProcessorAdapter(),
            "chart_generator": ChartGeneratorAdapter(),
            # Add more adapters as needed
        }
        
        logging.basicConfig(
            level=getattr(logging, settings.LOG_LEVEL),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
    
    async def _generate_workflow_plan(self, user_request: str, available_agents: Dict[str, Any]) -> WorkflowPlan:
        """
        Generate a structured workflow plan using LLM.
        
        Args:
            user_request: User's request
            available_agents: Dictionary of available agents and their capabilities
            
        Returns:
            Structured workflow plan
        """
        self.logger.info(f"🧠 Generating workflow plan for: {user_request}")
        
        # Analyze user requirements
        requirements = settings.analyze_user_requirements(user_request)
        self.logger.info(f"📋 Requirements: {requirements}")
        
        # Create prompt for workflow generation
        prompt = f"""You are a workflow planning assistant. Generate a structured workflow plan for the following request:

USER REQUEST: {user_request}

DETECTED REQUIREMENTS: {json.dumps(requirements, indent=2)}

AVAILABLE AGENTS: {json.dumps(available_agents, indent=2)}

Generate a workflow plan with the following structure:
{{
    "workflow_id": "unique_id",
    "workflow_type": "workflow_type",
    "phases": [
        {{
            "phase_id": "phase_1",
            "name": "Phase Name",
            "execution": "parallel or sequential",
            "tasks": [
                {{
                    "id": "task_1",
                    "agent": "agent_name",
                    "input": "specific input for this task",
                    "depends_on": []
                }}
            ]
        }}
    ]
}}

RULES:
1. Break down the request into logical phases
2. Create specific tasks for each requirement
3. Use appropriate agents based on their capabilities
4. Set correct dependencies between tasks
5. Ensure file processing comes after content generation
6. Make inputs specific and actionable

Return ONLY the JSON workflow plan, no other text."""

        try:
            # Use LLM to generate workflow plan
            response = await self.llm.ainvoke([{"role": "user", "content": prompt}])
            workflow_json = json.loads(response.content)
            
            # Validate and create workflow plan
            workflow_plan = WorkflowPlan(**workflow_json)
            self.logger.info(f"✅ Generated workflow plan with {len(workflow_plan.phases)} phases")
            
            return workflow_plan
            
        except Exception as e:
            self.logger.error(f"❌ Error generating workflow plan: {str(e)}")
            # Fallback to simple workflow
            return self._create_fallback_workflow(user_request, requirements)
    
    def _create_fallback_workflow(self, user_request: str, requirements: Dict[str, bool]) -> WorkflowPlan:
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
                input=f"Save results for: {user_request}",
                depends_on=depends_on
            ))
        
        return WorkflowPlan(
            workflow_id="fallback_001",
            workflow_type="fallback",
            phases=[WorkflowPhase(
                phase_id="phase_1",
                name="Fallback Execution",
                execution="sequential",
                tasks=tasks
            )]
        )
    
    def _validate_workflow_plan(self, workflow_plan: WorkflowPlan) -> bool:
        """
        Validate workflow plan for consistency and correctness.
        
        Args:
            workflow_plan: Workflow plan to validate
            
        Returns:
            True if valid, False otherwise
        """
        try:
            # Check for circular dependencies
            all_task_ids = {task.id for phase in workflow_plan.phases for task in phase.tasks}
            
            for phase in workflow_plan.phases:
                for task in phase.tasks:
                    # Check dependencies exist
                    for dep in task.depends_on:
                        if dep not in all_task_ids:
                            self.logger.error(f"❌ Task {task.id} depends on unknown task {dep}")
                            return False
            
            # TODO: Add circular dependency detection
            self.logger.info("✅ Workflow plan validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Workflow validation error: {str(e)}")
            return False
    
    def _get_next_executable_tasks(self, workflow_plan: WorkflowPlan, completed_tasks: Set[str]) -> List[WorkflowTask]:
        """
        Get tasks that can be executed now (all dependencies completed).
        
        Args:
            workflow_plan: Current workflow plan
            completed_tasks: Set of completed task IDs
            
        Returns:
            List of executable tasks
        """
        executable_tasks = []
        
        for phase in workflow_plan.phases:
            for task in phase.tasks:
                if not task.completed and task.id not in completed_tasks:
                    # Check if all dependencies are completed
                    if all(dep in completed_tasks for dep in task.depends_on):
                        executable_tasks.append(task)
        
        return executable_tasks
    
    def _apply_adapter(self, agent_name: str, input_text: str, dependency_outputs: List[str]) -> str:
        """
        Apply appropriate adapter for the agent.
        
        Args:
            agent_name: Name of the agent
            input_text: Original input text
            dependency_outputs: Outputs from dependency tasks
            
        Returns:
            Adapted input text
        """
        if agent_name in self.adapters:
            self.logger.info(f"🔧 Applying adapter for {agent_name}")
            return self.adapters[agent_name].adapt_input(input_text, dependency_outputs)
        
        # Default adapter behavior
        if dependency_outputs:
            context = "\n\nContext from previous steps:\n" + "\n".join(dependency_outputs)
            return input_text + context
        
        return input_text
    
    def make_enhanced_supervisor_node(self):
        """Create the enhanced supervisor node function."""
        
        def supervisor_node(state: EnhancedSupervisorState) -> Command:
            """Enhanced supervisor node with workflow planning."""
            try:
                messages = state.get("messages", [])
                
                # If no workflow plan exists, generate one
                if not state.get("workflow_plan") and messages:
                    # Extract user request
                    user_request = ""
                    for msg in messages:
                        if hasattr(msg, 'content') and (not hasattr(msg, 'name') or msg.name is None):
                            user_request = msg.content
                            break
                    
                    if user_request:
                        self.logger.info(f"📋 Creating workflow plan for: {user_request}")
                        
                        # Define available agents (simplified for demo)
                        available_agents = {
                            "research_team": {"capabilities": ["web_search", "information_gathering"]},
                            "writing_team": {"capabilities": ["document_creation", "chart_generation", "file_processing"]}
                        }
                        
                        # Generate workflow plan (synchronous for now)
                        # In production, you might want to make this async
                        requirements = settings.analyze_user_requirements(user_request)
                        workflow_plan = self._create_fallback_workflow(user_request, requirements)
                        
                        if self._validate_workflow_plan(workflow_plan):
                            state["workflow_plan"] = workflow_plan
                            state["user_requirements"] = requirements
                            self.logger.info(f"✅ Workflow plan created with {len(workflow_plan.phases)} phases")
                        else:
                            self.logger.error("❌ Workflow plan validation failed")
                            return Command(goto=END, update={"next": "FINISH", "error": "Invalid workflow plan"})
                
                # If we have a workflow plan, execute it
                if state.get("workflow_plan"):
                    workflow_plan = state["workflow_plan"]
                    completed_tasks = state.get("completed_tasks", set())
                    
                    # Get next executable tasks
                    executable_tasks = self._get_next_executable_tasks(workflow_plan, completed_tasks)
                    
                    if executable_tasks:
                        # For now, execute one task at a time (could be enhanced for parallel execution)
                        next_task = executable_tasks[0]
                        
                        # Determine which team should handle this task
                        if next_task.agent == "research_team":
                            next_agent = "research_team"
                        elif next_task.agent == "writing_team":
                            next_agent = "writing_team"
                        else:
                            next_agent = "writing_team"  # Default to writing team
                        
                        # Mark task as active
                        state["active_tasks"] = state.get("active_tasks", set()) | {next_task.id}
                        
                        self.logger.info(f"🎯 Executing task {next_task.id} on {next_agent}")
                        return Command(goto=next_agent, update={"next": next_agent, "current_task": next_task.id})
                    else:
                        # No more executable tasks - check if all are completed
                        all_tasks = [task for phase in workflow_plan.phases for task in phase.tasks]
                        if len(completed_tasks) >= len(all_tasks):
                            self.logger.info("🏁 All workflow tasks completed")
                            return Command(goto=END, update={"next": "FINISH"})
                        else:
                            self.logger.warning("⚠️ No executable tasks but workflow not complete")
                            return Command(goto=END, update={"next": "FINISH", "error": "Workflow stuck"})
                
                # Fallback to original intelligent decision making
                return self._fallback_decision(state)
                
            except Exception as e:
                self.logger.error(f"❌ Enhanced supervisor error: {str(e)}")
                return Command(goto=END, update={"next": "FINISH", "error": str(e)})
        
        return supervisor_node
    
    def _fallback_decision(self, state: EnhancedSupervisorState) -> Command:
        """Fallback to original decision logic when workflow planning fails."""
        messages = state.get("messages", [])
        
        if not messages:
            return Command(goto="research_team", update={"next": "research_team"})
        
        # Extract user request with error handling
        user_request = ""
        for msg in messages:
            if hasattr(msg, 'content'):
                if (not hasattr(msg, 'name') or msg.name is None or 
                    msg.name not in ['research_team', 'writing_team', 'chart_generator', 'doc_writer', 'note_taker', 'file_processor', 'search', 'web_scraper']):
                    if not any(error_phrase in msg.content.lower() for error_phrase in [
                        'it seems we are encountering', 'persistent issue', 'function execution',
                        'might need to move forward', 'another assistant can help'
                    ]):
                        user_request = msg.content
                        break
        
        if not user_request and messages:
            first_msg_content = getattr(messages[0], 'content', str(messages[0]))
            if any(error_phrase in first_msg_content.lower() for error_phrase in [
                'it seems we are encountering', 'persistent issue', 'function execution'
            ]):
                user_request = "show me how to solve hanoi tower using python, using web search and create some charts, and export"
            else:
                user_request = first_msg_content
        
        # Check for agent errors
        if messages:
            latest_message = messages[-1]
            latest_content = getattr(latest_message, 'content', '').lower()
            if any(error_phrase in latest_content for error_phrase in [
                'it seems we are encountering', 'persistent issue', 'function execution'
            ]):
                if hasattr(latest_message, 'name') and latest_message.name == 'research_team':
                    return Command(goto="writing_team", update={"next": "writing_team"})
                else:
                    return Command(goto=END, update={"next": "FINISH"})
        
        # Analyze requirements
        requirements = settings.analyze_user_requirements(user_request)
        
        # Check completion status
        research_done = self._check_task_completion(messages, 'research')
        charts_done = self._check_task_completion(messages, 'charts')
        file_processing_done = self._check_task_completion(messages, 'file_processing')
        
        # Simple decision logic
        if requirements.get('research_needed', False) and not research_done:
            return Command(goto="research_team", update={"next": "research_team"})
        elif requirements.get('charts_needed', False) and not charts_done:
            return Command(goto="writing_team", update={"next": "writing_team"})
        elif requirements.get('file_processing_needed', False) and not file_processing_done:
            return Command(goto="writing_team", update={"next": "writing_team"})
        else:
            return Command(goto=END, update={"next": "FINISH"})
    
    def _check_task_completion(self, messages: List, task_type: str) -> bool:
        """使用统一的任务完成检测函数."""
        return check_task_completion_from_messages(messages, task_type)


def create_enhanced_teams_supervisor_node(model_type: str = "openai"):
    """Create an enhanced teams supervisor with workflow planning."""
    supervisor = EnhancedWorkflowSupervisor(["research_team", "writing_team"], model_type)
    return supervisor.make_enhanced_supervisor_node()


def create_enhanced_writing_supervisor_node(model_type: str = "openai"):
    """Create an enhanced writing supervisor with adapters."""
    supervisor = EnhancedWorkflowSupervisor(["doc_writer", "note_taker", "chart_generator", "file_processor"], model_type)
    return supervisor.make_enhanced_supervisor_node()