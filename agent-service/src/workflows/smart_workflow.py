"""智能工作流实现 - 使用状态驱动的agent完成检测"""

from typing import Literal, List, Optional
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

from src.agents.research_agents import create_search_node, create_web_scraper_node
from src.agents.writing_agents import create_doc_writing_node, create_note_taking_node
from src.agents.chart_agents import create_chart_generating_node
from src.agents.file_agents import create_file_processor_node
from src.config.settings import settings


class SmartAgentState(TypedDict):
    """智能状态管理 - 基于明确的完成状态而非字符串解析"""
    # 用户输入
    user_query: str
    messages: List[HumanMessage]
    
    # 任务状态追踪
    research_status: Literal["pending", "processing", "complete", "error"]
    charts_status: Literal["pending", "processing", "complete", "error", "not_needed"]
    writing_status: Literal["pending", "processing", "complete", "error"]
    file_processing_status: Literal["pending", "processing", "complete", "error", "not_needed"]
    
    # 任务结果
    research_data: str
    chart_files: List[str]
    documents_created: List[str]
    final_result: str
    
    # 需求检测
    research_needed: bool
    charts_needed: bool
    writing_needed: bool
    file_processing_needed: bool
    
    # 错误处理
    error_message: str
    retry_count: int


def analyze_requirements(query: str) -> dict:
    """分析用户需求"""
    requirements = settings.analyze_user_requirements(query)
    return {
        "research_needed": requirements.get("research_needed", False),
        "charts_needed": requirements.get("charts_needed", False), 
        "writing_needed": requirements.get("writing_needed", False),
        "file_processing_needed": requirements.get("file_processing_needed", False),
    }


def smart_research_node(state: SmartAgentState) -> SmartAgentState:
    """智能研究节点 - 明确标记完成状态"""
    try:
        # 执行研究任务
        search_agent = create_search_node("openai")
        result = search_agent({"messages": [HumanMessage(content=state["user_query"])]})
        
        research_data = result["messages"][-1].content if result["messages"] else ""
        
        return {
            "research_status": "complete",
            "research_data": research_data,
            "messages": [HumanMessage(content=research_data, name="research_agent")]
        }
    except Exception as e:
        return {
            "research_status": "error",
            "error_message": f"Research failed: {str(e)}",
            "retry_count": state.get("retry_count", 0) + 1
        }


def smart_chart_node(state: SmartAgentState) -> SmartAgentState:
    """智能图表节点 - 基于实际文件创建判断完成"""
    try:
        # 准备图表输入
        chart_input = f"Create charts for: {state['user_query']}\n\nResearch data:\n{state.get('research_data', '')}"
        
        chart_agent = create_chart_generating_node("openai")
        result = chart_agent({"messages": [HumanMessage(content=chart_input)]})
        
        # 检查实际创建的文件
        import os
        workspace_dir = settings.WORKING_DIRECTORY
        chart_files = []
        
        # 检查常见的图表文件
        for filename in os.listdir(workspace_dir):
            if filename.endswith(('.png', '.jpg', '.gif', '.svg', '.mmd', '.html')):
                chart_files.append(filename)
        
        chart_content = result["messages"][-1].content if result["messages"] else ""
        
        return {
            "charts_status": "complete",
            "chart_files": chart_files,
            "messages": state.get("messages", []) + [HumanMessage(content=chart_content, name="chart_agent")]
        }
    except Exception as e:
        return {
            "charts_status": "error", 
            "error_message": f"Chart creation failed: {str(e)}",
            "retry_count": state.get("retry_count", 0) + 1
        }


def smart_writing_node(state: SmartAgentState) -> SmartAgentState:
    """智能写作节点 - 生成最终结果"""
    try:
        # 整合所有结果
        content_parts = []
        
        if state.get("research_data"):
            content_parts.append(f"## Research Results\n{state['research_data']}")
        
        if state.get("chart_files"):
            content_parts.append(f"## Charts Created\n" + 
                               "\n".join(f"- {file}" for file in state["chart_files"]))
        
        final_result = "\n\n".join(content_parts)
        
        if not final_result:
            # 如果没有其他内容，直接基于查询生成回答
            writing_agent = create_doc_writing_node("openai")
            result = writing_agent({"messages": [HumanMessage(content=state["user_query"])]})
            final_result = result["messages"][-1].content if result["messages"] else ""
        
        return {
            "writing_status": "complete",
            "final_result": final_result,
            "messages": state.get("messages", []) + [HumanMessage(content=f"FINAL ANSWER\n\n{final_result}", name="writing_agent")]
        }
    except Exception as e:
        return {
            "writing_status": "error",
            "error_message": f"Writing failed: {str(e)}",
            "retry_count": state.get("retry_count", 0) + 1
        }


def smart_completion_router(state: SmartAgentState) -> str:
    """智能完成路由 - 基于状态字段而非字符串判断"""
    
    # 检查是否有错误需要处理
    if (state.get("research_status") == "error" or 
        state.get("charts_status") == "error" or 
        state.get("writing_status") == "error"):
        if state.get("retry_count", 0) >= 3:
            return "FINISH"  # 重试次数过多，结束
        # 可以实现重试逻辑
    
    # 检查研究状态
    if state.get("research_needed", False) and state.get("research_status") != "complete":
        return "research"
    
    # 检查图表状态
    if (state.get("charts_needed", False) and 
        state.get("research_status") == "complete" and 
        state.get("charts_status") != "complete"):
        return "charts"
    
    # 检查写作状态
    if (state.get("research_status") == "complete" and
        (not state.get("charts_needed", False) or state.get("charts_status") == "complete") and
        state.get("writing_status") != "complete"):
        return "writing"
    
    # 所有任务完成
    if (state.get("writing_status") == "complete" or
        (not state.get("research_needed", False) and 
         not state.get("charts_needed", False) and 
         not state.get("writing_needed", False))):
        return "FINISH"
    
    # 默认返回研究
    return "research"


def create_smart_workflow(model_type: str = "openai"):
    """创建智能工作流"""
    
    def initialize_state(state: SmartAgentState) -> SmartAgentState:
        """初始化状态"""
        user_query = state.get("user_query", "")
        requirements = analyze_requirements(user_query)
        
        return {
            "user_query": user_query,
            "messages": state.get("messages", []),
            "research_status": "pending",
            "charts_status": "not_needed" if not requirements["charts_needed"] else "pending",
            "writing_status": "pending", 
            "file_processing_status": "not_needed",
            **requirements,
            "research_data": "",
            "chart_files": [],
            "documents_created": [],
            "final_result": "",
            "error_message": "",
            "retry_count": 0
        }
    
    # 创建工作流图
    workflow = StateGraph(SmartAgentState)
    
    # 添加节点
    workflow.add_node("initialize", initialize_state)
    workflow.add_node("research", smart_research_node)
    workflow.add_node("charts", smart_chart_node) 
    workflow.add_node("writing", smart_writing_node)
    
    # 设置入口点
    workflow.add_edge(START, "initialize")
    
    # 添加条件边 - 基于状态的智能路由
    workflow.add_conditional_edges(
        "initialize",
        smart_completion_router,
        {
            "research": "research",
            "charts": "charts",
            "writing": "writing",
            "FINISH": END
        }
    )
    
    workflow.add_conditional_edges(
        "research",
        smart_completion_router,
        {
            "research": "research",  # 可能需要重试
            "charts": "charts",
            "writing": "writing", 
            "FINISH": END
        }
    )
    
    workflow.add_conditional_edges(
        "charts",
        smart_completion_router,
        {
            "charts": "charts",  # 可能需要重试
            "writing": "writing",
            "FINISH": END
        }
    )
    
    workflow.add_conditional_edges(
        "writing", 
        smart_completion_router,
        {
            "writing": "writing",  # 可能需要重试
            "FINISH": END
        }
    )
    
    return workflow.compile()


def run_smart_workflow(user_query: str, model_type: str = "openai"):
    """运行智能工作流"""
    print(f"🚀 Starting smart workflow for: {user_query}")
    
    workflow = create_smart_workflow(model_type)
    
    # 初始状态
    initial_state = {
        "user_query": user_query,
        "messages": [HumanMessage(content=user_query)]
    }
    
    step_count = 0
    for step in workflow.stream(initial_state, {"recursion_limit": 20}):
        step_count += 1
        
        print(f"\n🔄 Step {step_count}:")
        for key, value in step.items():
            if key == "messages":
                continue  # 跳过冗长的消息
            
            # 显示状态变化
            if "status" in key:
                print(f"  📊 {key}: {value}")
            elif key in ["chart_files", "research_data", "final_result"]:
                if value:
                    preview = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                    print(f"  📄 {key}: {preview}")
            elif key in ["error_message", "retry_count"] and value:
                print(f"  ⚠️  {key}: {value}")
        
        yield step
    
    print(f"\n🎉 Smart workflow completed in {step_count} steps!")


if __name__ == "__main__":
    # 测试智能工作流
    query = "show me how to solve hanoi tower using python, using web search and create some charts, and export"
    
    for step in run_smart_workflow(query):
        pass  # 步骤已在run_smart_workflow中打印