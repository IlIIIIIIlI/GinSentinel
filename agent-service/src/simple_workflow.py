"""
Simple Multi-Agent Workflow - Based on LangGraph Official Best Practices
扁平化图结构，清晰的状态管理，易于配置
"""

import logging
from typing import List, Literal, Dict, Any
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command

from src.agents.base_agent import get_llm
from src.config.settings import settings


# ========== 1. 简单统一的状态管理 ==========
class SimpleState(MessagesState):
    """统一状态 - 简单清晰"""
    next: str = ""
    completed: List[str] = []  # 完成的任务列表
    current_step: int = 0


# ========== 2. 集中配置管理 ==========
AGENT_CONFIG = {
    "research_agent": {
        "name": "研究员",
        "description": "网络搜索和信息收集",
        "completion_keywords": [
            "research complete", "found information", "web search results",
            "algorithm", "python solution", "recursive", "tower of hanoi"
        ]
    },
    "chart_agent": {
        "name": "图表生成器", 
        "description": "创建图表和可视化",
        "completion_keywords": [
            "chart saved", "plot saved", "visualization saved", 
            "successfully created", "animation created", "exported"
        ]
    },
    "file_agent": {
        "name": "文件处理器",
        "description": "导出和保存文件", 
        "completion_keywords": [
            "file saved", "exported to", "saved to workspace",
            "successfully exported", "file created"
        ]
    }
}


# ========== 3. 简单的任务完成检测 ==========
def is_task_completed(messages: List, task_name: str) -> bool:
    """检查任务是否完成 - 统一逻辑"""
    if not messages:
        return False
    
    # 检查最近3条消息
    recent_messages = messages[-3:]
    keywords = AGENT_CONFIG.get(task_name, {}).get("completion_keywords", [])
    
    for message in recent_messages:
        content = getattr(message, 'content', '')
        # 修复：确保content不是None
        if content is None:
            continue
        content = content.lower()
        if any(keyword in content for keyword in keywords):
            return True
    
    return False


# ========== 4. 简单路由器 - 核心决策逻辑 ==========
def simple_router(state: SimpleState) -> Command:
    """简单清晰的路由逻辑"""
    logger = logging.getLogger("simple_workflow")
    messages = state.get("messages", [])
    completed = state.get("completed", [])
    
    # 分析用户需求
    if messages and not completed:
        # 安全地提取用户请求
        user_request = ""
        for msg in messages:
            if hasattr(msg, 'content') and msg.content:
                user_request = msg.content
                break
        
        if user_request:
            requirements = settings.analyze_user_requirements(user_request)
            logger.info(f"🔍 需求分析: {requirements}")
    
    # 简单的决策树
    if "research_agent" not in completed and not is_task_completed(messages, "research_agent"):
        logger.info("📚 路由到: research_agent")
        return Command(goto="research_agent")
    
    elif "chart_agent" not in completed and not is_task_completed(messages, "chart_agent"):
        logger.info("📊 路由到: chart_agent") 
        return Command(goto="chart_agent")
    
    elif "file_agent" not in completed and not is_task_completed(messages, "file_agent"):
        logger.info("💾 路由到: file_agent")
        return Command(goto="file_agent")
    
    else:
        logger.info("✅ 所有任务完成")
        return Command(goto=END)


# ========== 5. Agent节点 - 简化实现 ==========
def research_agent_node(state: SimpleState) -> Command:
    """研究agent - 简化版"""
    from src.agents.research_agents import create_search_node
    
    # 调用现有的搜索agent
    search_node = create_search_node("openai")
    result = search_node(state)
    
    # 更新完成状态
    new_completed = state.get("completed", []) + ["research_agent"]
    
    return Command(
        update={
            "messages": result.get("messages", []),
            "completed": new_completed
        },
        goto="simple_router"
    )


def chart_agent_node(state: SimpleState) -> Command:
    """图表agent - 修复matplotlib问题"""
    import matplotlib
    matplotlib.use('Agg')  # 🔧 修复GUI线程问题
    
    from src.agents.chart_agents import create_chart_generating_node
    
    # 调用现有的图表agent
    chart_node = create_chart_generating_node("openai")
    result = chart_node(state)
    
    # 更新完成状态
    new_completed = state.get("completed", []) + ["chart_agent"]
    
    return Command(
        update={
            "messages": result.get("messages", []),
            "completed": new_completed
        },
        goto="simple_router"
    )


def file_agent_node(state: SimpleState) -> Command:
    """文件agent - 简化版"""
    from src.agents.file_agents import create_file_processor_node
    
    # 调用现有的文件处理agent
    file_node = create_file_processor_node("openai")
    result = file_node(state)
    
    # 更新完成状态
    new_completed = state.get("completed", []) + ["file_agent"]
    
    return Command(
        update={
            "messages": result.get("messages", []),
            "completed": new_completed
        },
        goto="simple_router"
    )


# ========== 6. 构建简单图 ==========
def create_simple_workflow():
    """创建简单的扁平化工作流"""
    
    # 创建图
    graph = StateGraph(SimpleState)
    
    # 添加节点
    graph.add_node("simple_router", simple_router)
    graph.add_node("research_agent", research_agent_node)
    graph.add_node("chart_agent", chart_agent_node)
    graph.add_node("file_agent", file_agent_node)
    
    # 设置入口点
    graph.add_edge(START, "simple_router")
    
    return graph.compile()


# ========== 7. 运行函数 ==========
def run_simple_workflow(user_request: str, model_type: str = "openai"):
    """运行简单工作流"""
    logger = logging.getLogger("simple_workflow")
    logger.info(f"🚀 开始简单工作流")
    logger.info(f"📝 用户请求: {user_request}")
    
    # 分析需求
    requirements = settings.analyze_user_requirements(user_request)
    logger.info(f"🔍 检测到需求: {requirements}")
    
    # 创建图
    graph = create_simple_workflow()
    
    # 初始状态
    initial_state = {
        "messages": [HumanMessage(content=user_request)],
        "completed": [],
        "current_step": 0
    }
    
    # 运行工作流
    try:
        for step_num, step in enumerate(graph.stream(
            initial_state,
            {"recursion_limit": 50}  # 降低递归限制
        ), 1):
            logger.info(f"🔄 步骤 {step_num}: {list(step.keys())}")
            
            # 显示进度
            if "messages" in step.get(list(step.keys())[0], {}):
                latest_msg = step[list(step.keys())[0]]["messages"][-1]
                if hasattr(latest_msg, 'content'):
                    content_preview = latest_msg.content[:100] + "..." if len(latest_msg.content) > 100 else latest_msg.content
                    logger.info(f"💬 内容预览: {content_preview}")
            
            yield step
            
    except Exception as e:
        logger.error(f"❌ 工作流执行错误: {str(e)}")
        yield {"error": str(e)}


if __name__ == "__main__":
    # 测试
    logging.basicConfig(level=logging.INFO)
    user_query = "show me how to solve hanoi tower using python, using web search and create some charts, and export"
    
    print("🚀 启动简单工作流...")
    for step in run_simple_workflow(user_query):
        if "error" in step:
            print(f"❌ 错误: {step['error']}")
            break
        print(f"✅ 完成步骤: {list(step.keys())}")