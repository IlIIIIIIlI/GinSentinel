"""Enhanced execution reporter for LangGraph workflows with detailed metrics."""

import time
import json
from typing import Dict, List, Any
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class NodeExecution:
    """Track individual node execution details."""
    node_name: str
    start_time: float
    end_time: float = 0.0
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    agent_type: str = ""
    status: str = "running"  # running, completed, error
    error_message: str = ""
    
    @property
    def duration_ms(self) -> float:
        """Get execution duration in milliseconds."""
        if self.end_time == 0:
            return (time.time() - self.start_time) * 1000
        return (self.end_time - self.start_time) * 1000
    
    @property
    def duration_str(self) -> str:
        """Get formatted duration string."""
        duration = self.duration_ms
        if duration < 1000:
            return f"{duration:.0f}ms"
        else:
            return f"{duration/1000:.1f}s"


@dataclass 
class WorkflowExecution:
    """Track complete workflow execution."""
    workflow_name: str
    start_time: float
    end_time: float = 0.0
    total_steps: int = 0
    nodes_executed: List[NodeExecution] = field(default_factory=list)
    state_transitions: List[Dict[str, Any]] = field(default_factory=list)
    final_result: str = ""
    
    @property
    def total_duration_ms(self) -> float:
        """Get total workflow duration in milliseconds."""
        if self.end_time == 0:
            return (time.time() - self.start_time) * 1000
        return (self.end_time - self.start_time) * 1000
    
    @property
    def total_duration_str(self) -> str:
        """Get formatted total duration string."""
        duration = self.total_duration_ms
        if duration < 1000:
            return f"{duration:.0f}ms"
        else:
            return f"{duration/1000:.1f}s"


class LangGraphReporter:
    """Enhanced reporter for LangGraph workflow execution."""
    
    def __init__(self, workflow_name: str):
        self.workflow_execution = WorkflowExecution(
            workflow_name=workflow_name,
            start_time=time.time()
        )
        self.current_node: NodeExecution = None
        
    def start_node(self, node_name: str, agent_type: str = "", input_data: Dict = None):
        """Start tracking a node execution."""
        self.current_node = NodeExecution(
            node_name=node_name,
            start_time=time.time(),
            agent_type=agent_type,
            input_data=input_data or {}
        )
        
    def end_node(self, output_data: Dict = None, status: str = "completed", error_message: str = ""):
        """End tracking current node execution."""
        if self.current_node:
            self.current_node.end_time = time.time()
            self.current_node.output_data = output_data or {}
            self.current_node.status = status
            self.current_node.error_message = error_message
            self.workflow_execution.nodes_executed.append(self.current_node)
            self.current_node = None
            
    def add_state_transition(self, from_state: str, to_state: str, decision_reason: str = "", state_data: Dict = None):
        """Track state transitions."""
        transition = {
            "timestamp": time.time(),
            "from_state": from_state,
            "to_state": to_state,
            "reason": decision_reason,
            "state_data": state_data or {},
            "step": len(self.workflow_execution.state_transitions) + 1
        }
        self.workflow_execution.state_transitions.append(transition)
        
    def finish_workflow(self, final_result: str = ""):
        """Finish workflow tracking."""
        self.workflow_execution.end_time = time.time()
        self.workflow_execution.total_steps = len(self.workflow_execution.nodes_executed)
        self.workflow_execution.final_result = final_result
        
    def print_detailed_report(self):
        """Print comprehensive execution report."""
        print("\n" + "="*80)
        print(f"🚀 LANGGRAPH WORKFLOW EXECUTION REPORT")
        print("="*80)
        print(f"📋 Workflow: {self.workflow_execution.workflow_name}")
        print(f"⏱️  Total Duration: {self.workflow_execution.total_duration_str}")
        print(f"📊 Total Steps: {self.workflow_execution.total_steps}")
        print(f"🕐 Started: {datetime.fromtimestamp(self.workflow_execution.start_time).strftime('%H:%M:%S')}")
        print(f"🏁 Finished: {datetime.fromtimestamp(self.workflow_execution.end_time).strftime('%H:%M:%S')}")
        
        # Execution Path
        print(f"\n🛤️  EXECUTION PATH:")
        print("-" * 50)
        for i, node in enumerate(self.workflow_execution.nodes_executed, 1):
            status_emoji = "✅" if node.status == "completed" else "❌" if node.status == "error" else "🔄"
            agent_info = f" ({node.agent_type})" if node.agent_type else ""
            print(f"{i:2d}. {status_emoji} {node.node_name}{agent_info} - {node.duration_str}")
            if node.error_message:
                print(f"     ❌ Error: {node.error_message}")
        
        # Node Performance Analysis
        print(f"\n⚡ NODE PERFORMANCE ANALYSIS:")
        print("-" * 50)
        sorted_nodes = sorted(self.workflow_execution.nodes_executed, key=lambda x: x.duration_ms, reverse=True)
        for node in sorted_nodes:
            percentage = (node.duration_ms / self.workflow_execution.total_duration_ms) * 100
            bar_length = int(percentage / 5)  # Scale for display
            bar = "█" * bar_length + "░" * (20 - bar_length)
            print(f"{node.node_name:20s} │{bar}│ {node.duration_str:>8s} ({percentage:4.1f}%)")
            
        # State Transitions
        print(f"\n🔄 STATE TRANSITIONS:")
        print("-" * 50)
        for transition in self.workflow_execution.state_transitions:
            timestamp = datetime.fromtimestamp(transition["timestamp"]).strftime('%H:%M:%S.%f')[:-3]
            print(f"{transition['step']:2d}. [{timestamp}] {transition['from_state']} → {transition['to_state']}")
            if transition['reason']:
                print(f"     💭 Reason: {transition['reason']}")
                
        # Agent Usage Summary
        print(f"\n🤖 AGENT USAGE SUMMARY:")
        print("-" * 50)
        agent_stats = {}
        for node in self.workflow_execution.nodes_executed:
            agent_type = node.agent_type or "Unknown"
            if agent_type not in agent_stats:
                agent_stats[agent_type] = {"count": 0, "total_time": 0.0}
            agent_stats[agent_type]["count"] += 1
            agent_stats[agent_type]["total_time"] += node.duration_ms
            
        for agent_type, stats in agent_stats.items():
            avg_time = stats["total_time"] / stats["count"]
            total_time_str = f"{stats['total_time']:.0f}ms" if stats['total_time'] < 1000 else f"{stats['total_time']/1000:.1f}s"
            avg_time_str = f"{avg_time:.0f}ms" if avg_time < 1000 else f"{avg_time/1000:.1f}s"
            print(f"{agent_type:20s} │ Calls: {stats['count']:2d} │ Total: {total_time_str:>8s} │ Avg: {avg_time_str:>8s}")
            
        # Final Result Preview
        if self.workflow_execution.final_result:
            print(f"\n📄 FINAL RESULT PREVIEW:")
            print("-" * 50)
            preview = self.workflow_execution.final_result[:200] + "..." if len(self.workflow_execution.final_result) > 200 else self.workflow_execution.final_result
            print(preview)
            
        print("\n" + "="*80)
        
    def export_json_report(self, filename: str = None):
        """Export detailed report as JSON to workspace directory."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"langgraph_report_{timestamp}.json"
            
        # 确保保存到workspace目录
        from src.config.settings import settings
        import os
        filepath = os.path.join(settings.WORKING_DIRECTORY, filename)
        
        report_data = {
            "workflow_name": self.workflow_execution.workflow_name,
            "start_time": self.workflow_execution.start_time,
            "end_time": self.workflow_execution.end_time,
            "total_duration_ms": self.workflow_execution.total_duration_ms,
            "total_steps": self.workflow_execution.total_steps,
            "nodes_executed": [
                {
                    "node_name": node.node_name,
                    "agent_type": node.agent_type,
                    "duration_ms": node.duration_ms,
                    "status": node.status,
                    "error_message": node.error_message
                }
                for node in self.workflow_execution.nodes_executed
            ],
            "state_transitions": self.workflow_execution.state_transitions,
            "final_result": self.workflow_execution.final_result
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
            
        print(f"📊 Report exported to: workspace/{filename}")
        return filepath


# Global reporter instance for easy access
_current_reporter: LangGraphReporter = None

def start_workflow_reporting(workflow_name: str) -> LangGraphReporter:
    """Start workflow reporting."""
    global _current_reporter
    _current_reporter = LangGraphReporter(workflow_name)
    return _current_reporter

def get_current_reporter() -> LangGraphReporter:
    """Get current reporter instance."""
    return _current_reporter

def finish_workflow_reporting(final_result: str = ""):
    """Finish workflow reporting and print report."""
    global _current_reporter
    if _current_reporter:
        _current_reporter.finish_workflow(final_result)
        _current_reporter.print_detailed_report()
        return _current_reporter
    return None