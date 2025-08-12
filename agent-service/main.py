"""Enhanced main entry point for the multi-agent system."""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config.settings import settings
from src.workflows.simple_workflow import run_simple_workflow
from src.workflows.hierarchical_workflow import run_hierarchical_workflow
from src.workflows.smart_workflow import run_smart_workflow


def print_banner():
    """Print enhanced welcome banner."""
    print("=" * 70)
    print("    Enhanced Multi-Agent System - LangGraph Implementation")
    print("    🚀 Now with intelligent supervision and better decision-making")
    print("=" * 70)
    print()


def validate_setup():
    """Validate that the system is properly set up."""
    print("🔍 Validating enhanced setup...")
    
    try:
        settings.validate_api_keys()
        print("✅ API keys validated")
    except ValueError as e:
        print(f"❌ {e}")
        print("Please set your API keys in the .env file")
        return False
    
    # Check working directory
    if not settings.WORKING_DIRECTORY.exists():
        settings.WORKING_DIRECTORY.mkdir(parents=True, exist_ok=True)
        print(f"✅ Created working directory: {settings.WORKING_DIRECTORY}")
    else:
        print(f"✅ Working directory exists: {settings.WORKING_DIRECTORY}")
    
    # Display enhanced configuration info
    print(f"🔧 Enhanced features loaded:")
    print(f"   • Intelligent supervision: ✅")
    print(f"   • Requirement analysis: ✅")
    print(f"   • State tracking: ✅")
    print(f"   • Max recursion limit: {settings.MAX_RECURSION_LIMIT}")
    print(f"   • Parallel execution: {settings.PARALLEL_EXECUTION}")
    
    return True


def show_menu():
    """Show the enhanced main menu."""
    print("\n📋 Available Workflows:")
    print("1. Simple Workflow (Researcher + Chart Generator)")
    print("2. 🚀 Enhanced Hierarchical Workflow (Intelligent Supervision)")
    print("3. ✨ SMART: State-Based Intelligent Workflow (No String Detection)")
    print("4. Run Tests")
    print("5. 📊 Show Configuration Details")
    print("6. Exit")
    print()


def run_new_simple_example():
    """Run the new clean simple workflow based on official best practices."""
    print("\n🎯 Running NEW Clean Simple Workflow...")
    print("------------------------------------------------------------")
    print("🔥 FEATURES:")
    print("   ✨ Flat graph structure (no nested supervisors)")
    print("   ✨ Unified state management")
    print("   ✨ Simple routing logic")
    print("   ✨ Fixed matplotlib issues")
    print("   ✨ Easy to configure and extend")
    print("------------------------------------------------------------")
    
    query = input("Enter your request (or press Enter for default): ").strip()
    if not query:
        query = "show me how to solve hanoi tower using python, using web search and create some charts, and export"
    
    print(f"\n📝 Query: {query}")
    print("\n🔄 Processing with clean architecture...")
    
    try:
        step_count = 0
        final_result = ""
        
        for step in run_new_simple_workflow(query, model_type="openai"):
            step_count += 1
            
            if "error" in step:
                print(f"❌ Error in step {step_count}: {step['error']}")
                break
            
            # Display step info
            step_name = list(step.keys())[0] if step else "unknown"
            print(f"\n🔄 Step {step_count}: {step_name}")
            
            # Show step details
            step_data = step.get(step_name, {})
            if "messages" in step_data and step_data["messages"]:
                latest_message = step_data["messages"][-1]
                if hasattr(latest_message, 'content'):
                    content = latest_message.content
                    content_preview = content[:150] + "..." if len(content) > 150 else content
                    print(f"💬 输出: {content_preview}")
                    
                    if "FINAL ANSWER" in content or "final answer" in content.lower():
                        final_result = content
            
            if "completed" in step_data:
                print(f"✅ 已完成: {step_data['completed']}")
        
        if final_result:
            save_result(final_result, query, "new_simple")
        
        print(f"\n🎉 新的简单工作流完成！总步骤: {step_count}")
        
    except Exception as e:
        print(f"❌ Error during new simple workflow: {str(e)}")
    
    print("\nPress Enter to continue...")
    input()


def run_simple_example():
    print("\n🚀 Running Simple Workflow Example...")
    print("-" * 50)
    
    query = input("Enter your request (or press Enter for default): ").strip()
    if not query:
        query = "Research the latest developments in quantum computing and create a summary chart."
    
    print(f"\n📝 Query: {query}")
    print("\n🔄 Processing...")
    
    try:
        final_result = ""
        for step in run_simple_workflow(query, model_type="openai"):
            if step:
                for key, value in step.items():
                    if key == "messages" and value:
                        latest_message = value[-1]
                        agent_name = latest_message.name if hasattr(latest_message, 'name') and latest_message.name else 'system'
                        print(f"  [{key}] {agent_name}: ")
                        content = latest_message.content[:200] + "..." if len(latest_message.content) > 200 else latest_message.content
                        print(f"    {content}")
                        
                        if "FINAL ANSWER" in latest_message.content:
                            final_result = latest_message.content
                    else:
                        print(f"  [{key}]: {value}")
                print("  " + "-" * 50)
        
        if final_result:
            save_result(final_result, query, "simple")
        
        print("✅ Simple workflow completed!")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def run_smart_workflow_example():
    """Run the smart state-based workflow example."""
    print("\n✨ Running SMART State-Based Workflow...")
    print("-" * 60)
    print("🔥 SMART FEATURES:")
    print("   ✨ State-driven completion detection (no string parsing)")
    print("   ✨ Automatic agent progression based on task status")
    print("   ✨ Intelligent routing with Command navigation")
    print("   ✨ Real file/result validation")
    print("   ✨ Built-in error handling and retry logic")
    print("   ✨ Clear separation of concerns")
    print("-" * 60)
    
    query = input("Enter your request (or press Enter for default): ").strip()
    if not query:
        query = "show me how to solve hanoi tower using python, using web search and create some charts, and export"
    
    print(f"\n📝 Query: {query}")
    print("\n🔄 Processing with smart state management...")
    
    try:
        final_result = ""
        step_count = 0
        
        for step in run_smart_workflow(query, model_type="openai"):
            step_count += 1
            
            # Extract final result if available
            if step and isinstance(step, dict):
                for node_name, node_data in step.items():
                    if isinstance(node_data, dict) and "final_result" in node_data:
                        if node_data["final_result"]:
                            final_result = node_data["final_result"]
        
        if final_result:
            save_result(final_result, query, "smart_workflow")
        
        print(f"\n🎉 Smart workflow completed！总步骤: {step_count}")
        print(f"\n✨ Smart workflow advantages demonstrated:")
        print(f"   • No infinite loops (state-based completion)")
        print(f"   • No string parsing (status field detection)")
        print(f"   • Automatic agent progression")
        print(f"   • Clear error handling")
        print(f"   • Real file validation")
        
    except Exception as e:
        print(f"❌ Error during smart workflow: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\nPress Enter to continue...")
    input()


def run_enhanced_hierarchical_example():
    """Run the enhanced hierarchical workflow example."""
    print("\n🚀 Running Enhanced Hierarchical Workflow...")
    print("-" * 60)
    print("🔥 ENHANCED FEATURES:")
    print("   ✨ Intelligent supervisor decisions")
    print("   ✨ State-driven completion detection (NO string parsing)")
    print("   ✨ Smart agent progression based on status fields")
    print("   ✨ Real-time status tracking and validation") 
    print("   ✨ No more infinite loops!")
    print("   ✨ Enhanced state tracking with file verification")
    print("-" * 60)
    
    query = input("Enter your request (or press Enter for default): ").strip()
    if not query:
        query = "show me how to solve hanoi tower using python, using web search and create some charts"
    
    print(f"\n📝 Query: {query}")
    print("\n🔄 Processing with enhanced features...")
    
    try:
        final_result = ""
        step_count = 0
        last_supervisor_decision = None
        
        # Run workflow and collect detailed metrics
        final_result = run_hierarchical_workflow(query, model_type="openai")
        
        if final_result:
            save_result(final_result, query, "enhanced_hierarchical")
        
        print(f"\n✨ Enhanced Hierarchical Workflow with Detailed Reporting Completed!")
        print(f"🔍 Check the detailed execution report above for:")
        print(f"   • LangGraph node execution path")
        print(f"   • Agent performance analysis") 
        print(f"   • State transition tracking")
        print(f"   • Execution time breakdown")
        print(f"   • JSON report export")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def show_configuration_details():
    """Show detailed configuration information."""
    print("\n📊 Enhanced Configuration Details")
    print("-" * 50)
    
    print("🔧 Core Settings:")
    print(f"   • OpenAI Model: {settings.DEFAULT_LLM_MODEL}")
    print(f"   • Anthropic Model: {settings.ANTHROPIC_MODEL}")
    print(f"   • Working Directory: {settings.WORKING_DIRECTORY}")
    print(f"   • Max Recursion: {settings.MAX_RECURSION_LIMIT}")
    
    print("\n🚀 Enhanced Features:")
    print(f"   • Parallel Execution: {settings.PARALLEL_EXECUTION}")
    print(f"   • Timeout Seconds: {settings.TIMEOUT_SECONDS}")
    print(f"   • Max Retries: {settings.MAX_RETRIES}")
    print(f"   • Log Level: {settings.LOG_LEVEL}")
    print(f"   • Enable Metrics: {settings.ENABLE_METRICS}")
    
    print("\n🔍 Intelligent Analysis:")
    print("   The system can automatically detect user requirements:")
    test_request = "show me how to solve hanoi tower using python, using web search and create some charts"
    requirements = settings.analyze_user_requirements(test_request)
    print(f"   Example analysis for: '{test_request}'")
    for req, needed in requirements.items():
        status = "✅" if needed else "❌"
        print(f"     {status} {req}: {needed}")


def save_result(result: str, query: str, workflow_type: str):
    """Save workflow result to file."""
    try:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"result_{workflow_type}_{timestamp}.md"
        filepath = settings.WORKING_DIRECTORY / filename
        
        # Handle None or empty result
        if not result:
            result = "No result generated"
        elif not isinstance(result, str):
            result = str(result)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"# {workflow_type.title()} Workflow Result\n\n")
            f.write(f"**Query:** {query}\n\n")
            f.write(f"**Generated at:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Workflow Type:** {workflow_type}\n\n")
            f.write("---\n\n")
            # Safely handle string operations
            clean_result = result.replace("FINAL ANSWER\n\n", "") if "FINAL ANSWER" in result else result
            f.write(clean_result)
        
        print(f"💾 Result saved to: {filename}")
    except Exception as e:
        print(f"❌ Failed to save result: {e}")
        import traceback
        traceback.print_exc()


def run_tests():
    """Run the test suite."""
    print("\n🧪 Running Tests...")
    print("-" * 50)
    
    try:
        import subprocess
        result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], 
                              capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        print("Try running: python -m pytest tests/ -v")


def main():
    """Main entry point."""
    print_banner()
    
    if not validate_setup():
        return
    
    while True:
        show_menu()
        
        try:
            choice = input("Select an option (1-6): ").strip()
            
            if choice == "1":
                run_simple_example()
            elif choice == "2":
                run_enhanced_hierarchical_example()
            elif choice == "3":
                run_smart_workflow_example()
            elif choice == "4":
                run_tests()
            elif choice == "5":
                show_configuration_details()
            elif choice == "6":
                print("\n👋 Goodbye!")
                break
            else:
                print("❌ Invalid choice. Please select 1-6.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
        
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()