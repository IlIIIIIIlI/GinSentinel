#!/usr/bin/env python3
"""Quick test of the fixed hierarchical workflow."""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.workflows.hierarchical_workflow import run_hierarchical_workflow

def test_fixed_workflow():
    """Test the fixed workflow with proper reporting."""
    print("🧪 Testing Fixed Enhanced Hierarchical Workflow...")
    
    query = "show me how to solve hanoi tower using python, create some charts"
    
    print(f"📝 Query: {query}")
    print("🔄 Running workflow with fixed reporting...")
    
    try:
        final_result = run_hierarchical_workflow(query, model_type="openai")
        
        print(f"\n✅ Final result: {final_result[:200]}...")
        
        # Check if files were created in workspace
        import os
        workspace_dir = "workspace"
        if os.path.exists(workspace_dir):
            files = os.listdir(workspace_dir)
            print(f"\n📁 Files in workspace: {files}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_fixed_workflow()