"""Chart generation and Python execution tools."""

import os
import datetime
from typing import Annotated, List, Dict, Any

# 在导入matplotlib之前设置backend - 这是关键！
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')  # 确保使用非交互式backend

from langchain_core.tools import tool
from langchain_experimental.utilities import PythonREPL

# Warning: This executes code locally, which can be unsafe when not sandboxed
repl = PythonREPL()

# Ensure workspace directory exists
workspace_dir = os.path.join(os.getcwd(), 'workspace')
os.makedirs(workspace_dir, exist_ok=True)


@tool
def python_repl_tool(
    code: Annotated[str, "The python code to execute to generate your chart."],
) -> str:
    """Use this to execute python code. If you want to see the output of a variable,
    you should print it out with `print(...)`. This is visible to the user.
    
    Warning: This tool executes arbitrary Python code which can be unsafe.
    Only use in trusted environments.
    """
    try:
        result = repl.run(code)
    except BaseException as e:
        return f"Failed to execute. Error: {repr(e)}"
    
    result_str = f"Successfully executed:\n```python\n{code}\n```\nStdout: {result}"
    return (
        result_str + "\n\nIf you have completed all tasks, respond with FINAL ANSWER."
    )


@tool
def create_chart(
    chart_type: Annotated[str, "Type of chart: 'line', 'bar', 'pie', 'scatter', 'histogram', 'box'"],
    data: Annotated[Dict[str, Any], "Chart data - format depends on chart type"],
    title: Annotated[str, "Chart title"] = "Chart",
    x_label: Annotated[str, "X-axis label"] = "X",
    y_label: Annotated[str, "Y-axis label"] = "Y",
    filename: Annotated[str, "Filename to save the chart (without extension)"] = None,
) -> str:
    """Create various types of charts using matplotlib and save to workspace."""
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{chart_type}_chart_{timestamp}"
    
    code = f"""
import os
# 设置matplotlib backend为非交互式
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

# Set up the figure
plt.figure(figsize=(10, 6))

# Chart data
data = {data}
chart_type = '{chart_type}'

# Create different types of charts
if chart_type == 'line':
    x_data = data.get('x', list(range(len(data.get('y', [])))))
    y_data = data.get('y', [])
    plt.plot(x_data, y_data, marker='o', linewidth=2, markersize=6)
    plt.xlabel('{x_label}')
    plt.ylabel('{y_label}')
    plt.grid(True, alpha=0.3)

elif chart_type == 'bar':
    x_data = data.get('categories', list(range(len(data.get('values', [])))))
    y_data = data.get('values', [])
    colors = data.get('colors', plt.cm.Set3(np.arange(len(y_data))))
    bars = plt.bar(x_data, y_data, color=colors)
    plt.xlabel('{x_label}')
    plt.ylabel('{y_label}')
    # Add value labels on bars
    for bar, value in zip(bars, y_data):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(y_data)*0.01,
                f'{{value}}', ha='center', va='bottom')

elif chart_type == 'pie':
    labels = data.get('labels', [f'Item {{i+1}}' for i in range(len(data.get('values', [])))])
    values = data.get('values', [])
    colors = data.get('colors', plt.cm.Set3(np.arange(len(values))))
    wedges, texts, autotexts = plt.pie(values, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.axis('equal')

elif chart_type == 'scatter':
    x_data = data.get('x', [])
    y_data = data.get('y', [])
    colors = data.get('colors', 'blue')
    sizes = data.get('sizes', 50)
    plt.scatter(x_data, y_data, c=colors, s=sizes, alpha=0.7)
    plt.xlabel('{x_label}')
    plt.ylabel('{y_label}')
    plt.grid(True, alpha=0.3)

elif chart_type == 'histogram':
    values = data.get('values', [])
    bins = data.get('bins', 10)
    plt.hist(values, bins=bins, alpha=0.7, edgecolor='black')
    plt.xlabel('{x_label}')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)

elif chart_type == 'box':
    datasets = data.get('datasets', [[]])
    labels = data.get('labels', [f'Dataset {{i+1}}' for i in range(len(datasets))])
    plt.boxplot(datasets, labels=labels)
    plt.xlabel('{x_label}')
    plt.ylabel('{y_label}')
    plt.grid(True, alpha=0.3)

# Set title and layout
plt.title('{title}', fontsize=14, pad=20)
plt.tight_layout()

# Save to workspace directory
save_path = os.path.join('workspace', '{filename}.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Chart saved to: {{save_path}}")
plt.close('all')  # Clean up to prevent memory issues
# 不调用 plt.show() - 这会导致GUI问题
"""
    return python_repl_tool.invoke({"code": code})


@tool
def create_mermaid_diagram(
    diagram_type: Annotated[str, "Type of diagram: 'flowchart', 'sequence', 'gantt', 'pie', 'gitgraph'"],
    diagram_code: Annotated[str, "Mermaid diagram code"],
    title: Annotated[str, "Diagram title"] = "Diagram",
    filename: Annotated[str, "Filename to save (without extension)"] = None,
) -> str:
    """Create Mermaid diagrams and save both the code and rendered version."""
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"mermaid_{diagram_type}_{timestamp}"
    
    code = f"""
import os

# Mermaid diagram code
mermaid_code = '''
{diagram_code}
'''

# Save mermaid code to file
mermaid_file = os.path.join('workspace', '{filename}.mmd')
with open(mermaid_file, 'w', encoding='utf-8') as f:
    f.write(mermaid_code)
print(f"Mermaid code saved to: {{mermaid_file}}")

# Also save as markdown for easy viewing
markdown_content = f'''# {title}

```mermaid
{{mermaid_code}}
```

## How to view:
1. Copy the .mmd file content to [Mermaid Live Editor](https://mermaid.live)
2. Or use a markdown viewer that supports Mermaid (like GitHub, GitLab, or VS Code with Mermaid extension)
'''

markdown_file = os.path.join('workspace', '{filename}.md')
with open(markdown_file, 'w', encoding='utf-8') as f:
    f.write(markdown_content)
print(f"Markdown file with diagram saved to: {{markdown_file}}")
"""
    return python_repl_tool.invoke({"code": code})


@tool
def create_algorithm_visualization(
    algorithm_name: Annotated[str, "Name of the algorithm to visualize"],
    algorithm_data: Annotated[Dict[str, Any], "Algorithm parameters and data"],
    filename: Annotated[str, "Filename to save (without extension)"] = None,
) -> str:
    """Create step-by-step visualizations for various algorithms."""
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{algorithm_name.lower().replace(' ', '_')}_visualization_{timestamp}"
    
    if algorithm_name.lower() == 'tower of hanoi':
        n_disks = algorithm_data.get('n_disks', 3)
        code = f"""
import os
# 设置matplotlib backend为非交互式
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def solve_hanoi(n, source, target, auxiliary, moves):
    if n == 1:
        moves.append((1, source, target))
        return
    solve_hanoi(n - 1, source, auxiliary, target, moves)
    moves.append((n, source, target))
    solve_hanoi(n - 1, auxiliary, target, source, moves)

def draw_hanoi_state(ax, pegs, title, step_num):
    ax.clear()
    ax.set_xlim(0, 4)
    ax.set_ylim(0, {n_disks} + 2)
    ax.set_aspect('equal')
    ax.set_title(f'Step {{step_num}}: {{title}}', fontsize=10)
    
    # Draw pegs
    for i, peg_name in enumerate(['A', 'B', 'C']):
        x_pos = i + 1
        ax.plot([x_pos, x_pos], [0.5, {n_disks} + 1], 'k-', linewidth=3)
        ax.text(x_pos, 0.2, peg_name, ha='center', fontsize=12, fontweight='bold')
    
    # Draw disks
    for peg_idx, disks in enumerate(pegs):
        for disk_idx, disk_size in enumerate(disks):
            x_center = peg_idx + 1
            y_center = disk_idx + 1
            width = disk_size * 0.15 + 0.2
            height = 0.15
            
            rect = patches.Rectangle(
                (x_center - width/2, y_center - height/2),
                width, height,
                facecolor=plt.cm.Set3(disk_size),
                edgecolor='black',
                linewidth=1
            )
            ax.add_patch(rect)
            ax.text(x_center, y_center, str(disk_size), ha='center', va='center', 
                   fontweight='bold', fontsize=8)
    
    ax.set_xticks([])
    ax.set_yticks([])

# Generate solution
moves = []
solve_hanoi({n_disks}, 'A', 'C', 'B', moves)

# Initial state
pegs = [list(range({n_disks}, 0, -1)), [], []]

# Create visualization
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Tower of Hanoi Solution ({n_disks} disks)', fontsize=16, fontweight='bold')

# Show initial state
draw_hanoi_state(axes[0, 0], pegs, 'Initial State', 0)

# Show first 7 moves
for i, (disk, source_name, target_name) in enumerate(moves[:7]):
    source_idx = ord(source_name) - ord('A')
    target_idx = ord(target_name) - ord('A')
    
    disk_to_move = pegs[source_idx].pop()
    pegs[target_idx].append(disk_to_move)
    
    row, col = (i + 1) // 4, (i + 1) % 4
    if row < 2 and col < 4:
        draw_hanoi_state(axes[row, col], pegs, f'Move disk {{disk}} from {{source_name}} to {{target_name}}', i + 1)

plt.tight_layout()

save_path = os.path.join('workspace', '{filename}.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Algorithm visualization saved to: {{save_path}}")
plt.close('all')  # Clean up
# 不调用 plt.show() - 这会导致GUI问题

# Save steps as text
steps_text = "Tower of Hanoi Solution Steps:\\n"
for i, (disk, source, target) in enumerate(moves):
    steps_text += f"Step {{i+1}}: Move disk {{disk}} from {{source}} to {{target}}\\n"

steps_file = os.path.join('workspace', '{filename}_steps.txt')
with open(steps_file, 'w') as f:
    f.write(steps_text)
print(f"Solution steps saved to: {{steps_file}}")
"""
    elif algorithm_name.lower() in ['bubble sort', 'selection sort', 'insertion sort']:
        array = algorithm_data.get('array', [64, 34, 25, 12, 22, 11, 90])
        code = f"""
import os
# 设置matplotlib backend为非交互式
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def visualize_sorting_algorithm(arr, algorithm='{algorithm_name.lower()}'):
    steps = []
    arr = arr.copy()
    
    if algorithm == 'bubble sort':
        n = len(arr)
        for i in range(n):
            for j in range(0, n - i - 1):
                steps.append((arr.copy(), j, j + 1, 'comparing'))
                if arr[j] > arr[j + 1]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
                    steps.append((arr.copy(), j, j + 1, 'swapped'))
    
    elif algorithm == 'selection sort':
        n = len(arr)
        for i in range(n):
            min_idx = i
            for j in range(i + 1, n):
                steps.append((arr.copy(), i, j, 'finding_min'))
                if arr[j] < arr[min_idx]:
                    min_idx = j
            if min_idx != i:
                arr[i], arr[min_idx] = arr[min_idx], arr[i]
                steps.append((arr.copy(), i, min_idx, 'swapped'))
    
    return steps

# Generate sorting steps
array = {array}
steps = visualize_sorting_algorithm(array)

# Create visualization
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
fig.suptitle(f'{{algorithm_name.title()}} Visualization', fontsize=16, fontweight='bold')

def draw_array(ax, arr, highlight_indices=[], title="", step_num=0):
    ax.clear()
    ax.set_xlim(-0.5, len(arr) - 0.5)
    ax.set_ylim(0, max(arr) + 10)
    ax.set_title(f'Step {{step_num}}: {{title}}', fontsize=10)
    
    colors = ['lightblue'] * len(arr)
    for idx in highlight_indices:
        if idx < len(colors):
            colors[idx] = 'red'
    
    bars = ax.bar(range(len(arr)), arr, color=colors, edgecolor='black')
    for i, v in enumerate(arr):
        ax.text(i, v + 1, str(v), ha='center', va='bottom', fontweight='bold')
    
    ax.set_xticks(range(len(arr)))
    ax.set_xlabel('Index')
    ax.set_ylabel('Value')

# Show initial state and first few steps
draw_array(axes[0, 0], array, [], 'Initial Array', 0)

for i, (arr_state, idx1, idx2, action) in enumerate(steps[:7]):
    row, col = (i + 1) // 4, (i + 1) % 4
    if row < 2 and col < 4:
        title = f'{{action.replace("_", " ").title()}} indices {{idx1}}, {{idx2}}'
        draw_array(axes[row, col], arr_state, [idx1, idx2], title, i + 1)

plt.tight_layout()

save_path = os.path.join('workspace', '{filename}.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Sorting algorithm visualization saved to: {{save_path}}")
plt.close('all')  # Clean up
# 不调用 plt.show() - 这会导致GUI问题
"""
    else:
        code = f"""
print("Algorithm '{{algorithm_name}}' visualization not yet implemented.")
print("Available algorithms: Tower of Hanoi, Bubble Sort, Selection Sort, Insertion Sort")
"""
    
    return python_repl_tool.invoke({"code": code})


# Export tools
__all__ = ["python_repl_tool", "create_chart", "create_mermaid_diagram", "create_algorithm_visualization"]