# Tower of Hanoi Algorithm

```mermaid

graph TD;
    A[Start: Disk Number n > 0] --> B{n == 1?};
    B -- Yes --> C[Move disk from Source to Target];
    C --> D[End];
    B -- No --> E[Reduce n by 1];
    E --> F[Call Tower of Hanoi for Source to Auxiliary];
    F --> G[Move disk from Source to Target];
    G --> H[Call Tower of Hanoi for Auxiliary to Target];
    H --> D;

```

## How to view:
1. Copy the .mmd file content to [Mermaid Live Editor](https://mermaid.live)
2. Or use a markdown viewer that supports Mermaid (like GitHub, GitLab, or VS Code with Mermaid extension)
