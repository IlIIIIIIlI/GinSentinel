# Tower of Hanoi Solution Flowchart

```mermaid

graph TD;
    Start(Determine number of disks);
    Move1[Move the top n-1 disks from Source to Auxiliary];
    Move2[Move the nth disk from Source to Destination];
    Move3[Move the n-1 disks from Auxiliary to Destination];
    End[Repeat above steps until all disks are moved];
    Start --> Move1;
    Move1 --> Move2;
    Move2 --> Move3;
    Move3 --> End;

```

## How to view:
1. Copy the .mmd file content to [Mermaid Live Editor](https://mermaid.live)
2. Or use a markdown viewer that supports Mermaid (like GitHub, GitLab, or VS Code with Mermaid extension)
