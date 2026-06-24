# Graph Neural Network (GNN) Architecture

This document visually explains how the internal "brain" of the RCA project works. You can use the diagram below to explain the GNN flow to your mentor.

## GNN Block Diagram

```mermaid
graph TD
    %% Styling Classes
    classDef input fill:#e1f5fe,stroke:#0277bd,stroke-width:2px,color:#000
    classDef conv fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#000
    classDef advanced fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000
    classDef head fill:#ffebee,stroke:#c62828,stroke-width:3px,color:#000
    classDef output fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#000

    %% 1. Input Stage
    subgraph Input ["1. Input Features & Graph Data"]
        F["Microservice Features<br>(Latency, Errors, Spans)"]:::input
        E["Edge Index<br>(Service API Calls / Dependencies)"]:::input
    end

    %% 2. Graph Convolutions
    subgraph GraphConv ["2. Context Building (GCN)"]
        GCN1["GCN Layer 1<br>(Extracts 64-dim features)"]:::conv
        GCN2["GCN Layer 2<br>(Refines 64-dim features)"]:::conv
    end

    %% 3. Advanced Analysis
    subgraph AdvExtraction ["3. Advanced Graph Analysis"]
        GAT["GAT Layer (Graph Attention)<br>4 Attention Heads<br>Learns which neighbor caused the error"]:::advanced
        
        subgraph Autoencoder ["Autoencoder (Finds Anomalies)"]
            Enc["Encoder<br>64 → 32 → 16 dimensions"]:::advanced
            Dec["Decoder<br>16 → 32 → 64 dimensions"]:::advanced
        end
    end

    %% 4. Classification Heads
    subgraph Heads ["4. Classification Heads (The Brain's Outputs)"]
        H1["HEAD 1: Anomaly Head<br>Calculates Reconstruction Error"]:::head
        H2["HEAD 2: Root Cause Head<br>Combines GCN + GAT Embeddings"]:::head
        H3["HEAD 3: Bottleneck Head<br>Analyzes High Latency Patterns"]:::head
    end

    %% 5. Final Output
    subgraph Output ["5. Final JSON Report"]
        RCA["RCA Report Generation<br>0.0 to 1.0 Scores per Service"]:::output
    end

    %% Connections
    F --> GCN1
    E --> GCN1
    GCN1 --> GCN2
    
    GCN2 --> GAT
    E --> GAT
    
    GCN2 --> Enc
    Enc --> Dec
    
    %% To Heads
    Dec -. "Reconstruction Loss" .-> H1
    GCN2 --> H2
    GAT --> H2
    GCN2 --> H3
    
    %% To Output
    H1 --> RCA
    H2 --> RCA
    H3 --> RCA
```

---

## Detailed Explanation of the Layers (For Your Mentor)

When explaining this to your mentor, walk them through the 4 stages:

### **1. Input Features (What the AI sees)**
For every microservice, the GNN gets a mathematical array (vector) of 3 numbers:
- `[0.27]` -> Latency (Normalized 0 to 1)
- `[1.00]` -> Error Rate (0% to 100%)
- `[0.60]` -> Span count
It also gets an **Edge Index** which maps the topology (e.g., "Order calls Payment").

### **2. Context Building (GCN Layers)**
Standard neural networks look at a service in isolation. Our **Graph Convolutional Networks (GCN)** look at a service *and its neighbors*. 
* *Example:* If Order is failing, GCN looks at the edge pointing to Payment. If Payment is also failing, the GCN creates a 64-dimension mathematical embedding that links their health states together. 

### **3. Advanced Analysis (GAT & Autoencoder)**
This splits into two branches:
- **Graph Attention Network (GAT):** Uses "attention heads" to assign weight/blame. If 3 services failed but Payment started it, the GAT assigns a higher mathematical weight to Payment's connection.
- **Autoencoder:** We train the model on *normal* data perfectly. So, when anomalous data comes in, the Autoencoder fails to decode it perfectly. The difference between the input and output is the **Reconstruction Error**.

### **4. Classification Heads (The Outputs)**
The math is compressed down into three final 0-to-1 percentage scores:
1. **Anomaly Head:** Based on the autoencoder's failure to reconstruct the data. (Score `0.9` = High Anomaly)
2. **Root Cause Head:** Combines the GAT's weighted blame and the GCN's context. (Score `0.85` = This is the origin of the cascading failure)
3. **Bottleneck Head:** Specifically looks at high-latency embeddings without necessarily high error rates (Score `0.6` = Slow service).
