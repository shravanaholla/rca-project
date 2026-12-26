import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data
import numpy as np

class ServiceAnomalyGNN(nn.Module):
    """
    Graph Neural Network for RCA (Root Cause Analysis)
    
    Functions:
    1. Anomaly Detection - detects abnormal trace patterns
    2. Root Cause Identification - identifies which service caused failure
    3. Bottleneck Prediction - predicts which service will be slow
    """
    
    def __init__(self, num_node_features=3, hidden_dim=64):
        super(ServiceAnomalyGNN, self).__init__()
        
        # Residual projection preserves node-specific signals against GNN over-smoothing
        self.self_proj = nn.Linear(num_node_features, hidden_dim)
        
        # GCN layers for learning service embeddings
        self.gcn1 = GCNConv(num_node_features, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        
        # GAT layer for attention-based root cause identification
        self.gat = GATConv(hidden_dim, hidden_dim, heads=4, concat=False)
        
        # Anomaly detection head (autoencoder reconstruction)
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim // 4, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        # Root cause classifier
        self.root_cause_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)  # Binary: normal=0, anomaly=1
        )
        
        # Bottleneck predictor
        self.bottleneck_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)  # Score for bottleneck likelihood
        )
    
    def forward(self, x, edge_index, batch=None):
        """
        x: node features [num_nodes, num_features]
        edge_index: graph edges [2, num_edges]
        batch: batch assignment for graph-level tasks
        
        Returns:
        - node_embeddings: learned representation of each service
        - anomaly_scores: likelihood each service is anomalous [0, 1]
        - bottleneck_scores: likelihood each service will be bottleneck [0, 1]
        """
        
        # Keep raw node signal via residual projection (prevents over-smoothing on small graphs)
        x_raw = x
        x_self = F.relu(self.self_proj(x_raw))
        
        # Graph convolution layers
        x = self.gcn1(x_raw, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        
        x = self.gcn2(x, edge_index)
        x = F.relu(x) + x_self
        
        # Attention layer for root cause identification (contrasts self vs neighborhood)
        x_attn = self.gat(x, edge_index)
        
        # Anomaly detection via autoencoder
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        
        # Anomaly score: map reconstruction error from [0, inf) -> [0, 1)
        # 0 reconstruction error = 0.0 (normal); higher error approaches 1.0 (anomalous)
        reconstruction_error = torch.norm(x - reconstructed, p=2, dim=1, keepdim=True)
        anomaly_scores = 1.0 - torch.exp(-reconstruction_error)
        
        # Root cause identification: contrast node's own signal against attention context
        combined = torch.cat([x_self, x_attn], dim=1)
        root_cause_logits = self.root_cause_head(combined)
        root_cause_scores = torch.sigmoid(root_cause_logits)
        
        # Bottleneck prediction: focus on node-specific latency/resource pressure
        bottleneck_logits = self.bottleneck_head(x_self)
        bottleneck_scores = torch.sigmoid(bottleneck_logits)
        
        return {
            'node_embeddings': x,
            'reconstructed': reconstructed,
            'anomaly_scores': anomaly_scores,
            'root_cause_scores': root_cause_scores,
            'bottleneck_scores': bottleneck_scores,
            'reconstruction_error': reconstruction_error
        }


class NormalProfileBuilder:
    """
    Learns what 'normal' behavior looks like from historical traces
    Uses statistical approach to establish baseline metrics
    """
    
    def __init__(self):
        self.normal_latencies = {}
        self.normal_error_rates = {}
        self.normal_span_counts = {}
        self.latency_std = {}
        self.error_rate_std = {}
    
    def fit(self, service_metrics):
        """
        Learn normal behavior from training traces
        
        service_metrics: {
            'order-service': [latencies], 
            'payment-service': [latencies],
            'user-service': [latencies]
        }
        """
        for service, metrics in service_metrics.items():
            latencies = metrics.get('latencies', [])
            error_rates = metrics.get('error_rates', [])
            span_counts = metrics.get('span_counts', [])
            
            if latencies:
                self.normal_latencies[service] = np.mean(latencies)
                self.latency_std[service] = np.std(latencies)
            
            if error_rates:
                self.normal_error_rates[service] = np.mean(error_rates)
                self.error_rate_std[service] = np.std(error_rates)
            
            if span_counts:
                self.normal_span_counts[service] = np.mean(span_counts)
    
    def get_baseline(self, service):
        """Get baseline metrics for a service"""
        return {
            'latency': self.normal_latencies.get(service, 100),
            'error_rate': self.normal_error_rates.get(service, 0.01),
            'latency_std': self.latency_std.get(service, 50)
        }


def create_graph_data(feature_matrix, edges):
    """
    Convert extracted traces into PyTorch Geometric graph format
    
    feature_matrix: {service: [avg_latency, error_rate, avg_spans]}
    edges: set of (caller, callee) tuples
    
    Returns: torch_geometric.data.Data object
    """
    
    # Create service to index mapping
    services = list(feature_matrix.keys())
    service_to_idx = {svc: idx for idx, svc in enumerate(services)}
    
    # Convert features to tensor
    features = []
    for service in services:
        features.append(feature_matrix[service])
    
    node_features = torch.tensor(features, dtype=torch.float32)
    
    # Convert edges to tensor
    edge_list = []
    for caller, callee in edges:
        if caller in service_to_idx and callee in service_to_idx:
            edge_list.append([service_to_idx[caller], service_to_idx[callee]])
    
    if edge_list:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    else:
        # If no edges, create self-loops
        edge_index = torch.tensor([list(range(len(services))), 
                                   list(range(len(services)))], dtype=torch.long)
    
    # Create graph data
    data = Data(
        x=node_features,
        edge_index=edge_index,
        num_nodes=len(services)
    )
    
    # Store service mapping for interpretation
    data.service_to_idx = service_to_idx
    data.idx_to_service = {v: k for k, v in service_to_idx.items()}
    
    return data
