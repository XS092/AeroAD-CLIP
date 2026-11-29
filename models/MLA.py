# mla.py
"""
MLA (Multi-Level Adapter) module.

Maps CLIP text EOT embeddings (768-d) into the visual feature space (1024-d)
to produce fine-tuned normal / anomaly semantic anchors.
"""

import torch
import torch.nn as nn


class NormalAdapter(nn.Module):
    """Projects a 768-d text embedding to a 1024-d normal anchor."""

    def __init__(self, input_dim=768, hidden_dim=2048, output_dim=1024):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class AnomalyAdapter(nn.Module):
    """Projects a 768-d text embedding to a 1024-d anomaly anchor."""

    def __init__(self, input_dim=768, hidden_dim=2048, output_dim=1024):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class MLAModule(nn.Module):
    """Wraps both adapters and exposes anchor projection plus save/load."""

    def __init__(self, input_dim=768, hidden_dim=2048, output_dim=1024):
        super().__init__()
        self.normal_adapter = NormalAdapter(input_dim, hidden_dim, output_dim)
        self.anomaly_adapter = AnomalyAdapter(input_dim, hidden_dim, output_dim)

    def forward(self, t_normal, t_anomaly):
        return self.normal_adapter(t_normal), self.anomaly_adapter(t_anomaly)

    def save(self, path):
        torch.save({
            'normal_adapter': self.normal_adapter.state_dict(),
            'anomaly_adapter': self.anomaly_adapter.state_dict(),
        }, path)

    def load(self, path, device='cpu'):
        ck = torch.load(path, map_location=device)
        self.normal_adapter.load_state_dict(ck['normal_adapter'])
        self.anomaly_adapter.load_state_dict(ck['anomaly_adapter'])
        return self