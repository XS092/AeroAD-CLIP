# saq.py
"""
SAQ (Semantic Anchor Queries) module.

A set of learnable queries that refine the anomaly anchor per layer. Each layer
has its own self-attention and cross-attention block; queries are updated
iteratively through the visual feature pyramid and used as layer-specific
anomaly anchors.
"""

import torch
import torch.nn as nn


class SAQ(nn.Module):
    """
    Multi-layer learnable query module.

    Modes:
        'full'    : iterate per layer (self-attention + cross-attention)
        'no_iter' : use query_init directly for every layer, no iteration
    """

    def __init__(self, dim=1024, num_queries=4, num_heads=8, layers=(6, 12, 18, 24)):
        super().__init__()
        self.dim = dim
        self.num_queries = num_queries
        self.layers = list(layers)

        self.query_init = nn.Parameter(torch.randn(num_queries, dim) * 0.02)

        self.self_attns = nn.ModuleDict({
            str(l): nn.MultiheadAttention(dim, num_heads, batch_first=True)
            for l in self.layers
        })
        self.cross_attns = nn.ModuleDict({
            str(l): nn.MultiheadAttention(dim, num_heads, batch_first=True)
            for l in self.layers
        })
        self.norms = nn.ModuleDict({
            str(l): nn.ModuleList([nn.LayerNorm(dim), nn.LayerNorm(dim)])
            for l in self.layers
        })

        self.register_buffer(
            'layer_weights',
            torch.tensor([0.1, 0.25, 0.4, 0.25])
        )

    def forward(self, visual_features_dict, mode='full'):
        """
        Args:
            visual_features_dict: {layer: [B, num_patches, dim]}
            mode: 'full' or 'no_iter'
        Returns:
            anchors_dict: {layer: [B, num_queries, dim]}
        """
        B = next(iter(visual_features_dict.values())).shape[0]
        anchors_dict = {}

        if mode == 'no_iter':
            q = self.query_init.unsqueeze(0).expand(B, -1, -1)
            for l in self.layers:
                anchors_dict[l] = q
            return anchors_dict

        q = self.query_init.unsqueeze(0).expand(B, -1, -1)
        for l in self.layers:
            visual_features = visual_features_dict[l]
            self_attn = self.self_attns[str(l)]
            cross_attn = self.cross_attns[str(l)]
            norm1, norm2 = self.norms[str(l)]

            q_self, _ = self_attn(q, q, q)
            q = norm1(q + q_self)
            q_cross, _ = cross_attn(q, visual_features, visual_features)
            q = norm2(q + q_cross)
            anchors_dict[l] = q

        return anchors_dict