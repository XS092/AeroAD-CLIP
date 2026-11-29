# gct.py
"""
GCT (Granularity-Consistent Tuning) module.

Builds a bank of anomaly prototypes from patch features and, at inference
time, nudges the normal anchor toward each prototype via SLERP. The resulting
per-patch similarity deltas are fused by cross-prototype consistency and added
to the base anomaly map to sharpen it.
"""

import torch
import torch.nn.functional as F
import numpy as np


def slerp(v0, v1, alpha):
    """Spherical linear interpolation between two vectors (normalized internally)."""
    v0 = F.normalize(v0, dim=-1)
    v1 = F.normalize(v1, dim=-1)
    dot = torch.clamp((v0 * v1).sum(), -1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    if sin_theta.abs() < 1e-6:
        return v0
    return (torch.sin((1 - alpha) * theta) / sin_theta * v0
            + torch.sin(alpha * theta) / sin_theta * v1)


class PrototypeBank:
    """
    Holds the 16 anomaly prototypes and produces the consistency-fused
    delta map given patch features and anchors. The prototype can be obtained in the checkpoints RELEASE of AeroAD-CLIP
    """

    def __init__(self, prototypes, alpha=0.5):
        """
        Args:
            prototypes: [K, dim] tensor (already normalized or raw)
            alpha: SLERP interpolation ratio
        """
        self.prototypes = F.normalize(prototypes, dim=-1)
        self.alpha = alpha
        self.num_prototypes = self.prototypes.shape[0]

    @classmethod
    def from_file(cls, path, alpha=0.5, device='cpu'):
        prototypes = torch.load(path, map_location=device)
        return cls(prototypes, alpha=alpha)

    def compute_delta(self, patch_features, normal_anchor, anomaly_anchor):
        """
        Compute the consistency-weighted delta map.

        Args:
            patch_features: [P, dim]  (single image, one layer)
            normal_anchor:  [dim]
            anomaly_anchor: [dim]
        Returns:
            delta_fused: [P] numpy array
        """
        P = patch_features.shape[0]
        P_norm = F.normalize(patch_features, dim=-1)

        if normal_anchor.dim() == 2 and normal_anchor.shape[0] == 1:
            normal_anchor = normal_anchor.squeeze(0)
        if anomaly_anchor.dim() == 2 and anomaly_anchor.shape[0] == 1:
            anomaly_anchor = anomaly_anchor.squeeze(0)

        anchor_norm = normal_anchor.norm()
        normal_n = F.normalize(normal_anchor.unsqueeze(0), dim=-1).squeeze(0)
        anomaly_n = F.normalize(anomaly_anchor.unsqueeze(0), dim=-1).squeeze(0)

        s_n = F.cosine_similarity(
            P_norm, normal_n.unsqueeze(0).unsqueeze(0), dim=-1
        ).squeeze(0)
        sim_anomaly = F.cosine_similarity(
            P_norm, anomaly_n.unsqueeze(0).unsqueeze(0), dim=-1
        ).squeeze(0)

        all_deltas = []
        for k in range(self.num_prototypes):
            aligned = slerp(normal_n, self.prototypes[k], self.alpha)
            aligned = aligned / (aligned.norm() + 1e-8) * anchor_norm

            sim_aligned = F.cosine_similarity(
                P_norm, aligned.unsqueeze(0).unsqueeze(0), dim=-1
            ).squeeze(0)
            all_deltas.append((sim_aligned - s_n).cpu().numpy())

        all_deltas = np.array(all_deltas)                  # [K, P]
        consistency = (all_deltas > 0).sum(0) / float(self.num_prototypes)
        delta_fused = all_deltas.mean(0) * consistency     # [P]
        return delta_fused

    def fuse_with_base(self, H_base, delta_fused, gamma=0.1, threshold=0.0):
        """
        Add the normalized delta to the base anomaly map, then clip.

        Args:
            H_base: [P] numpy, base anomaly scores in [0, 1]
            delta_fused: [P] numpy, output of compute_delta
            gamma: fusion weight
            threshold: values below this are zeroed after fusion
        Returns:
            H_hat: [P] numpy
        """
        delta_norm = delta_fused / (np.abs(delta_fused).max() + 1e-8)
        H_hat = np.clip(H_base + gamma * delta_norm, 0.0, 1.0)
        if threshold > 0:
            H_hat = H_hat.copy()
            H_hat[H_hat < threshold] = 0.0
        return H_hat


def compute_prototypes(features, k=16, seed=0):
    """
    Cluster patch features into k prototypes (used to build the prototype bank).

    Args:
        features: [N, dim] tensor of patch features collected offline
        k: number of clusters
        seed: random seed for k-means
    Returns:
        prototypes: [k, dim] tensor
    """
    from sklearn.cluster import KMeans

    x = features.detach().cpu().numpy() if torch.is_tensor(features) else features
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    km.fit(x)
    return torch.from_numpy(km.cluster_centers_).float()