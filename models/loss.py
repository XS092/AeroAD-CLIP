# loss.py
"""
The loss functions of each modolue used in AeroAD-CLIP.

Including the category cross-entropy loss and DICE loss used by MLA, as well as the cross-entropy loss, DICE loss and anchor orthogonality loss of the SAQ module. The RMSE loss used in the GCT autoencoder will be presented in the Python file of the autoencoder.

"""

import torch
import torch.nn as nn

class TopKAnomalyLoss(nn.Module):
    def __init__(self, k_ratio=0.01):
        super().__init__()
        self.k_ratio = k_ratio

    def forward(self, patch_features, ta, tn, y_img):
        B, num_patches, dim = patch_features.shape

        ta_norm = ta.unsqueeze(1)  # [1, 1, dim]
        tn_norm = tn.unsqueeze(1)  # [1, 1, dim]

        sim_anomaly = F.cosine_similarity(patch_features, ta_norm, dim=-1)
        sim_normal = F.cosine_similarity(patch_features, tn_norm, dim=-1)

        anomaly_scores = sim_anomaly - sim_normal  # [B, num_patches]

        # Top-K
        k = max(1, int(num_patches * self.k_ratio))
        topk_scores, _ = torch.topk(anomaly_scores, k, dim=-1)
        topk_mean = topk_scores.mean(dim=-1)  # [B]

 
        logits = torch.stack([-topk_mean, topk_mean], dim=-1)  # [B, 2]

        L_cls = F.cross_entropy(logits, y_img)
        return L_cls

class SegLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma =  2.0
        self.cosine_sim = nn.CosineSimilarity(dim=-1)

    def forward(self, patch_features, ta_norm, tn_norm, GT):
        B, num_patches, dim = patch_features.shape
        ta_norm = ta_norm.unsqueeze(1)  
        tn_norm = tn_norm.unsqueeze(1)  
        sim_anomaly = F.cosine_similarity(patch_features, ta_norm, dim=-1)  
        sim_normal = F.cosine_similarity(patch_features, tn_norm, dim=-1)    
        anomaly_scores = sim_anomaly - sim_normal  
        anomaly_scores = anomaly_scores.reshape(B, 37, 37).unsqueeze(1) 
        anomaly_scores = F.interpolate(anomaly_scores, size=(1024, 1024), mode='bilinear').squeeze(1)  
        anomaly_scores = torch.sigmoid(anomaly_scores * 10)  
        anomaly_scores = torch.clamp(anomaly_scores, 0, 1)  

        has_anomaly = (GT.sum(dim=(1, 2)) > 0).float()  # [B]
        is_normal = 1 - has_anomaly  # [B]

        eps = 1e-6
        p = torch.clamp(anomaly_scores, eps, 1 - eps)  # [B, 1024, 1024]
        p_flat = p.view(B, -1)  # [B, 1024*1024]
        y_flat = GT.view(B, -1)  # [B, 1024*1024]
  
        intersection = (p_flat * y_flat).sum(dim=-1)  # [B]
        union = p_flat.sum(dim=-1) + y_flat.sum(dim=-1)  # [B]
        dice = (2.0 * intersection + 1) / (union + 1)  # [B]
        L_dice = (1 - dice) * has_anomaly  # [B]，正常样本贡献0

        L_mse = (p_flat ** 2).mean(dim=-1) * is_normal  # [B]，异常样本贡献0
    
        L_seg = L_dice.mean() + 0.3 * L_mse.mean()

        return L_seg

class SAQ_TopKAnomalyLoss(nn.Module):

    def __init__(self, k_ratio=0.01, temperature=0.07):
        super().__init__()
        self.k_ratio = k_ratio
        self.temperature = temperature

    def forward(self, H_mqa, y_img):

        B, N = H_mqa.shape
        k = max(1, int(N * self.k_ratio))


        topk_scores, _ = torch.topk(H_mqa, k, dim=-1)  # [B, k]
        S_img = topk_scores.mean(dim=-1)               # [B]


        logits = torch.stack([1 - S_img, S_img], dim=-1)  # [B, 2]
        L_cls = F.cross_entropy(logits, y_img)

        return L_cls

class SAQ_SegLoss(nn.Module):

    def __init__(self, scale=10.0):
        super().__init__()
        self.scale = scale

    def forward(self, H_mqa, GT):

        B = H_mqa.shape[0]


        # [B, 1369] → [B, 37, 37] → [B, 1, 37, 37] → [B, 1024, 1024]
        H_map = H_mqa.reshape(B, 37, 37).unsqueeze(1)  # [B, 1, 37, 37]
        H_map = F.interpolate(
            H_map,
            size=(1024, 1024),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # [B, 1024, 1024]


 
        anomaly_scores = torch.sigmoid(H_map * self.scale)
        anomaly_scores = torch.clamp(anomaly_scores, 0, 1)


        has_anomaly = (GT.sum(dim=(1, 2)) > 0).float()  # [B]
        is_normal = 1 - has_anomaly                     # [B]


        eps = 1e-6
        p = torch.clamp(anomaly_scores, eps, 1 - eps)
        p_flat = p.view(B, -1)      # [B, 1024*1024]
        y_flat = GT.view(B, -1)     # [B, 1024*1024]

        intersection = (p_flat * y_flat).sum(dim=-1)  # [B]
        union = p_flat.sum(dim=-1) + y_flat.sum(dim=-1)  # [B]
        dice = (2.0 * intersection + eps) / (union + eps)  # [B]
        L_dice = (1 - dice) * has_anomaly  

        L_mse = (p_flat ** 2).mean(dim=-1) * is_normal  # 异常样本贡献0

        L_seg = L_dice.mean() + 0.3 * L_mse.mean()

        return L_seg

class MQA_orth_Loss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, tq):
        
        tq_norm = F.normalize(tq, dim=-1)  # [B, 4, dim]

        sim_matrix = torch.bmm(tq_norm, tq_norm.transpose(1, 2))  # [B, 4, 4]

        
        target = torch.eye(4, device=tq.device).unsqueeze(0)  # [1, 4, 4]
        target = target.expand(tq.size(0), -1, -1)  # [B, 4, 4]

        L_orth = F.mse_loss(sim_matrix, target)

        return L_orth