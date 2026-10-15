"""Concept-bottleneck concentration regressor (Step 3).

Concepts = 7 element maps (one sample of the generative Step 2, or a
deterministic prediction, or the ground-truth EDS maps for the oracle) plus
their 7 per-pixel std maps across K samples (zeros for deterministic
sources). `use_sem=False` gives the strict bottleneck (concepts only).
"""
import torch
import torch.nn as nn
import timm


class ConceptRegressor(nn.Module):
    def __init__(self, use_sem=True, concept_channels=14, pretrained=True, aux_dim=0):
        super().__init__()
        self.use_sem = use_sem
        self.sem_backbone = (timm.create_model('resnet50', pretrained=pretrained, num_classes=0,
                                               global_pool='avg') if use_sem else None)
        self.concept_cnn = nn.Sequential(
            nn.Conv2d(concept_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d(8),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.aux_dim = aux_dim   # optional numeric branch (e.g. crystal phase statistics)
        self.aux = nn.Sequential(nn.Linear(aux_dim, 64), nn.GELU()) if aux_dim else None
        d = (2048 if use_sem else 0) + 1024 + (64 if aux_dim else 0)
        self.head = nn.Sequential(nn.Linear(d, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 7), nn.Softplus())

    def get_backbone_params(self):
        return list(self.sem_backbone.parameters()) if self.use_sem else []

    def get_head_params(self):
        return list(self.concept_cnn.parameters()) + list(self.head.parameters()) + (list(self.aux.parameters()) if self.aux is not None else [])

    def forward(self, sem, concept, aux=None):
        feats = [self.concept_cnn(concept)]
        if self.use_sem:
            feats.insert(0, self.sem_backbone(sem))
        if self.aux is not None:
            feats.append(self.aux(aux))
        return self.head(torch.cat(feats, 1))
