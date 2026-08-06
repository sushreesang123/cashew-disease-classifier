import torch
import torch.nn as nn
from torch.autograd import Function
import torchvision.models as models

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class GradientReversalLayer(nn.Module):
    def __init__(self, alpha=1.0):
        super(GradientReversalLayer, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)

class MobileNetV2GRL(nn.Module):
    def __init__(self, num_disease_classes=5, num_domain_classes=3, feature_dim=256, alpha=1.0):
        super(MobileNetV2GRL, self).__init__()
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        self.features = mobilenet.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        in_features = mobilenet.last_channel
        self.embedding = nn.Sequential(
            nn.Linear(in_features, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2)
        )
        
        self.disease_head = nn.Linear(feature_dim, num_disease_classes)
        self.grl = GradientReversalLayer(alpha=alpha)
        self.domain_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_domain_classes)
        )

    def forward(self, x):
        feat = self.features(x)
        feat = self.gap(feat)
        feat = torch.flatten(feat, 1)
        embed = self.embedding(feat)
        disease_out = self.disease_head(embed)
        reversed_embed = self.grl(embed)
        domain_out = self.domain_head(reversed_embed)
        return disease_out, domain_out, embed

    def extract_features(self, x):
        with torch.no_grad():
            feat = self.features(x)
            feat = self.gap(feat)
            feat = torch.flatten(feat, 1)
            embed = self.embedding(feat)
        return embed
