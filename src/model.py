import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)

class SpatialAttention(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)

class CCAFB(nn.Module):
    """Cascaded Convolutional Attention Fusion Block"""
    def __init__(self, in_channels):
        super(CCAFB, self).__init__()
        self.ca = ChannelAttention(in_channels)
        self.sa = SpatialAttention()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2):
        # Feature fusion
        x = torch.cat([x1, x2], dim=1)
        
        # Channel attention
        x_ca = self.ca(x)
        
        # Spatial attention
        x_sa = self.sa(x)
        
        # Feature fusion
        x_fused = self.conv(torch.cat([x_ca, x_sa], dim=1))
        return x_fused

class CCARB(nn.Module):
    """Cascaded Convolutional Attention Refinement Block"""
    def __init__(self, in_channels):
        super(CCARB, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.ca = ChannelAttention(in_channels)
        self.sa = SpatialAttention()
        
    def forward(self, x):
        x1 = self.conv1(x)
        x_ca = self.ca(x1)
        x_sa = self.sa(x1)
        x_out = x1 + x_ca + x_sa
        return x_out

class SFSCDNet(nn.Module):
    """Spatial Flow-based Semantic Change Detection Network"""
    def __init__(self, in_channels=3, num_classes=7):
        super(SFSCDNet, self).__init__()
        
        # Encoder (shared weights for both temporal images)
        self.encoder = nn.Sequential(
            self._conv_block(in_channels, 64),
            self._conv_block(64, 128, pool=True),
            self._conv_block(128, 256, pool=True),
            self._conv_block(256, 512, pool=True)
        )
        
        # Feature fusion blocks
        self.fusion_blocks = nn.ModuleList([
            CCAFB(64),
            CCAFB(128),
            CCAFB(256),
            CCAFB(512)
        ])
        
        # Refinement blocks
        self.refinement_blocks = nn.ModuleList([
            CCARB(64),
            CCARB(128),
            CCARB(256),
            CCARB(512)
        ])
        
        # Semantic decoders (for T1 and T2)
        self.semantic_decoder1 = self._build_decoder(num_classes)
        self.semantic_decoder2 = self._build_decoder(num_classes)
        
        # Binary change decoder
        self.binary_decoder = self._build_decoder(1)
        
        # Differentiable binarization
        self.db = nn.Sequential(
            nn.Conv2d(1, 1, 3, padding=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
    def _conv_block(self, in_channels, out_channels, pool=False):
        layers = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        return nn.Sequential(*layers)
    
    def _build_decoder(self, num_classes):
        return nn.Sequential(
            nn.ConvTranspose2d(512, 256, 2, stride=2),
            self._conv_block(256, 256),
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            self._conv_block(128, 128),
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            self._conv_block(64, 64),
            nn.Conv2d(64, num_classes, 1)
        )
    
    def forward(self, x1, x2):
        # Encode both temporal images
        x1_features = []
        x2_features = []
        
        # Extract features at multiple scales
        for layer in self.encoder:
            x1 = layer(x1)
            x2 = layer(x2)
            x1_features.append(x1)
            x2_features.append(x2)
        
        # Fuse and refine features
        fused_features = []
        for i, (f1, f2, fusion_block, refine_block) in enumerate(zip(
            reversed(x1_features), 
            reversed(x2_features),
            reversed(self.fusion_blocks),
            reversed(self.refinement_blocks)
        )):
            # Fuse features
            fused = fusion_block(f1, f2)
            # Refine features
            refined = refine_block(fused)
            fused_features.append(refined)
        
        # Decode semantic maps
        sem1 = self.semantic_decoder1(x1_features[-1])
        sem2 = self.semantic_decoder2(x2_features[-1])
        
        # Decode binary change map
        binary = self.binary_decoder(fused_features[0])
        binary = self.db(binary)
        
        return sem1, sem2, binary
