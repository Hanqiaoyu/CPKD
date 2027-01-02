
import torch.nn as nn
import torch.nn.functional as F

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSeparableConv3D(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(DepthwiseSeparableConv3D, self).__init__()
        self.depthwise = nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1,
                                   groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm3d(in_channels)
        self.pointwise = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x

class ConvBNReLU3D(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(ConvBNReLU3D, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride,
                              padding=1, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class MobileNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=2):
        super(MobileNet3D, self).__init__()
        self.features = nn.Sequential(
            ConvBNReLU3D(in_channels, 32, stride=2),              # -> [32, D/2, H/2, W/2]
            DepthwiseSeparableConv3D(32, 64, stride=1),
            DepthwiseSeparableConv3D(64, 128, stride=2),
            DepthwiseSeparableConv3D(128, 128, stride=1),
            DepthwiseSeparableConv3D(128, 256, stride=2),
            DepthwiseSeparableConv3D(256, 256, stride=1),
            DepthwiseSeparableConv3D(256, 512, stride=2),
            *[DepthwiseSeparableConv3D(512, 512, stride=1) for _ in range(5)],
            DepthwiseSeparableConv3D(512, 1024, stride=2),
            DepthwiseSeparableConv3D(1024, 1024, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x0 = self.features(x)
        x = self.pool(x0)
        x = torch.flatten(x, 1)
        out = self.classifier(x)
        return x0, out

class MobileNet3D_v2(nn.Module):
    def __init__(self, in_channels=1, num_classes=2):
        super(MobileNet3D_v2, self).__init__()
        self.features = nn.Sequential(
            ConvBNReLU3D(in_channels, 32, stride=2),              # -> [B, 32, D/2, H/2, W/2]
            DepthwiseSeparableConv3D(32, 64, stride=2),           # -> [B, 64, D/4, H/4, W/4]
            DepthwiseSeparableConv3D(64, 128, stride=2),          # -> [B, 128, D/8, H/8, W/8]
            DepthwiseSeparableConv3D(128, 256, stride=2),         # -> [B, 256, D/16, H/16, W/16] → [B, 256, 2, 14, 14]
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x0 = self.features(x)      # --> [B, 256, 2, 14, 14]
        x = self.pool(x0)          # --> [B, 256, 1, 1, 1]
        x = torch.flatten(x, 1)    # --> [B, 256]
        out = self.classifier(x)   # --> [B, num_classes]
        return x0, out
