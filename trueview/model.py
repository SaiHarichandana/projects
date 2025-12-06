import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------
# Squeeze-and-Excitation Block
# ------------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = F.gelu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y


# ------------------------------
# TrueViewNetLite_v4 Model
# ------------------------------
class TrueViewNetLite_v4(nn.Module):
    def __init__(self):
        super(TrueViewNetLite_v4, self).__init__()

        # Global CNN branch
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.se1 = SEBlock(32)

        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.se2 = SEBlock(64)

        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.se3 = SEBlock(128)

        # Patch branch
        self.patch_conv = nn.Conv2d(3, 32, 7, stride=4, padding=3)
        self.patch_se = SEBlock(32)

        # Final classifier
        self.fc = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # Global branch
        g = F.gelu(self.conv1(x))
        g = self.se1(g)

        g = F.gelu(self.conv2(g))
        g = self.se2(g)

        g = F.gelu(self.conv3(g))
        g = self.se3(g)

        g = F.adaptive_avg_pool2d(g, 1).view(x.size(0), -1)

        # Patch branch
        p = F.gelu(self.patch_conv(x))
        p = self.patch_se(p)
        p = torch.mean(p, dim=[2, 3])  # Global pooling

        # Combine both branches
        combined = torch.cat([g, p], dim=1)

        return self.fc(combined)
