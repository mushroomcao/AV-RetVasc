"""ConvNeXt-Tiny UNet with ImageNet pretrained encoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ConvNeXtUNet(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        self.encoder = torchvision.models.convnext_tiny(weights='DEFAULT' if pretrained else None).features

        self.dec3 = self._block(768 + 768, 384)
        self.dec2 = self._block(384 + 384, 192)
        self.dec1 = self._block(192 + 192, 96)

        self.final = nn.Sequential(
            nn.Conv2d(96, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, 1),
        )

    def _block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        f = self.encoder
        x = f[0](x); x = f[1](x); s0 = x   # 96,  /4
        x = f[2](x); x = f[3](x); s1 = x   # 192, /8
        x = f[4](x); x = f[5](x); s2 = x   # 384, /16
        x = f[6](x);                 s3 = x   # 768, /32
        x = f[7](x)                           # 768, /32 bottleneck

        x = self.dec3(torch.cat([x, s3], dim=1))
        x = F.interpolate(x, size=s2.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec2(torch.cat([x, s2], dim=1))
        x = F.interpolate(x, size=s1.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec1(torch.cat([x, s1], dim=1))
        x = F.interpolate(x, size=s0.shape[2:], mode='bilinear', align_corners=False)
        x = self.final(x)
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        return x

