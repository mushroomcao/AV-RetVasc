"""Swin-Transformer: Swin-T encoder + lightweight FPN decoder (no UNet skip blocks)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SwinTransformerSeg(nn.Module):
    """Swin-T backbone with lightweight FPN decoder.

    Unlike Swin-UNet, this does NOT use heavy conv blocks at each skip level.
    Instead, all multi-scale features are projected to the same channel dim,
    upsampled, fused, and passed through a single lightweight head.
    This is closer to SegFormer-style decoding — fewer params, faster.

    Encoder stage outputs:
        s0: (96,  H/4,  W/4)
        s1: (192, H/8,  W/8)
        s2: (384, H/16, W/16)
        s3: (768, H/32, W/32)
    """

    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        self.backbone = torchvision.models.swin_t(weights=weights)

        # Register forward hooks
        self._skips = {}
        def _hook_factory(idx):
            def _hook(module, input, output):
                self._skips[idx] = output
            return _hook
        for idx in [1, 3, 5, 7]:
            self.backbone.features[idx].register_forward_hook(_hook_factory(idx))

        # Lightweight FPN: project all levels to 128 channels
        self.proj_s0 = nn.Conv2d(96, 128, 1)
        self.proj_s1 = nn.Conv2d(192, 128, 1)
        self.proj_s2 = nn.Conv2d(384, 128, 1)
        self.proj_s3 = nn.Conv2d(768, 128, 1)

        # Fuse after concatenation
        self.fuse = nn.Sequential(
            nn.Conv2d(128 * 4, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )

        # Segmentation head
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
        )

    def _to_channel_first(self, x):
        return x.permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        _ = self.backbone(x)

        s0 = self._to_channel_first(self._skips[1])  # H/4,  96
        s1 = self._to_channel_first(self._skips[3])  # H/8,  192
        s2 = self._to_channel_first(self._skips[5])  # H/16, 384
        s3 = self._to_channel_first(self._skips[7])  # H/32, 768

        # Project each level to 128 channels
        p0 = self.proj_s0(s0)                        # H/4,  128
        p1 = self.proj_s1(s1)                        # H/8,  128
        p2 = self.proj_s2(s2)                        # H/16, 128
        p3 = self.proj_s3(s3)                        # H/32, 128

        # Upsample all to s0 spatial resolution
        p1 = F.interpolate(p1, size=s0.shape[2:], mode='bilinear', align_corners=False)
        p2 = F.interpolate(p2, size=s0.shape[2:], mode='bilinear', align_corners=False)
        p3 = F.interpolate(p3, size=s0.shape[2:], mode='bilinear', align_corners=False)

        # Concatenate and fuse
        x = torch.cat([p0, p1, p2, p3], dim=1)      # H/4, 512
        x = self.fuse(x)                              # H/4, 128
        x = self.head(x)                              # H/4, 3

        # Upsample to original resolution
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        return x
