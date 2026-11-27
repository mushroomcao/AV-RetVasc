"""Swin-UNet: Swin-T encoder + UNet decoder with skip connections."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SwinUNet(nn.Module):
    """Swin-Tiny backbone with UNet decoder (same pattern as ConvNeXtUNet).

    Encoder stage outputs (match ConvNeXt-T channel dims exactly):
        s0: (96,  H/4,  W/4)
        s1: (192, H/8,  W/8)
        s2: (384, H/16, W/16)
        s3: (768, H/32, W/32)
    """

    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        self.backbone = torchvision.models.swin_t(weights=weights)

        # Register forward hooks to capture intermediate features
        self._skips = {}
        def _hook_factory(idx):
            def _hook(module, input, output):
                self._skips[idx] = output
            return _hook
        # features layout: [0]=patch_embed, [1]=blocks_s0, [2]=merge, [3]=blocks_s1,
        #                   [4]=merge, [5]=blocks_s2, [6]=merge, [7]=blocks_s3
        # Capture after block groups: indices 1,3,5,7 (skip resolution levels)
        for idx in [1, 3, 5, 7]:
            self.backbone.features[idx].register_forward_hook(_hook_factory(idx))

        # Decoder blocks — same channel scheme as ConvNeXtUNet
        self.dec3 = self._block(768 + 768, 384)
        self.dec2 = self._block(384 + 384, 192)
        self.dec1 = self._block(192 + 192, 96)

        self.final = nn.Sequential(
            nn.Conv2d(96, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, 1),
        )

    def _block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def _to_channel_first(self, x):
        """Convert Swin output from (B,H,W,C) to (B,C,H,W)."""
        return x.permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        # Run backbone (hooks capture intermediate features)
        _ = self.backbone(x)

        # Retrieve skip features and convert to (B,C,H,W)
        s0 = self._to_channel_first(self._skips[1])  # H/4,  96
        s1 = self._to_channel_first(self._skips[3])  # H/8,  192
        s2 = self._to_channel_first(self._skips[5])  # H/16, 384
        x  = self._to_channel_first(self._skips[7])  # H/32, 768
        s3 = x  # skip from same resolution

        # UNet decoder
        x = self.dec3(torch.cat([x, s3], dim=1))
        x = F.interpolate(x, size=s2.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec2(torch.cat([x, s2], dim=1))
        x = F.interpolate(x, size=s1.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec1(torch.cat([x, s1], dim=1))
        x = F.interpolate(x, size=s0.shape[2:], mode='bilinear', align_corners=False)
        x = self.final(x)
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        return x
