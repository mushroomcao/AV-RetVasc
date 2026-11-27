"""Attention UNet: EfficientNet-B3 encoder + UNet decoder with Attention Gates."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class AttentionGate(nn.Module):
    """Attention gate for UNet skip connections.

    Given skip feature x (from encoder) and gating signal g (from deeper decoder),
    compute attention coefficients to highlight relevant regions.

    Reference: Oktay et al., "Attention U-Net", 2018
    """

    def __init__(self, F_g, F_l, F_int):
        """
        Args:
            F_g: number of channels in gating signal (from decoder)
            F_l: number of channels in skip feature (from encoder)
            F_int: intermediate number of channels
        """
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, g):
        """
        Args:
            x: skip feature from encoder (B, F_l, H, W)
            g: gating signal from decoder (B, F_g, H, W), upsampled to match x

        Returns:
            x * alpha: attended skip feature
        """
        # Align gating signal to x's spatial size
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)

        g_conv = self.W_g(g)
        x_conv = self.W_x(x)
        alpha = self.psi(self.relu(g_conv + x_conv))
        return x * alpha


class DecoderBlock(nn.Module):
    """Decoder block with optional attention gate."""

    def __init__(self, in_ch, skip_ch, out_ch, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.attn = AttentionGate(F_g=in_ch, F_l=skip_ch, F_int=max(skip_ch // 2, 32))
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        """
        Args:
            x: upsampled feature from deeper decoder
            skip: skip feature from encoder
        """
        if self.use_attention:
            skip = self.attn(skip, x)
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionUNet(nn.Module):
    """UNet with EfficientNet-B3 encoder and Attention Gates in decoder.

    Encoder: EfficientNet-B3 (ImageNet pretrained)
    Decoder: 4 levels with Attention Gates on skip connections
    """

    def __init__(self, num_classes=3, encoder_name='efficientnet-b3', pretrained=True):
        super().__init__()
        weights = 'imagenet' if pretrained else None
        self.encoder = smp.encoders.get_encoder(encoder_name, weights=weights)

        # EfficientNet-B3 encoder channels at each stage:
        # stage 0: 3  → 40  (H/2)
        # stage 1: 40 → 48  (H/4)
        # stage 2: 48 → 136 (H/8)
        # stage 3: 136→ 384 (H/16)
        # stage 4 (bottleneck): 384 → 1536 (H/32)
        enc_channels = self.encoder.out_channels  # [3, 40, 48, 136, 384, 1536]
        # Use stages 1-4 as skips, stage 5 as bottleneck
        #            skip[0]=40   skip[1]=48   skip[2]=136   skip[3]=384   bottleneck=1536
        skip_channels = enc_channels[1:-1]  # [40, 48, 136, 384]
        bottleneck_ch = enc_channels[-1]     # 1536

        # Decoder: progressively reduce channels
        dec_channels = [384, 136, 64, 32]

        self.dec3 = DecoderBlock(bottleneck_ch, skip_channels[3], dec_channels[0], use_attention=True)
        self.dec2 = DecoderBlock(dec_channels[0], skip_channels[2], dec_channels[1], use_attention=True)
        self.dec1 = DecoderBlock(dec_channels[1], skip_channels[1], dec_channels[2], use_attention=True)
        self.dec0 = DecoderBlock(dec_channels[2], skip_channels[0], dec_channels[3], use_attention=True)

        self.final = nn.Sequential(
            nn.Conv2d(dec_channels[3], 16, 3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, 1),
        )

    def forward(self, x):
        # Encoder forward, capturing intermediate features
        features = self.encoder(x)  # list of [s0, s1, s2, s3, s4, bottleneck]

        s0 = features[1]   # 40,  H/4
        s1 = features[2]   # 48,  H/8
        s2 = features[3]   # 136, H/16
        s3 = features[4]   # 384, H/32
        x   = features[5]  # 1536, H/32 (bottleneck)

        # Decoder with attention gates
        x = self.dec3(x, s3)   # 1536+384 → 384, /32→/16
        x = self.dec2(x, s2)   # 384+136 → 136, /16→/8
        x = self.dec1(x, s1)   # 136+48 → 64, /8→/4
        x = self.dec0(x, s0)   # 64+40 → 32, /4

        x = self.final(x)       # 32 → 3, /4
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return x
