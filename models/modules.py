import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.ops import deform_conv2d


def up(scale=2):
    return nn.Upsample(
        scale_factor=scale,
        mode="bilinear",
        align_corners=True,
    )


def block(a, b, k=3, d=1, bias=False):

    return [
        nn.Conv2d(
            a,
            b,
            kernel_size=k,
            padding=d * (k // 2),
            dilation=d,
            bias=bias,
        ),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
    ]


class CBR(nn.Module):
    def __init__(self, a, b, k=3):
        super().__init__()

        self.conv = nn.Sequential(
            *block(a, b, k)[:2]
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x))


class DecoupleLayer(nn.Module):

    def __init__(self, channels, hidden):
        super().__init__()

        def branch():
            return nn.Sequential(
                CBR(channels, hidden),
                CBR(hidden, 128),
                CBR(128, 128, 1),
            )

        self.cbr_fg = branch()
        self.cbr_bg = branch()

    def forward(self, x):

        semantic = self.cbr_fg(x)
        nuisance = self.cbr_bg(x)

        return semantic, nuisance


class AuxiliaryHead(nn.Module):

    def __init__(self):
        super().__init__()

        def first():
            return nn.Sequential(
                CBR(128, 128),
                up(),

                CBR(128, 128),
                up(),

                CBR(128, 64),
                up(),

                CBR(64, 64),
            )

        def second():
            return nn.Sequential(
                up(),
                CBR(64, 64),

                up(),
                CBR(64, 32),

                nn.Conv2d(32, 1, 1),
            )

        self.stage1_fg = first()
        self.stage1_bg = first()

        self.stage2_fg = second()
        self.stage2_bg = second()

    def forward(self, fs, fn):

        feat_sem = self.stage1_fg(fs)
        feat_nuis = self.stage1_bg(fn)

        logits_sem = self.stage2_fg(feat_sem)
        logits_nuis = self.stage2_bg(feat_nuis)

        return (
            logits_sem,
            logits_nuis,
            feat_sem,
            feat_nuis,
        )



class Guide(nn.Module):


    def __init__(self, dim, steps):
        super().__init__()

        self.c1 = CBR(128, dim)

        self.preprocess = nn.Sequential()

        for i in range(steps):

            self.preprocess.add_module(
                f"up_{i}",
                up(),
            )

            self.preprocess.add_module(
                f"conv_{i}",
                CBR(dim, dim),
            )

    def forward(self, x):

        x = self.c1(x)

        return self.preprocess(x)



class ASGM(nn.Module):

    def __init__(self, channels, dim):
        super().__init__()

        # Input projection
        self.input_cbr = nn.Sequential(
            *block(channels, dim)
        )

        self.v_proj = nn.Conv2d(dim, dim, 1)

        # Semantic-guided deformable convolution
        self.conv_offset_fg = nn.Conv2d(
            dim, 18, 3, padding=1
        )

        self.conv_mask_fg = nn.Conv2d(
            dim, 9, 3, padding=1
        )

        self.weight_fg = nn.Parameter(
            torch.empty(dim, dim, 3, 3)
        )

        self.bias_fg = nn.Parameter(
            torch.empty(dim)
        )

        # Intermediate projection
        self.mid_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Nuisance suppression
        self.bg_suppress = nn.Sequential(
            nn.Conv2d(dim, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, 3, padding=1),
            nn.Sigmoid(),
        )

        # Residual projection
        self.proj = nn.Sequential(
            *block(dim, dim)
        )

        self.output_cbr = nn.Sequential(
            *block(dim, dim)
        )

        self._initialize_parameters(dim)

    def _initialize_parameters(self, dim):

        nn.init.kaiming_uniform_(
            self.weight_fg,
            a=math.sqrt(5),
        )

        bound = 1.0 / math.sqrt(9 * dim)

        nn.init.uniform_(
            self.bias_fg,
            -bound,
            bound,
        )

        for layer in [
            self.conv_offset_fg,
            self.conv_mask_fg,
        ]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, fs, fn):

        # Value feature projection
        v = self.v_proj(self.input_cbr(x))

        # Semantic guidance
        offset = self.conv_offset_fg(fs)

        mask = torch.sigmoid(
            self.conv_mask_fg(fs)
        )

        aligned = deform_conv2d(
            input=v,
            offset=offset,
            weight=self.weight_fg,
            bias=self.bias_fg,
            padding=1,
            mask=mask,
        )

        # Intermediate feature refinement
        mid = self.mid_proj(aligned)

        # Nuisance suppression
        weight = 1.0 - self.bg_suppress(fn)

        # Suppression attention
        enhanced = v + self.proj(mid * weight)

        return self.output_cbr(enhanced)

class DWT_RGB(nn.Module):

    def __init__(self):
        super().__init__()

        self.gate = nn.Conv2d(1, 1, 1)

        nn.init.constant_(
            self.gate.bias,
            -0.4,
        )

        self.scale = 2.0

        self.register_buffer(
            "lo",
            torch.ones(1, 1, 2, 2) / 4,
        )

        self.register_buffer(
            "hi",
            torch.tensor(
                [[[[1.0, -1.0],
                   [1.0, -1.0]]]]
            ) / 4,
        )

    def forward_single(self, x):

        height, width = x.shape[-2:]

        x = F.pad(
            x,
            (0, width % 2, 0, height % 2),
            mode="reflect",
        )

        kernels = [
            self.lo,
            self.hi,
            self.lo.transpose(2, 3),
            self.hi.transpose(2, 3),
        ]

        a, b, c, d = [
            F.conv2d(x, kernel, stride=2)
            for kernel in kernels
        ]

        high = torch.cat(
            [b, c, d],
            dim=1,
        )

        weight = torch.sigmoid(
            self.gate(
                high.mean(dim=1, keepdim=True)
            )
        )

        bands = [
            a,
            b * weight * self.scale,
            c * weight * self.scale,
            d * weight * self.scale,
        ]

        reconstructed = [
            F.conv_transpose2d(
                value,
                kernel,
                stride=2,
            )
            for value, kernel in zip(bands, kernels)
        ]

        output = (
            reconstructed[0] + reconstructed[1]
        ) + (
            reconstructed[2] + reconstructed[3]
        )

        return output[:, :, :height, :width]

    def forward(self, x):

        channels = [
            self.forward_single(channel)
            for channel in x.split(1, dim=1)
        ]

        return torch.cat(
            channels,
            dim=1,
        )