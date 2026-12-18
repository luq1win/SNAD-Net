import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import CBR, block, up

class ASPP(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            *block(256, 256, 1),
        )

        self.conv2 = nn.Sequential(
            *block(256, 256, 1)
        )

        for i, dilation in enumerate(
            (12, 24, 36),
            start=3,
        ):

            setattr(
                self,
                f"conv{i}",
                nn.Sequential(
                    *block(
                        256,
                        256,
                        d=dilation,
                    )
                ),
            )

    def forward(self, x):

        pooled = F.interpolate(
            self.conv1(x),
            size=x.shape[-2:],
            mode="nearest",
        )

        features = [
            pooled,
            self.conv2(x),
            self.conv3(x),
            self.conv4(x),
            self.conv5(x),
        ]

        return torch.cat(features, dim=1)


class DeepLabHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.low_conv = nn.Sequential(
            *block(
                256,
                48,
                1,
                bias=True,
            )
        )

        self.aspp = ASPP()

        self.head = nn.Sequential(
            *block(1280, 256),
            nn.Dropout2d(0.1),
        )

        self.classifier = nn.Sequential(
            *block(304, 256, bias=True),
            nn.Dropout2d(0.1),

            *block(256, 256, bias=True),
            nn.Dropout2d(0.1),

            nn.Conv2d(256, 1, 1),
        )

    def forward(self, features):

        low = self.low_conv(features[0])

        high = self.aspp(features[3])

        high = self.head(high)

        high = F.interpolate(
            high,
            size=low.shape[-2:],
            mode="nearest",
        )

        fused = torch.cat(
            [low, high],
            dim=1,
        )

        prediction = self.classifier(fused)

        return {"pred": prediction}


class UpBlock(nn.Module):

    def __init__(self, a, b):
        super().__init__()

        self.up = up()

        self.conv = nn.Sequential(
            *block(a + 256, b),
            *block(b, b),
        )

    def forward(self, x, skip):

        x = self.up(x)

        x = torch.cat(
            [x, skip],
            dim=1,
        )

        return self.conv(x)


class LegacyUNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.up3 = UpBlock(256, 256)
        self.up2 = UpBlock(256, 128)
        self.up1 = UpBlock(128, 64)

        self.final_up = nn.Sequential(
            up(4),
            *block(64, 32),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, features):

        f1, f2, f3, f4 = features

        d3 = self.up3(f4, f3)
        d2 = self.up2(d3, f2)
        d1 = self.up1(d2, f1)

        prediction = self.final_up(d1)

        return {"pred": prediction}

class SegFormerHead(nn.Module):

    def __init__(self):
        super().__init__()

        for i in (4, 3, 2, 1):

            setattr(
                self,
                f"linear_c{i}",
                CBR(128, 256, 1),
            )

        self.linear_fuse = nn.Sequential(
            *block(1024, 256, 1)
        )

    def forward(self, c1, c2, c3, c4):

        target_size = c1.shape[-2:]

        def resize(x):

            return F.interpolate(
                x,
                size=target_size,
                mode="bilinear",
                align_corners=True,
            )

        f4 = resize(self.linear_c4(c4))
        f3 = resize(self.linear_c3(c3))
        f2 = resize(self.linear_c2(c2))
        f1 = self.linear_c1(c1)

        fused = torch.cat(
            [f4, f3, f2, f1],
            dim=1,
        )

        return self.linear_fuse(fused)