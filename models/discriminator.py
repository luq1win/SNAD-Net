import torch
import torch.nn as nn


class FeatureGenerator(nn.Module):

    def __init__(self, map_size=16):
        super().__init__()

        self.side = map_size // 2

        self.l1 = nn.Sequential(

            nn.Linear(
                100,
                128 * self.side ** 2,
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),
        )

        self.conv_blocks = nn.Sequential(

            nn.BatchNorm2d(128),

            nn.Upsample(
                scale_factor=2,
            ),

            nn.Conv2d(
                128, 128, 3,
                padding=1,
            ),

            nn.BatchNorm2d(128),

            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),

            nn.Conv2d(
                128, 128, 3,
                padding=1,
            ),

            nn.Tanh(),
        )

    def forward(self, z):

        x = self.l1(z)

        x = x.view(
            z.size(0),
            128,
            self.side,
            self.side,
        )

        return self.conv_blocks(x)


class UncertaintyDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

        def stage(a, b):

            return [
                nn.Conv2d(
                    a, b, 3, 2, 1
                ),

                nn.LeakyReLU(
                    0.2,
                    inplace=True,
                ),

                nn.Dropout2d(0.25),
            ]

        self.model = nn.Sequential(

            *stage(128, 64),

            *stage(64, 128),
            nn.BatchNorm2d(128),

            *stage(128, 256),
            nn.BatchNorm2d(256),
        )
        self.adv_layer = nn.Sequential(

            nn.Upsample(
                scale_factor=8,
                mode="nearest",
            ),

            nn.Conv2d(
                256,
                1,
                3,
                padding=1,
            ),
        )
        self.unc_layer = nn.Sequential(

            nn.Upsample(
                scale_factor=8,
                mode="nearest",
            ),

            nn.Conv2d(
                256,
                1,
                3,
                padding=1,
            ),

            nn.Sigmoid(),
        )

    def forward(self, x):

        features = self.model(x)

        validity = self.adv_layer(features)

        uncertainty = self.unc_layer(features)

        return validity, uncertainty