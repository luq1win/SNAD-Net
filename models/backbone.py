import torch

from torchvision.models.resnet import ResNet, Bottleneck


class ResNet50(ResNet):


    def __init__(self, pretrained=False):
        super().__init__(
            Bottleneck,
            [3, 4, 6, 3]
        )

        if pretrained:
            url = (
                "https://download.pytorch.org/models/"
                "resnet50-19c8e357.pth"
            )

            state = torch.hub.load_state_dict_from_url(
                url,
                map_location="cpu"
            )

            self.load_state_dict(state, strict=True)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        return x1, x2, x3, x4


def segformer_b4(pretrained=False):

    from mmseg.models import build_segmentor

    cfg = dict(
        type="EncoderDecoder",
        pretrained=None,

        backbone=dict(
            type="MixVisionTransformer",
            in_channels=3,
            embed_dims=64,
            num_stages=4,
            num_layers=[3, 8, 27, 3],
            num_heads=[1, 2, 5, 8],
            patch_sizes=[7, 3, 3, 3],
            sr_ratios=[8, 4, 2, 1],
            out_indices=(0, 1, 2, 3),
            mlp_ratio=4,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
        ),

        decode_head=dict(
            type="SegformerHead",
            in_channels=[64, 128, 320, 512],
            in_index=[0, 1, 2, 3],
            channels=256,
            num_classes=1,

            norm_cfg=dict(
                type="GN",
                num_groups=32,
                requires_grad=True,
            ),

            align_corners=False,

            loss_decode=dict(
                type="CrossEntropyLoss",
                use_sigmoid=False,
                loss_weight=1.0,
            ),
        ),
    )

    model = build_segmentor(
        cfg,
        train_cfg=None,
        test_cfg=dict(mode="whole"),
    )

    if pretrained:
        url = (
            "https://download.openmmlab.com/"
            "mmsegmentation/v0.5/pretrain/segformer/"
            "mit_b4_20220624-d588d980.pth"
        )

        state = torch.hub.load_state_dict_from_url(
            url,
            map_location="cpu",
        )

        model.backbone.load_state_dict(
            state,
            strict=True,
        )

    return model