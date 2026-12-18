import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import (
    ResNet50,
    segformer_b4,
)

from .modules import (
    CBR,
    DecoupleLayer,
    AuxiliaryHead,
    Guide,
    ASGM,
    DWT_RGB,
    up,
)

from .decoder import (
    DeepLabHead,
    LegacyUNet,
    SegFormerHead,
)

from .discriminator import (
    FeatureGenerator,
    UncertaintyDiscriminator,
)


class SNADNet(nn.Module):

    def __init__(
        self,
        backbone="resnet50",
        pretrained=False,
    ):
        super().__init__()

        self.num_classes = 1
        self.is_b4 = backbone == "segformer_b4"

        if self.is_b4:
            self.seg_model = segformer_b4(
                pretrained=pretrained
            )

            self.backbone = self.seg_model.backbone

            channels = (64, 128, 320, 512)

            dim = 128

        elif backbone == "resnet50":

            self.backbone = ResNet50(
                pretrained=pretrained
            )

            channels = (256, 512, 1024, 2048)

            dim = 256

        else:
            raise ValueError(
                f"Unsupported backbone: {backbone}"
            )

        self.decouple_layer = DecoupleLayer(
            channels=channels[-1],
            hidden=2 * dim,
        )

        self.aux_head = AuxiliaryHead()

        self.dwt = DWT_RGB()

        self.dwt.requires_grad_(False)

        self.pre_fg = nn.ModuleList(
            Guide(dim, i)
            for i in (3, 2, 1, 0)
        )

        self.pre_bg = nn.ModuleList(
            Guide(dim, i)
            for i in (3, 2, 1, 0)
        )

        self.up2X = up()
        indices = (
            (3, 2, 1, 0)
            if self.is_b4
            else (0, 1, 2, 3)
        )

        for i in indices:

            width = channels[i] + (
                dim if i < 3 else 0
            )

            setattr(
                self,
                f"cdfa{i + 1}",
                ASGM(
                    channels=width,
                    dim=dim,
                ),
            )
        if self.is_b4:

            self.mlp_decoder = SegFormerHead()

            self.final_fuse = CBR(
                384,
                256,
            )

            self.dropout = nn.Dropout(0.1)

            self.linear_pred = nn.Conv2d(
                256,
                1,
                kernel_size=1,
            )

        else:

            self.decoder = DeepLabHead()
            self.decoder1 = LegacyUNet()

    def attach_auml(self, map_size=16):

        if hasattr(self, "net_G"):
           raise RuntimeError(
                  "AUML modules are already initialized.")

        device = next(self.parameters()).device
  
        self.net_G = FeatureGenerator(map_size=map_size).to(device)

        self.net_D = UncertaintyDiscriminator().to(device)

        self.train(self.training)

    def recombine(self, fs, fn):


        batch_size = fs.size(0)

        if batch_size < 2:
            raise ValueError(
                "SNR requires batch_size >= 2."
            )
        order = torch.randperm(
            batch_size,
            device=fs.device,
        )

        index = torch.empty_like(order)

        index[order] = order.roll(1)

        mixed_features = fs + fn[index]

        mixed_feat = self.aux_head.stage1_fg(
            mixed_features
        )

        mixed_logits = self.aux_head.stage2_fg(
            mixed_feat
        )

        return mixed_logits, mixed_features

    @staticmethod
    def compute_reliability(
        logits_main,
        logits_sem,
        logits_nuis,
    ):

        p_main = torch.sigmoid(logits_main)

        p_sem = torch.sigmoid(logits_sem)

        p_nuis = torch.sigmoid(logits_nuis)

        agreement = 1.0 - torch.abs(
            p_main - p_sem
        )

        separation = torch.abs(
            p_sem - p_nuis
        )

        reliability = agreement * separation

        return reliability

    def forward(self, image):

        image_size = image.shape[-2:]

        if any(size % 32 for size in image_size):
            raise ValueError(
                "Input dimensions must be multiples of 32."
            )

        features = self.backbone(image)

        fs, fn = self.decouple_layer(
            features[3]
        )

        (
            logits_sem,
            logits_nuis,
            feat_sem,
            feat_nuis,
        ) = self.aux_head(fs, fn)
        semantic_guides = [
            layer(fs)
            for layer in self.pre_fg
        ]

        nuisance_guides = [
            layer(fn)
            for layer in self.pre_bg
        ]

        fused_features = [None] * 4

        for i in (3, 2, 1, 0):

            if i == 3:

                x = features[i]

            else:

                x = torch.cat(
                    [
                        features[i],
                        self.up2X(
                            fused_features[i + 1]
                        ),
                    ],
                    dim=1,
                )

            aggregation = getattr(
                self,
                f"cdfa{i + 1}",
            )

            fused_features[i] = aggregation(
                x,
                semantic_guides[i],
                nuisance_guides[i],
            )

        if self.is_b4:

            decoder_features = self.mlp_decoder(
                *fused_features
            )

            fusion_input = torch.cat(
                [
                    decoder_features,
                    feat_sem,
                    feat_nuis,
                ],
                dim=1,
            )

            fused = self.final_fuse(
                fusion_input
            )

            fused = self.dropout(fused)

            output = self.linear_pred(fused)

        else:

            output = self.decoder(
                fused_features
            )["pred"]

        logits_main = F.interpolate(
            output,
            size=image_size,
            mode="bilinear",
            align_corners=True,
        )

        reliability = self.compute_reliability(
            logits_main,
            logits_sem,
            logits_nuis,
        )

        return (
            logits_main,
            logits_sem,
            logits_nuis,
            reliability,
            fs,
            fn,
        )

def build_model(
    backbone="resnet50",
    pretrained=False,
):

    return SNADNet(
        backbone=backbone,
        pretrained=pretrained,
    )

def load_model(path):


    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    for key in (
        "state_dict",
        "model_state_dict",
        "model",
    ):

        if isinstance(state.get(key), dict):
            state = state[key]
            break

    state = {
        k[7:] if k.startswith("module.") else k: v
        for k, v in state.items()
    }

    if any(
        "standard_conv" in key
        for key in state
    ):
        raise ValueError(
            "The checkpoint contains an ASGM ablation."
        )

    if any(
        key.startswith("seg_model.")
        for key in state
    ):
        backbone = "segformer_b4"

    else:
        backbone = "resnet50"


    model = SNADNet(
        backbone=backbone,
        pretrained=False,
    )
    generator_key = "net_G.l1.0.weight"


    if generator_key in state:

        output_dim = state[
            generator_key
        ].shape[0]

        map_sizes = {
            8192: 16,
            32768: 32,
        }

        if output_dim not in map_sizes:
            raise ValueError(
                f"Unknown generator dimension: {output_dim}"
            )

        model.attach_auml(
            map_size=map_sizes[output_dim]
        )

    model.load_state_dict(
        state,
        strict=True,
    )

    return model.eval()