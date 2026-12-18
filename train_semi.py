
import torch

from models import load_model

from datasets.augmentation import StrongAugmentation

from utils import loss as L

from utils.utils import (
    setup,
    loader,
    fit,
    step,
)


def train_step(
    model,
    optimizers,
    augmentation,
    x,
    y,
    u,
    weight_consistency,
    c,
):

    optimizer, optimizer_g, optimizer_d = optimizers

    generator = model.net_G
    discriminator = model.net_D



    labeled_output = model(x)

    fs_l, fn_l = labeled_output[-2:]


    with torch.no_grad():

        weak_output = model(u)

        probability = weak_output[0].sigmoid()

        reliability = weak_output[3]

        fs_u, fn_u = weak_output[-2:]

        pseudo_label = (
            probability > 0.5
        ).float()

        threshold = c["confidence"]

        confidence_mask = (
            (probability > threshold)
            | (probability < 1.0 - threshold)
        ).float()

        pixel_weight = (
            confidence_mask * reliability
        )

        strong_image = augmentation(
            u,
            model.dwt,
        )


    strong_output = model(strong_image)

    strong_logits = strong_output[0]

    fs_strong, fn_strong = strong_output[-2:]


    mixed_logits, mixed_features = model.recombine(
        fs_strong,
        fn_strong,
    )



    noise = torch.randn(
        mixed_features.size(0),
        100,
        device=mixed_features.device,
    )

    noise_features = generator(noise)

    if noise_features.shape != mixed_features.shape:
        raise ValueError(
            "Noise and mixed feature shapes must match."
        )

    fake_features = (
        mixed_features.detach()
        + noise_features
    )


    discriminator.train()
    discriminator.requires_grad_(True)

    loss_d = L.d_loss(
        discriminator,
        fs_l.detach(),
        fs_u.detach(),
        fake_features.detach(),
        reliability,
    )

    step(optimizer_d, loss_d)


    discriminator.eval()
    discriminator.requires_grad_(False)

    fake_validity, _ = discriminator(
        fake_features
    )

    loss_g = L.adv(
        fake_validity,
        1,
    )

    step(optimizer_g, loss_g)


    loss_sup = L.supervised(
        labeled_output,
        y,
        c,
    )


    loss_consistency = L.consistency(
        strong_logits,
        pseudo_label,
        pixel_weight,
    )


    loss_feedback_sem = L.feedback(
        discriminator,
        fs_strong,
    )

    loss_feedback_nuis = L.feedback(
        discriminator,
        fn_strong,
    )

    loss_loop = (
        loss_feedback_sem
        + loss_feedback_nuis
    )


    loss_rec = L.weighted(
        mixed_logits,
        pseudo_label,
        pixel_weight,
    )

    loss = (
        loss_sup
        + weight_consistency * loss_consistency
        + c["feedback"] * weight_consistency * loss_loop
        + c["mix_u"] * loss_rec
    )

    step(optimizer, loss)

    discriminator.train()
    discriminator.requires_grad_(True)

    return loss.item()


def main():

    c = setup("semi")

    labeled_loader = loader(c, "train")

    unlabeled_loader = loader(c, "unlabeled")

    model = load_model(
        c["checkpoint"]
    ).to(c["device"])

    if (hasattr(model, "net_G")or hasattr(model, "net_D")):
        raise ValueError(
        "Expected a supervised checkpoint."
    )

    if model.is_b4 != (c["backbone"] == "segformer_b4"):
       raise ValueError(
        "Checkpoint backbone mismatch."
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=c["lr"],
        weight_decay=c["weight_decay"],
    )


    model.attach_auml(
        map_size=c["map_size"]
    )

    optimizer_g = torch.optim.Adam(
                  model.net_G.parameters(),
                  lr=c["gan_lr"],
                  betas=(0.5, 0.999),)

    optimizer_d = torch.optim.Adam(
                  model.net_D.parameters(),
                  lr=c["gan_lr"],
                  betas=(0.5, 0.999),
                  )

    optimizers = (optimizer,optimizer_g,optimizer_d,)

    augmentation = StrongAugmentation(
        dataset_name=c["dataset"]
    ).to(c["device"])

    def train_epoch(epoch):

        weight_consistency = (
            c["consistency"]
            * L.ramp(epoch, c["epochs"])
        )

        unlabeled_iterator = iter(
            unlabeled_loader
        )

        total_loss = 0.0

        for x, (y, _) in labeled_loader:

            try:

                u, _ = next(
                    unlabeled_iterator
                )

            except StopIteration:

                unlabeled_iterator = iter(
                    unlabeled_loader
                )

                u, _ = next(
                    unlabeled_iterator
                )

            x = x.to(c["device"])

            y = y.to(c["device"])

            u = u.to(c["device"])

            total_loss += train_step(
                model,
                optimizers,
                augmentation,
                x,
                y,
                u,
                weight_consistency,
                c,
            )

        return total_loss / len(labeled_loader)

    fit(
        model,
        optimizer,
        train_epoch,
        c,
    )


if __name__ == "__main__":

    main()