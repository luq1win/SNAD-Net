import math

import torch
import torch.nn.functional as F


def seg(z, y):

    p = z.sigmoid()

    tp = (p * y).sum()
    fp = (p * (1.0 - y)).sum()
    fn = ((1.0 - p) * y).sum()

    dice = (
        (2.0 * tp + 1e-5)
        / (2.0 * tp + fp + fn + 1e-5 + 1e-8)
    )

    bce = F.binary_cross_entropy_with_logits(z, y)

    return bce + (1.0 - dice)


def supervised(out, y, c):

    z, s, n = out[:3]

    loss_main = seg(z, y)

    loss_sem = seg(s, y)

    loss_nuis = seg(n, 1.0 - y)

    return (
        loss_main
        + c["aux"] * (loss_sem + loss_nuis)
    )


def consistency(z, target, weight):

    loss_bce = weighted(
        z,
        target,
        weight,
    )

    probability = torch.sigmoid(z)

    intersection = (
        weight * probability * target
    ).sum()

    denominator = (
        weight * (probability + target)
    ).sum()

    loss_dice = 1.0 - (
        (2.0 * intersection + 1e-5)
        / (denominator + 1e-5)
    )

    return loss_bce + loss_dice


def adv(z, label):

    target = torch.full_like(z, label)

    return F.binary_cross_entropy_with_logits(
        z,
        target,
    )


def weighted(z, target, weight):

    loss = F.binary_cross_entropy_with_logits(
        z,
        target,
        reduction="none",
    )

    return (
        (loss * weight).sum()
        / (weight.sum() + 1e-6)
    )


def ramp(epoch, epochs):

    t = min(
        epoch / max(1, epochs // 2),
        1.0,
    )

    return math.exp(
        -5.0 * (1.0 - t) ** 2
    )


def d_loss(d, labeled, unlabeled, fake, rel):

    valid_l, unc_l = d(labeled)

    valid_u, unc_u = d(unlabeled)

    valid_fake, _ = d(fake.detach())

    target_uncertainty = F.interpolate(
        1.0 - rel,
        size=unc_u.shape[-2:],
        mode="bilinear",
        align_corners=True,
    )

    loss_labeled = (
        adv(valid_l, 1)
        + unc_l.square().mean()
    )

    loss_unlabeled = (
        adv(valid_u, 1)
        + F.mse_loss(
            unc_u,
            target_uncertainty,
        )
    )

    loss_fake = adv(valid_fake, 0)

    return (
        loss_labeled
        + loss_unlabeled
        + loss_fake
    ) / 3.0


def feedback(d, feature):

    validity, uncertainty = d(feature)

    loss_validity = adv(validity, 1)

    loss_uncertainty = uncertainty.square().mean()

    return (
        0.5 * loss_validity
        + loss_uncertainty
    )