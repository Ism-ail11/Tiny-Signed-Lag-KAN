"""Rank whole event pairs using class-balanced contrastive attribution."""

import numpy as np
import torch

from xai.contrastive import bands, explain


@torch.no_grad()
def rank_pairs(teacher, data, device, seed=0, limit=3072, batch_size=96):
    rng = np.random.default_rng(seed)
    validation = data.splits["val"]
    if len(validation) > limit:
        validation = np.sort(rng.choice(validation, size=limit, replace=False))
    totals = np.zeros((data.num_classes, len(teacher.config.pairs)), dtype=np.float64)
    counts = np.zeros(data.num_classes, dtype=np.int64)
    teacher.eval()
    for indices in np.array_split(validation, max(1, int(np.ceil(len(validation) / batch_size)))):
        lag, pose, labels = data.batch(indices, device)
        logits, _, static = teacher(lag, pose, return_parts=True)
        wrong = logits.clone()
        wrong.scatter_(1, labels[:, None], -torch.inf)
        foil = wrong.argmax(1)
        order = explain(teacher, lag, pose, labels, foil, "order", pose_logits=static)
        spacing = explain(teacher, lag, pose, labels, foil, "spacing", pose_logits=static)
        strength = (
            bands(order.contributions, teacher.lag_grid).abs().sum(-1)
            + bands(spacing.contributions, teacher.lag_grid).abs().sum(-1)
        ).cpu().numpy()
        np.add.at(totals, labels.cpu().numpy(), strength)
        np.add.at(counts, labels.cpu().numpy(), 1)
    per_class = totals[counts > 0] / counts[counts > 0, None]
    # The upper quantile helps preserve cues used strongly by a minority of labels.
    relevance = per_class.mean(0) + 0.25 * np.quantile(per_class, 0.9, axis=0)
    order = np.argsort(-relevance, kind="stable")
    return [teacher.config.pairs[i] for i in order], relevance
