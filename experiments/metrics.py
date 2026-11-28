"""Classification, calibration, uncertainty and pairwise recognition metrics."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def accuracy_at_k(logits, labels, k):
    k = min(k, logits.shape[1])
    choices = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    return float((choices == labels[:, None]).any(1).mean())


def calibration(probabilities, labels, bins=12):
    confidence = probabilities.max(1)
    hits = probabilities.argmax(1) == labels
    slot = np.minimum((confidence * bins).astype(int), bins - 1)
    count = np.bincount(slot, minlength=bins)
    avg_score = np.bincount(slot, weights=confidence, minlength=bins) / np.maximum(count, 1)
    avg_accuracy = np.bincount(slot, weights=hits, minlength=bins) / np.maximum(count, 1)
    ece = float((count * np.abs(avg_score - avg_accuracy)).sum() / len(labels))
    return ece, avg_score, avg_accuracy, count


def temperature(logits, labels):
    def objective(t):
        scaled = logits / np.exp(t)
        return (logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]).mean()
    result = minimize_scalar(objective, bounds=(-2.3, 2.3), method="bounded")
    return float(np.exp(result.x))


def confusion_foils(logits, labels):
    """One plausible rival per class, chosen exclusively on validation."""
    classes = logits.shape[1]
    ranking = logits.copy()
    ranking[np.arange(len(labels)), labels] = -np.inf
    best_wrong = ranking.argmax(1)
    priors = np.bincount(best_wrong, minlength=classes)
    rivals = np.empty(classes, dtype=int)
    for label in range(classes):
        counts = np.bincount(best_wrong[labels == label], minlength=classes)
        score = counts + priors / max(len(labels), 1)
        score[label] = -1
        rivals[label] = score.argmax()
    return rivals


def bootstrap_accuracy(logits, labels, seed=123, draws=1000):
    rng = np.random.default_rng(seed)
    hits = logits.argmax(1) == labels
    distribution = rng.binomial(len(hits), hits.mean(), size=draws) / len(hits)
    return [float(x) for x in np.quantile(distribution, [0.025, 0.975])]


def compute(logits, labels, calibrated_temperature=1.0, foils=None):
    scores = logits / calibrated_temperature
    p = softmax(scores, axis=1)
    decision = logits.argmax(1)
    ece, _, _, _ = calibration(p, labels)
    width = logits.shape[1]
    observed = np.bincount(labels, minlength=width)
    predicted = np.bincount(decision, minlength=width)
    good = np.bincount(labels[labels == decision], minlength=width)
    keep = observed > 0
    macro = (2 * good[keep] / (observed[keep] + predicted[keep])).mean()
    out = {
        "top1": float((decision == labels).mean()),
        "top5": accuracy_at_k(scores, labels, 5),
        "macro_f1": float(macro),
        "ece": ece,
        "nll": float((logsumexp(scores, axis=1) - scores[np.arange(len(labels)), labels]).mean()),
        "n": int(len(labels)),
    }
    if foils is not None:
        actual = logits[np.arange(len(labels)), labels]
        alternative = logits[np.arange(len(labels)), foils[labels]]
        out["paired_accuracy"] = float(np.mean(actual > alternative) + 0.5 * np.mean(actual == alternative))
    return out
