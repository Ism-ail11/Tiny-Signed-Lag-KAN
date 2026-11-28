"""An RBF-SVM on pooled pose and signed-lag features with a portable checkpoint."""

import time

import numpy as np
from scipy.spatial.distance import cdist
from torch import cat
from torch.nn.functional import adaptive_avg_pool1d

from .metrics import compute, temperature
from .training import ordered_batches, record_scores


CHECKPOINT = "model.svm.npz"


def descriptors(data, split):
    rows = []
    indices = data.splits[split]
    for batch in ordered_batches(indices, 128):
        lag, pose, _ = data.batch(batch, "cpu", dual_pose=True)
        views = pose.reshape(len(batch) * 2, -1, pose.shape[-1])
        segments = adaptive_avg_pool1d(views.transpose(1, 2), 6).flatten(1)
        velocity = views.diff(dim=1, prepend=views[:, :1]).abs().mean(1)
        summary = cat((segments, views.std(dim=1, unbiased=False), velocity), dim=1)
        pooled_lags = adaptive_avg_pool1d(lag, 8).flatten(1)
        rows.append(cat((summary.reshape(len(batch), -1), pooled_lags), dim=1).numpy())
    return np.concatenate(rows), data.labels[indices]


def project(features, center, scale, components):
    return ((features - center) / scale) @ components.T


def decision(archive, features):
    points = project(features, archive["center"], archive["scale"], archive["components"])
    distances = cdist(points, archive["support_vectors"], metric="sqeuclidean")
    kernel = np.exp(-float(archive["gamma"]) * distances)
    return kernel @ archive["dual_weights"] + archive["bias"]


def predict_saved(path, data, split):
    features, labels = descriptors(data, split)
    with np.load(path, allow_pickle=False) as archive:
        return decision(archive, features), labels


def fit_margins(kernel, labels, classes, cost):
    from sklearn.svm import SVC

    weights = np.zeros((len(labels), classes))
    bias = np.empty(classes)
    for label in range(classes):
        model = SVC(C=cost, kernel="precomputed", class_weight="balanced")
        model.fit(kernel, labels == label)
        weights[model.support_, label] = model.dual_coef_[0]
        bias[label] = model.intercept_[0]
    return weights, bias


def fit_svm(data, folder, seed):
    from sklearn.decomposition import PCA

    started = time.perf_counter()
    features, train_labels = descriptors(data, "train")
    val_features, val_labels = descriptors(data, "val")
    center = features.mean(0, dtype=np.float64).astype(np.float32)
    scale = features.std(0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale > 1e-4, scale, 1.0)
    rank = min(128, len(features) - 1, features.shape[1])
    pca = PCA(n_components=rank, svd_solver="randomized", random_state=seed)
    pca.fit((features - center) / scale)
    center += scale * pca.mean_
    components = pca.components_
    train_points = project(features, center, scale, components)
    val_points = project(val_features, center, scale, components)
    train_distances = cdist(train_points, train_points, metric="sqeuclidean")
    val_distances = cdist(val_points, train_points, metric="sqeuclidean")
    median_distance = max(float(np.median(train_distances[np.triu_indices(len(train_points), k=1)])), 1e-8)
    trials = []
    best = (-1.0, -np.inf)
    for factor in (0.5, 1.0, 2.0):
        gamma = factor / median_distance
        kernel = np.exp(-gamma * train_distances)
        validation_kernel = np.exp(-gamma * val_distances)
        for cost in (1.0, 10.0, 100.0):
            weights, bias = fit_margins(kernel, train_labels, data.num_classes, cost)
            logits = validation_kernel @ weights + bias
            score = compute(logits, val_labels, temperature(logits, val_labels))
            trials.append({"cost": cost, "gamma": gamma, "top1": score["top1"], "nll": score["nll"]})
            objective = (score["top1"], -score["nll"])
            if objective > best:
                best = objective
                chosen = cost, gamma, weights, bias
            print(f"{folder.parent.name}/{folder.name} C={cost:g}, gamma factor={factor:g}: "
                  f"validation {score['top1']:.3f}", flush=True)

    cost, gamma, weights, bias = chosen
    support = (weights != 0).any(axis=1)
    arrays = {"center": center, "scale": scale, "components": components, "gamma": np.array(gamma),
              "support_vectors": train_points[support], "dual_weights": weights[support], "bias": bias}
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / CHECKPOINT
    temporary = checkpoint.with_suffix(".part.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(checkpoint)
    config = {"kind": "rbf_svm", "classes": data.num_classes, "pca_components": rank,
              "support_vectors": int(support.sum())}
    training = {"kernel": "rbf", "multi_class": "one-vs-rest", "class_weight": "balanced",
                "cost": cost, "gamma": gamma, "validation_trials": trials}
    with np.load(checkpoint, allow_pickle=False) as archive:
        validation = decision(archive, val_features), val_labels
    test = predict_saved(checkpoint, data, "test")
    record_scores(folder, data, seed, validation, test, model=config, training=training,
                  output=checkpoint, parameters=sum(value.size for value in arrays.values()),
                  elapsed=time.perf_counter() - started)
