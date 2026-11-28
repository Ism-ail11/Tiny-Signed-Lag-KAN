import numpy as np
from scipy.spatial.distance import cdist
from sklearn.svm import SVC

from experiments.svm_baseline import decision, fit_margins


def test_portable_svm_reproduces_one_vs_rest_margins(tmp_path):
    rng = np.random.default_rng(17)
    labels = np.repeat(np.arange(3), 8)
    training = rng.normal(size=(len(labels), 4)) + labels[:, None]
    queries = rng.normal(size=(5, 4))
    gamma, cost = 0.4, 10
    train_kernel = np.exp(-gamma * cdist(training, training, "sqeuclidean"))
    query_kernel = np.exp(-gamma * cdist(queries, training, "sqeuclidean"))
    weights, bias = fit_margins(train_kernel, labels, 3, cost)
    active = (weights != 0).any(1)
    path = tmp_path / "svm.npz"
    np.savez(path, center=np.zeros(4), scale=np.ones(4), components=np.eye(4), gamma=gamma,
             support_vectors=training[active], dual_weights=weights[active], bias=bias)
    expected = []
    for label in range(3):
        svm = SVC(C=cost, kernel="precomputed", class_weight="balanced")
        svm.fit(train_kernel, labels == label)
        expected.append(svm.decision_function(query_kernel))
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_allclose(decision(archive, queries), np.column_stack(expected), atol=1e-10)
