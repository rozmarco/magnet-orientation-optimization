"""
classification_objective.py

Given two point clouds of sensor field readings (class A: contact
above, class B: contact below), computes separability metrics usable
as a design-optimization objective.
"""

import numpy as np
from sklearn.svm import LinearSVC


def fisher_ratio(B_a, B_b):
    """
    Smooth, cheap separability proxy (Fisher discriminant ratio).
    Higher is better. Good for the outer design-optimization loop
    since it's fast and doesn't require fitting a classifier per
    iteration.
    """
    mu_a, mu_b = B_a.mean(axis=0), B_b.mean(axis=0)
    between = np.sum((mu_a - mu_b) ** 2)
    within = np.trace(np.cov(B_a.T)) + np.trace(np.cov(B_b.T))
    return between / (within + 1e-12)


def svm_margin(B_a, B_b, C=1.0):
    """
    Fits a soft-margin linear SVM between the two point clouds.

    Returns:
        margin: 2 / ||w|| (geometric margin, in field units)
        acc:    training accuracy (fraction correctly classified)
        clf:    fitted classifier, usable directly as the runtime
                above/below classifier

    Unlike fisher_ratio, this gives you an actual guarantee-oriented
    number (does a hyperplane separate the clouds, and how cleanly)
    plus a deployable model, at the cost of being slower and
    non-smooth w.r.t. design variables (fine for gradient-free
    optimizers like differential_evolution; not for gradient-based
    ones).
    """
    X = np.vstack([B_a, B_b])
    y = np.concatenate([np.ones(len(B_a)), -np.ones(len(B_b))])
    clf = LinearSVC(C=C, max_iter=20000)
    clf.fit(X, y)
    w = clf.coef_[0]
    margin = 2.0 / (np.linalg.norm(w) + 1e-12)
    acc = clf.score(X, y)
    return margin, acc, clf
