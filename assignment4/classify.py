"""Task A: independent SVM scans using the supplied fixed folds."""

from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC

from common import SEED, best, evaluate, pipeline, record

LINEAR_C = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
RBF_C = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
GAMMA = ["scale", 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]


def svm(kernel, C=1.0, gamma="scale", scale=True):
    return pipeline(SVC(kernel=kernel, C=C, gamma=gamma, random_state=SEED), scale)


def run(data):
    linear = [record({"C": C}, evaluate(svm("linear", C), data.X, data.y,
                                      data.cv, "classification")) for C in LINEAR_C]
    rbf = [record({"C": C, "gamma": gamma},
                  evaluate(svm("rbf", C, gamma), data.X, data.y, data.cv, "classification"))
           for C in RBF_C for gamma in GAMMA]
    return {
        "linear_scan": linear, "rbf_scan": rbf,
        "linear_baseline": next(r for r in linear if r["params"]["C"] == 1),
        "rbf_baseline": next(r for r in rbf if r["params"] == {"C": 1.0, "gamma": "scale"}),
        "linear_best": best(linear, "auc"), "rbf_best": best(rbf, "auc"),
        "dummy": evaluate(pipeline(DummyClassifier(strategy="most_frequent"), False),
                          data.X, data.y, data.cv, "classification"),
    }
