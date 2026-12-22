"""Market partitions and estimators trained only on a supplied coalition."""

import numpy as np
from scipy.special import expit, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def market(y, seed, kind, m=8, per_seller=300, alpha=0.5, minimum=30):
    """Return disjoint indices relative to train_pool and realized size quantiles."""
    rng = np.random.default_rng(seed)
    n = m * per_seller
    if n > len(y) or per_seller < minimum or minimum < 1 or alpha <= 0:
        raise ValueError("Infeasible market")
    rows = rng.choice(len(y), n, replace=False)
    if kind not in ("quantity", "label"):
        raise ValueError(kind)
    sellers = [[] for _ in range(m)]
    partitions = (
        [rows]
        if kind == "quantity"
        else [rows[y[rows] == c] for c in np.unique(y[rows])]
    )
    for partition in partitions:
        counts = rng.multinomial(len(partition), rng.dirichlet(np.full(m, alpha)))
        for seller, block in zip(sellers, np.split(partition, np.cumsum(counts)[:-1])):
            seller.extend(block)
    for seller in sellers:
        rng.shuffle(seller)
    for seller in sellers:
        while len(seller) < minimum:
            donor = max(sellers, key=len)
            seller.append(donor.pop())
    sellers = [np.asarray(s, dtype=int) for s in sellers]
    return sellers, np.quantile(list(map(len, sellers)), [0, 0.25, 0.5, 0.75, 1])


def inject(X, y, indices, kind, seed, schema, eta=0.3, redundant=(), classes=None):
    """Return counterfactual copies at fixed market size and a realized-change audit."""
    if not 0 <= eta <= 1 or not len(indices):
        raise ValueError("Invalid pollution fraction or seller")
    rng = np.random.default_rng(seed)
    rows = rng.choice(indices, round(eta * len(indices)), replace=False)
    x2, y2 = X.copy(), y.copy()
    if kind == "duplicate":
        clean = np.setdiff1d(indices, rows)
        if not len(clean):
            raise ValueError("No clean donor")
        donor = rng.choice(clean, len(rows))
        x2[rows], y2[rows] = X[donor], y[donor]
    elif kind == "random_features":
        # Resample each attribute independently; copy one-hot blocks atomically.
        blocks = list(schema.get("onehot_groups", {}).values())
        covered = {i for a, b in blocks for i in range(a, b)}
        for a, b in blocks + [
            (i, i + 1) for i in range(X.shape[1]) if i not in covered
        ]:
            x2[rows, a:b] = X[rng.choice(indices, len(rows)), a:b]
    elif kind == "shuffle":
        y2[rows] = rng.permutation(y[rows])
    elif kind == "flip":
        classes = np.unique(y) if classes is None else np.asarray(classes)
        y2[rows] = classes[(np.searchsorted(classes, y[rows]) + 1) % len(classes)]
    elif kind == "redundant":
        cols = np.asarray(redundant, dtype=int)
        if not len(cols):
            raise ValueError("Supply a prespecified redundant continuous subspace")
        if not set(cols) <= set(schema["continuous_indices"]):
            raise ValueError("Redundant columns must be continuous")
        at = np.ix_(rows, cols)
        center = X[np.ix_(indices, cols)].mean(0)
        x2[at] = center + 2 * (X[at] - center)
    else:
        raise ValueError(kind)
    return (
        x2,
        y2,
        dict(
            rows=rows,
            actual_label_change_rate=float(np.mean(y2[indices] != y[indices])),
        ),
    )


class CoalitionModel:
    def __init__(self, kind, continuous, seed, *, calibrate_svm=True):
        self.calibrate_svm = calibrate_svm
        self.calibrator = None
        self.calibration_mode = None
        self.kind, self.continuous, self.seed = kind, list(continuous), seed
        self.scaler = None

    def transform(self, x):
        if self.scaler is None:
            return x
        z = x.copy().astype(np.float32)
        z[:, self.continuous] = self.scaler.transform(z[:, self.continuous])
        return z

    def fit(self, x, y):
        if self.continuous:
            self.scaler = StandardScaler().fit(x[:, self.continuous])
        if len(np.unique(y)) == 1:
            self.model = DummyClassifier(strategy="constant", constant=y[0])
        elif self.kind == "LR":
            self.model = LogisticRegression(
                max_iter=400, tol=0.0003, random_state=self.seed
            )
        elif self.kind == "SVM":
            self.model = SVC(C=1, kernel="rbf", gamma="scale", random_state=self.seed)
        elif self.kind == "GBDT":
            self.model = GradientBoostingClassifier(
                n_estimators=60,
                learning_rate=0.12,
                max_depth=2,
                max_features="sqrt",
                subsample=0.85,
                random_state=self.seed,
            )
        elif self.kind == "MLP":
            self.model = MLPClassifier(
                hidden_layer_sizes=(32,),
                max_iter=3000,
                batch_size="auto",
                learning_rate_init=0.003,
                tol=0.0005,
                n_iter_no_change=12,
                random_state=self.seed,
            )
        else:
            raise ValueError(self.kind)
        self.model.fit(self.transform(x), y)
        if self.kind == "SVM" and self.calibrate_svm and len(self.model.classes_) > 1:
            least = np.unique(y, return_counts=True)[1].min()
            if least >= 2:
                folds = min(3, int(least))
                transform = ColumnTransformer(
                    [("continuous", StandardScaler(), self.continuous)],
                    remainder="passthrough",
                )
                base = make_pipeline(transform, SVC(C=1, kernel="rbf", gamma="scale"))
                cv = StratifiedKFold(
                    n_splits=folds, shuffle=True, random_state=self.seed
                )
                self.calibrator = CalibratedClassifierCV(
                    base, method="sigmoid", cv=cv, ensemble=False
                ).fit(x, y)
                self.calibration_mode = f"{folds}-fold Platt"
            else:
                self.calibration_mode = "symmetric sigmoid"
        return self

    def predict(self, x):
        return self.model.predict(self.transform(x))

    def predict_proba(self, x):
        if self.calibrator is not None:
            return self.calibrator.predict_proba(x)
        if self.calibration_mode == "symmetric sigmoid":
            margin = self.model.decision_function(self.transform(x))
            if margin.ndim == 1:
                positive = expit(margin)
                return np.column_stack([1 - positive, positive])
            return softmax(margin, axis=1)
        return self.model.predict_proba(self.transform(x))


def counterfactual_market(
    X, y, sellers, kind, schema, reference_sv, seed, eta=0.3, count=1, redundant=()
):
    """reference_sv(X,y,sellers) evaluates a fixed independent reference game."""
    before = np.asarray(reference_sv(X, y, sellers))
    positive = np.flatnonzero(before > 0)
    if count not in (1, 2) or len(positive) < count:
        raise ValueError(
            "Insufficient positive contributors for requested intervention"
        )
    ranks = positive[np.argsort(before[positive], kind="stable")]
    start = (len(ranks) - count) // 2
    targets = ranks[start : start + count]
    x2, y2 = X.copy(), y.copy()
    changes = []
    for j in targets:
        x2, y2, change = inject(
            x2,
            y2,
            sellers[j],
            kind,
            seed + int(j),
            schema,
            eta,
            redundant,
            np.unique(y),
        )
        changes.append(change)
    after = np.asarray(reference_sv(x2, y2, sellers))
    return (
        x2,
        y2,
        dict(sellers=targets, changes=changes, sv_before=before, sv_after=after),
    )
