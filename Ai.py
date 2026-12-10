import csv
import os
import random
import urllib.request
from collections import Counter
from statistics import mean, stdev

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
FEATURES = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
CLASSES = ["unacc", "acc", "good", "vgood"]
SEED = 42
FOLDS = 10
OUT = "results"


# ------------------------------------------------------------------ data
def load_data():
    """Return rows (list of dicts) and labels (list of str)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car.data")
    if os.path.exists(path):
        lines = open(path).read().split()
    else:
        lines = urllib.request.urlopen(URL).read().decode().split()
    records = [line.split(",") for line in lines if line]
    rows = [dict(zip(FEATURES, r[:6])) for r in records]
    return rows, [r[6] for r in records]


def stratified_folds(labels, k=FOLDS, seed=SEED):
    """Split row indices into k folds with the same class mix in each."""
    rng, folds = random.Random(seed), [[] for _ in range(k)]
    for cls in CLASSES:
        idx = [i for i, y in enumerate(labels) if y == cls]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds


def majority(labels):
    """Most common class (ties go to the earlier class in CLASSES)."""
    counts = Counter(labels)
    return max(CLASSES, key=lambda c: counts[c])


# ------------------------------------------------------------------ models
# A model is {"rules": [(conditions, class), ...], "default": class}.
# `conditions` is a tuple of (attribute, value) pairs; the first rule that
# matches wins, otherwise the default class is returned.

def train_majority(rows, labels):
    return {"rules": [], "default": majority(labels)}


def train_one_r(rows, labels):
    """Keep the attribute whose value -> majority-class mapping errs least."""
    best = None
    for attr in FEATURES:
        groups = {}
        for row, y in zip(rows, labels):
            groups.setdefault(row[attr], []).append(y)
        mapping = {v: majority(ys) for v, ys in groups.items()}
        errors = sum(mapping[r[attr]] != y for r, y in zip(rows, labels))
        if best is None or errors < best[0]:
            best = (errors, attr, mapping)
    _, attr, mapping = best
    return {"rules": [(((attr, v),), c) for v, c in sorted(mapping.items())],
            "default": majority(labels)}


def laplace(counts):
    """Laplace accuracy (p + 1) / (n + k) of the majority class."""
    return (max(counts) + 1) / (sum(counts) + len(CLASSES))


def find_rule(literals, class_masks, alive, max_len, min_cov, beam):
    """Beam search for the best conjunction among the still-uncovered rows.
    Row sets are stored as integer bitmasks (bit i = row i)."""
    best, frontier = None, [((), alive)]
    for _ in range(max_len):
        candidates = {}
        for conds, mask in frontier:
            used = {a for a, _ in conds}
            for (attr, value), lit in literals.items():
                if attr in used:                       # one test per attribute
                    continue
                new = mask & lit
                if new.bit_count() < min_cov:          # coverage constraint
                    continue
                counts = [(new & m).bit_count() for m in class_masks]
                score = (laplace(counts), sum(counts))  # ties -> more coverage
                key = frozenset(conds + ((attr, value),))
                candidates[key] = (score, conds + ((attr, value),), new)
        if not candidates:
            break
        ranked = sorted(candidates.values(), key=lambda c: c[0],
                        reverse=True)[:beam]
        if best is None or ranked[0][0] > best[0]:
            best = ranked[0]
        frontier = [(c[1], c[2]) for c in ranked]
    return best


def train_cn2(rows, labels, max_len=6, min_cov=2, beam=5):
    """Sequential covering: learn a rule, remove what it covers, repeat."""
    literals = {}
    for i, row in enumerate(rows):
        for attr in FEATURES:
            key = (attr, row[attr])
            literals[key] = literals.get(key, 0) | (1 << i)
    class_masks = [sum(1 << i for i, y in enumerate(labels) if y == c)
                   for c in CLASSES]
    alive, rules = (1 << len(rows)) - 1, []
    while alive:
        best = find_rule(literals, class_masks, alive, max_len, min_cov, beam)
        if best is None:
            break
        _, conds, mask = best
        counts = [(mask & m).bit_count() for m in class_masks]
        rules.append((conds, CLASSES[counts.index(max(counts))]))
        alive &= ~mask
    rest = [y for i, y in enumerate(labels) if alive >> i & 1] or labels
    return {"rules": rules, "default": majority(rest)}


def predict_one(model, row):
    """First matching rule fires; otherwise the default class."""
    for conds, cls in model["rules"]:
        if all(row[a] == v for a, v in conds):
            return cls
    return model["default"]


def size(model):
    """Interpretability proxies: rules (incl. default) and total conditions."""
    return len(model["rules"]) + 1, sum(len(c) for c, _ in model["rules"])


# ------------------------------------------------------------------ metrics
def confusion(y_true, y_pred):
    """cm[actual][predicted] counts."""
    cm = {a: {p: 0 for p in CLASSES} for a in CLASSES}
    for a, p in zip(y_true, y_pred):
        cm[a][p] += 1
    return cm


def recall_of(cm, c):
    total = sum(cm[c].values())
    return cm[c][c] / total if total else 0.0


def macro_f1(cm):
    f1s = []
    for c in CLASSES:
        predicted = sum(cm[a][c] for a in CLASSES)
        p = cm[c][c] / predicted if predicted else 0.0
        r = recall_of(cm, c)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return mean(f1s)


def accuracy(cm):
    return sum(cm[c][c] for c in CLASSES) / sum(sum(r.values()) for r in cm.values())


# ------------------------------------------------------------------ evaluation
def cross_validate(train_fn, rows, labels, **kwargs):
    """Stratified 10-fold CV. Returns per-fold scores and the pooled matrix."""
    fold_scores, pooled_true, pooled_pred, attrs = [], [], [], []
    for test_idx in stratified_folds(labels):
        held_out = set(test_idx)
        train_idx = [i for i in range(len(rows)) if i not in held_out]
        model = train_fn([rows[i] for i in train_idx],
                         [labels[i] for i in train_idx], **kwargs)
        y_true = [labels[i] for i in test_idx]
        y_pred = [predict_one(model, rows[i]) for i in test_idx]
        cm = confusion(y_true, y_pred)
        n_rules, n_conds = size(model)
        fold_scores.append({"accuracy": accuracy(cm), "macro_f1": macro_f1(cm),
                            "rules": n_rules, "conditions": n_conds})
        pooled_true += y_true
        pooled_pred += y_pred
        if train_fn is train_one_r:
            attrs.append(model["rules"][0][0][0][0])
    return fold_scores, confusion(pooled_true, pooled_pred), attrs


def summarise(fold_scores):
    col = lambda k: [f[k] for f in fold_scores]
    return {"accuracy": mean(col("accuracy")), "accuracy_sd": stdev(col("accuracy")),
            "macro_f1": mean(col("macro_f1")), "macro_f1_sd": stdev(col("macro_f1")),
            "rules": mean(col("rules")), "conditions": mean(col("conditions"))}


# ------------------------------------------------------------------ output
def save_table(name, key, records):
    """Print a list of dicts as an aligned table and save it as CSV."""
    fields = [key] + [k for k in records[0] if k != key]
    rounded = [{k: round(v, 3) if isinstance(v, float) else v
                for k, v in r.items()} for r in records]
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rounded)
    widths = [max(len(str(r[k])) for r in rounded + [{k: k}]) for k in fields]
    print("  ".join(k.ljust(w) for k, w in zip(fields, widths)))
    for r in rounded:
        print("  ".join(str(r[k]).ljust(w) for k, w in zip(fields, widths)))
    print()


def format_matrix(cm):
    lines = ["actual\\pred " + " ".join(f"{c:>6}" for c in CLASSES)]
    for a in CLASSES:
        lines.append(f"{a:<11} " + " ".join(f"{cm[a][p]:>6}" for p in CLASSES))
    return "\n".join(lines)


# ------------------------------------------------------------------ experiments
def main():
    os.makedirs(OUT, exist_ok=True)
    rows, labels = load_data()
    shares = Counter(labels)
    print(f"{len(rows)} instances; class share (%): " +
          ", ".join(f"{c} {100 * shares[c] / len(labels):.1f}" for c in CLASSES) + "\n")

    # 1) Main comparison
    models = {"Majority": train_majority, "OneR": train_one_r, "CN2 list": train_cn2}
    main_rows, recall_rows, matrices = [], [], []
    for name, fn in models.items():
        scores, cm, attrs = cross_validate(fn, rows, labels)
        main_rows.append({"model": name, **summarise(scores)})
        recall_rows.append({"model": name, **{c: recall_of(cm, c) for c in CLASSES}})
        matrices.append(f"{name} (rows = actual, columns = predicted)\n"
                        f"{format_matrix(cm)}\n")
        if attrs:
            print("OneR attribute chosen per fold:", dict(Counter(attrs)), "\n")
    print("Table 1 - 10-fold CV (mean and SD):")
    save_table("main_results", "model", main_rows)
    print("Per-class recall:")
    save_table("per_class_recall", "model", recall_rows)
    print("\n".join(matrices))
    open(f"{OUT}/confusion_matrices.txt", "w").write("\n".join(matrices))

    # 2) Effect of maximum rule length
    records = []
    for max_len in range(1, 7):
        scores, _, _ = cross_validate(train_cn2, rows, labels, max_len=max_len)
        records.append({"max_conditions": max_len, **summarise(scores)})
    print("CN2 - maximum conditions per rule:")
    save_table("ablation_max_conditions", "max_conditions", records)

    # 3) Effect of minimum coverage
    records = []
    for min_cov in [1, 2, 5, 10, 20]:
        scores, _, _ = cross_validate(train_cn2, rows, labels, min_cov=min_cov)
        records.append({"min_coverage": min_cov, **summarise(scores)})
    print("CN2 - minimum coverage:")
    save_table("ablation_min_coverage", "min_coverage", records)

    # 4) Rules learned from the full dataset (for the Results section)
    lines = []
    for name, fn in [("OneR", train_one_r), ("CN2 list", train_cn2)]:
        model = fn(rows, labels)
        lines.append(f"=== {name} ({size(model)[0]} rules incl. default) ===")
        for i, (conds, cls) in enumerate(model["rules"], 1):
            text = " AND ".join(f"{a} = {v}" for a, v in conds)
            lines.append(f"{i:>3}. IF {text} THEN {cls}")
        lines.append(f"     ELSE {model['default']}\n")
    open(f"{OUT}/learned_rules.txt", "w").write("\n".join(lines))
    print("\n".join(lines[:14]), "...")


if __name__ == "__main__":
    main()