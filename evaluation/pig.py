"""Score aligned PIG-format predictions against one or more references."""
import argparse
import json
import math
import re
from pathlib import Path


def read(path):
    return parse(Path(path).read_text(encoding="utf-8-sig"), path)


def parse(text, path):
    keys, labels = [], []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith(("//", "#")):
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError(f"{path}:{i}: expected eight fields")
        ident, on, off, pitch, attack, release, hand, finger = fields
        start, end = float(on), float(off)
        if not (math.isfinite(start) and math.isfinite(end) and start < end
                and re.fullmatch(r"[A-G][#b]*[0-9]", pitch)
                and all(0 <= int(v) <= 127 for v in (attack, release))
                and hand in ("0", "1")
                and re.fullmatch(r"-?[1-5](_-?[1-5])?", finger)):
            raise ValueError(f"{path}:{i}: invalid note or fingering")
        if (hand == "1") != finger.startswith("-"):
            raise ValueError(f"{path}:{i}: channel and press sign disagree")
        keys.append((ident, start, end, pitch, hand))
        labels.append(finger)
    if not keys or len({key[0] for key in keys}) != len(keys):
        raise ValueError(f"{path}: empty score or duplicate IDs")
    return keys, labels


def errors(pred, refs, soft, hard):
    # Official protocol partitions by predicted hand, then allows a change
    # of reference at a penalty determined by agreement on the preceding note.
    total = 0
    for left in [False, True]:
        previous = None
        costs = [0] * len(refs)
        for i, finger in enumerate(pred):
            if (finger < 0) != left:
                continue
            best = min(costs)
            groups = {}
            if previous is not None:
                for ref, value in zip(refs, costs):
                    key = ref[previous]
                    groups[key] = min(groups.get(key, value), value)
            costs = [
                min(value, best + hard,
                    groups[ref[previous]] + soft if previous is not None else value)
                + (ref[i] != finger)
                for ref, value in zip(refs, costs)
            ]
            previous = i
        total += min(costs)
    return total


def _equal_penalty_errors(pred, refs, penalty):
    """Exact score for complete integer press rows and equal nonnegative penalties.

    With zero penalty each note may independently choose any reference. For
    an equal positive penalty, changing reference has one constant cost
    regardless of the preceding label, so its grouping is unnecessary.
    Predicted-hand partitioning is retained in the latter case.
    """
    if penalty == 0:
        return sum(all(ref[i] != finger for ref in refs)
                   for i, finger in enumerate(pred))
    total = 0
    for left in (False, True):
        costs = [0] * len(refs)
        for i, finger in enumerate(pred):
            if (finger < 0) != left:
                continue
            switch = min(costs) + penalty
            costs = [min(value, switch) + (ref[i] != finger)
                     for ref, value in zip(refs, costs)]
        total += min(costs)
    return total


def evaluate(estimate, references, *, predict_hands=False):
    keys, labels = read(estimate)
    if not references:
        raise ValueError("missing reference")
    return evaluate_rows(keys, labels, ((path, *read(path)) for path in references),
                         predict_hands=predict_hands)


def evaluate_rows(keys, labels, references, *, predict_hands=False):
    """Score already parsed rows without rereading the reference files."""
    refs = []
    for path, other, fingers in references:
        if predict_hands:
            aligned = [k[:-1] for k in keys] == [k[:-1] for k in other]
        else:
            aligned = keys == other
        if not aligned:
            raise ValueError(f"{path}: note identity or order mismatch")
        refs.append(fingers)
    if not refs:
        raise ValueError("missing reference")
    n = len(labels)
    general = sum(a == b for r in refs for a, b in zip(labels, r)) / (n * len(refs))

    def presses(row):
        return [int(f.split("_")[0]) for f in row]

    pred = presses(labels)
    actual = [presses(r) for r in refs]
    result = {"general": general}
    complete = all(len(row) == n for row in actual)
    for name, soft, hard in [("highest", 10000, 10000), ("soft", 0, 0),
                              ("recombination", 1, 10000)]:
        count = (_equal_penalty_errors(pred, actual, soft)
                 if complete and soft == hard else errors(pred, actual, soft, hard))
        result[name] = (n - count) / n
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estimate")
    parser.add_argument("references", nargs="+")
    parser.add_argument("--predict-hands", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.estimate, args.references, predict_hands=args.predict_hands)))
