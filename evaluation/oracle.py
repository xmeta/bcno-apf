"""Label-aware fixed-hand constraint audit. Never used by inference."""
import json
import sys
from collections import Counter
from heapq import heappop, heappush
from math import isfinite
from pathlib import Path

from compare import load_manifest
from pig import read
from predict import score

# Practical maxima in src/bem.rs, in semitones for BEM and relaxed.
# Classic retains the historical 14-key lattice coordinate.
LIMITS = {(1, 2): 10, (1, 3): 12, (1, 4): 14, (1, 5): 15,
          (2, 3): 5, (2, 4): 7, (2, 5): 10, (3, 4): 4, (3, 5): 7, (4, 5): 5}


def position(pitch, hand, rule="classic"):
    midi = (12 * (int(pitch[-1]) + 1) + "C D EF G A B".index(pitch[0])
            + pitch.count("#") - pitch.count("b"))
    if not 21 <= midi <= 108:
        raise ValueError("outside keyboard")
    p = 124 - midi if hand == "1" else midi
    if rule != "classic":
        return p  # BEM-1 Parncutt and relaxed spans are semitones
    return 14 * (p // 12) + (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12)[p % 12]


def conflict(x, f, y, g, rule):
    if f == g:
        return "occupancy"
    if (x - y) * (f - g) <= 0:
        return "ordering"
    if rule == "classic":
        limit = 4 + 3 * abs(f - g)
    else:
        limit = LIMITS[min(f, g), max(f, g)] + (2 if rule == "relaxed" else 0)
    if rule != "classic" and (min(f, g), max(f, g)) == (2, 5) and abs(x - y) < 2:
        return "span"
    if abs(x - y) > limit:
        return "span"
    return None


def diagnose(notes, path, rule):
    held, counts = [], Counter()
    for on, off, x, i in notes:
        held = [(end, y, g) for end, y, g in held if end > on]
        for _, y, g in held:
            reason = conflict(x, path[i], y, g, rule)
            if reason:
                counts[reason] += 1
        held.append((off, x, path[i]))
    return counts


def solve(notes, votes, rule):
    # State retains only held notes. Each layer is ordered by prefix rank.
    layer = [((), 0, -1)]
    from array import array
    # Parent indices are bounded by Python's maximum sequence length;
    # signed 64-bit storage is sufficient on supported 32/64-bit runtimes.
    # On a wider runtime keep arbitrary-precision parent indices.
    trace = array('q') if sys.maxsize <= (1 << 63) - 1 else []
    fingers = bytearray()
    # All winning children of a layer share its original note index.
    indices = []
    for t, (on, off, x, i) in enumerate(notes):
        indices.append(i)
        next_on = notes[t+1][0] if t+1 < len(notes) else float("inf")
        best = {}
        for rank, (held, total, parent) in enumerate(layer):
            for f in range(1, 6):
                if any(conflict(x, f, y, g, rule) for _, y, g in held):
                    continue
                state = tuple(h for h in held + ((off, x, f),) if h[0] > next_on)
                row = (total - votes[i][f], rank, f, parent)
                if state not in best or row < best[state]:
                    best[state] = row
        if not best:
            return None
        layer = []
        for state, (cost, _, f, parent) in sorted(best.items(), key=lambda kv: kv[1][1:3]):
            layer.append((state, cost, len(trace)))
            trace.append(parent)
            fingers.append(f)
    _, cost, node = layer[0]
    path = {}
    while node != -1:
        node, f = trace[node], fingers[node]
        path[indices.pop()] = f
    if diagnose(notes, path, rule) or sum(votes[i][f] for i, f in path.items()) != -cost:
        raise RuntimeError("oracle replay failed")
    return -cost, path


class ResourceLimit(RuntimeError):
    pass


def overlap_frontier(notes):
    """List prior overlapping row indices and their last use in row order."""
    last = list(range(len(notes)))
    overlaps = [[] for _ in notes]
    # Validated external input has finite positive-duration intervals. Preserve
    # the previous pairwise logic for any other direct internal callers.
    def valid_time(value):
        return type(value) is int or (type(value) is float and isfinite(value))

    if any(not (valid_time(on) and valid_time(off) and on < off)
           for on, off, _, _ in notes):
        for t, (on, off, _, _) in enumerate(notes):
            for j, (a, b, _, _) in enumerate(notes[:t]):
                if a < off and on < b:
                    overlaps[t].append(j)
                    last[j] = t
        return last, overlaps
    active = set()
    ends = []
    for t in sorted(range(len(notes)), key=lambda i: notes[i][0]):
        on, off, _, _ = notes[t]
        while ends and ends[0][0] <= on:
            _, j = heappop(ends)
            active.remove(j)
        for j in active:
            a, b = sorted((j, t))
            overlaps[b].append(a)
            last[a] = max(last[a], b)
        active.add(t)
        heappush(ends, (off, t))
    for prior in overlaps:
        prior.sort()
    return last, overlaps


def reference_frontier(layer, refs, previous, soft, hard):
    """Minimize reference switches for each common held-note state."""
    grouped = {}
    for (held, r), cost in layer.items():
        grouped.setdefault(held, {})[r] = cost
    for held, costs in grouped.items():
        best = min(costs.values())
        if previous is None:
            yield held, [best] * len(refs)
            continue
        agreement = {}
        for r, cost in costs.items():
            label = refs[r][previous]
            agreement[label] = min(agreement.get(label, float("inf")), cost)
        yield held, [min(costs.get(q, float("inf")), best + hard,
                         agreement[ref[previous]] + min(soft, hard)
                     if ref[previous] in agreement else float("inf"))
                     for q, ref in enumerate(refs)]


def free_switch_oracle(notes, refs, last, overlaps, rule, max_states, stats):
    """Unrestricted reference switches: retain only the best cost per held state.

    With zero switch costs, min over previous and next references commutes
    with min over held states. The per-note mismatch is zero exactly when
    some reference has that press finger. The existing result is a cost,
    not a reference path. Every reference slot remains logically reachable at
    each held state, so count those slots for the existing budget/peak
    contract without storing them.
    """
    count = len(refs)
    layer = {(): 0}
    for t, (_, _, x, i) in enumerate(notes):
        available = {ref[i] for ref in refs}
        nxt = {}
        for held, cost in layer.items():
            assigned = dict(held)
            for f in range(1, 6):
                if any(conflict(x, f, notes[j][2], assigned[j], rule)
                       for j in overlaps[t]):
                    continue
                state = tuple((j, g) for j, g in held + ((t, f),)
                              if last[j] > t)
                value = cost + (f not in available)
                if value < nxt.get(state, float("inf")):
                    nxt[state] = value
                    if len(nxt) * count > max_states:
                        if stats is not None:
                            stats["peak_states"] = max_states + 1
                        raise ResourceLimit('frontier state limit')
        if stats is not None:
            stats['peak_states'] = max(stats['peak_states'], len(nxt) * count)
        if not nxt:
            return None
        layer = nxt
    return min(layer.values())


def press_oracle(notes, labels, rule, soft, hard, *, max_states=100000, stats=None):
    """Exact product DP in evaluator order, including out-of-order attacks."""
    notes = sorted(notes, key=lambda note: note[3])
    if stats is not None:
        stats['peak_states'] = max(stats.get('peak_states', 0), len(labels))
    if len(labels) > max_states:
        raise ResourceLimit('initial state limit')
    if not notes:
        return 0
    # Keep a past assignment until its last overlapping future note.
    last, overlaps = overlap_frontier(notes)
    refs = [[abs(int(f.split("_")[0])) for f in row] for row in labels]
    layer = {((), r): 0 for r in range(len(refs))}
    previous = None
    # Only optimize the ordinary integer penalties and complete indexed labels.
    # On malformed direct calls, keep reference indexing lazy as before.
    fast_switches = (type(soft) is int and type(hard) is int and min(soft, hard) >= 0
                     and all(type(i) is int for _, _, _, i in notes))
    if fast_switches:
        first = min(i for _, _, _, i in notes)
        last_index = max(i for _, _, _, i in notes)
        fast_switches = all(-len(ref) <= first and last_index < len(ref) for ref in refs)
    if fast_switches and soft == hard == 0 and refs and type(max_states) is int:
        return free_switch_oracle(notes, refs, last, overlaps, rule, max_states, stats)
    for t, (_, _, x, i) in enumerate(notes):
        nxt = {}
        if fast_switches:
            transitions = ((held, costs, None) for held, costs in
                           reference_frontier(layer, refs, previous, soft, hard))
        else:
            # Keep the exact evaluation order for unsupported direct-call penalties.
            transitions = ((held, cost, r) for (held, r), cost in layer.items())
        for held, cost, r in transitions:
            assigned = dict(held)
            for f in range(1, 6):
                if any(conflict(x, f, notes[j][2], assigned[j], rule)
                       for j in overlaps[t]):
                    continue
                state = tuple((j, g) for j, g in held + ((t, f),)
                              if last[j] > t)
                for q, ref in enumerate(refs):
                    if fast_switches:
                        value = cost[q] + (f != ref[i])
                    else:
                        penalty = (0 if previous is None or r == q else
                                   min(soft, hard) if refs[r][previous] == ref[previous]
                                   else hard)
                        value = cost + penalty + (f != ref[i])
                    key = state, q
                    if value < nxt.get(key, float("inf")):
                        nxt[key] = value
                        if len(nxt) > max_states:
                            if stats is not None:
                                stats["peak_states"] = len(nxt)
                            raise ResourceLimit('frontier state limit')
        if stats is not None:
            stats['peak_states'] = max(stats['peak_states'], len(nxt))
        if not nxt:
            return None
        layer = nxt
        previous = i
    return min(layer.values())


def masked_reference_bound(rows, rule="bem", *, max_states=100000):
    """Exact observed-label match bound for independently fixed-hand rows.

    Each row is (on, off, MIDI pitch, hand, observed signed finger or None).
    Times are nonnegative integer ticks; the hand is "L", "R" or None
    (unknown). The caller must supply fixed hands independently of target
    labels, on permitted development inputs. This is a diagnostic for the
    per-hand overlap constraints in this module, not a joint-hand, native
    solver, comfort, or held-out accuracy claim. The existing logical
    frontier cap applies per hand; it is not a memory/time limit.
    """
    if rule not in ("bem", "classic", "relaxed"):
        raise ValueError("unknown rule")
    if type(max_states) is not int or max_states < 0:
        raise ValueError("invalid state limit")
    rows = list(rows)
    hands = {"R": [], "L": []}
    labels = []
    observed = 0
    unknown_hand = False
    pitches = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    for i, (on, off, pitch, hand, target) in enumerate(rows):
        if (type(on) is not int or type(off) is not int or not 0 <= on < off
                or type(pitch) is not int or not 21 <= pitch <= 108
                or hand not in ("L", "R", None)
                or (target is not None and (type(target) is not int or not 1 <= abs(target) <= 5))):
            raise ValueError("invalid masked reference row")
        observed += target is not None
        if hand is None:
            unknown_hand = True
            labels.append("0")
            continue
        # The zero sentinel is never a selectable finger (1..5). A masked
        # row or a label on the opposite hand therefore contributes a
        # constant mismatch while the actual note still occupies a finger.
        agrees = target is not None and (target < 0) == (hand == "L")
        labels.append(str(abs(target)) if agrees else "0")
        name = pitches[pitch % 12] + str(pitch // 12 - 1)
        x = position(name, "1" if hand == "L" else "0", rule)
        hands[hand].append((on, off, x, i))
    out = dict(notes=len(rows), observed=observed, masked=len(rows) - observed,
               matches=None, upper_bound=None, peak_states=None)
    if unknown_hand:
        return dict(out, status="unsupported_hand")
    stats = {}
    try:
        costs = [press_oracle(hand, [labels], rule, 0, 0,
                              max_states=max_states, stats=stats)
                 for hand in hands.values() if hand]
    except ResourceLimit:
        return dict(out, status="resource_limit", peak_states=stats.get("peak_states", 0))
    peak = stats.get("peak_states", 0)
    if None in costs:
        return dict(out, status="infeasible", peak_states=peak)
    matches = len(rows) - sum(costs)
    return dict(out, status="exact", matches=matches,
                upper_bound=matches / observed if observed else None, peak_states=peak)


def audit(refs, *, max_states=100000):
    keys = read(refs[0])[0]
    labels = []
    for ref in refs:
        other, fingers = read(ref)
        if other != keys:
            raise ValueError("unaligned notes or fixed hands")
        labels.append(fingers)
    n = len(keys)
    result = dict(notes=n, references=len(labels),
                  substitutions=[sum("_" in f for f in row) for row in labels])
    try:
        score(keys)  # enforce adapter time range and precision
    except ValueError:
        return dict(result, unsupported="timing")
    try:
        # Enforce 88-key validity independently of each model's coordinate units.
        for _, _, _, pitch, hand in keys:
            position(pitch, hand)
    except ValueError:
        return dict(result, unsupported="keyboard")
    for rule in ("bem", "classic", "relaxed"):
        hands = [sorted((on, off, position(p, h, rule), i)
                        for i, (_, on, off, p, h) in enumerate(keys) if h == hand)
                 for hand in ("0", "1")]
        def maximum(rows):
            # General uses whole signed strings. Substitutions cannot match.
            votes = [Counter(abs(int(f)) for f in column if "_" not in f)
                     for column in zip(*rows)]
            solved = [solve(hand, votes, rule) for hand in hands]
            if None in solved:
                return None
            return sum(item[0] for item in solved) / (n * len(rows))

        violations = []
        for row in labels:
            presses = [abs(int(f.split("_")[0])) for f in row]
            violations.append(sum((diagnose(hand, presses, rule) for hand in hands), Counter()))
        metrics = {}
        resources = {}
        for name, soft, hard in (("highest", 10000, 10000),
                                 ("soft", 0, 0), ("recombination", 1, 10000)):
            stats = {}
            try:
                costs = [press_oracle(hand, labels, rule, soft, hard, max_states=max_states, stats=stats) for hand in hands]
                metrics[name] = None if None in costs else 1 - sum(costs) / n
                stats['status'] = 'infeasible' if None in costs else 'exact'
            except ResourceLimit:
                metrics[name] = None
                stats['status'] = 'resource_limit'
            resources[name] = stats
        result[rule] = dict(**metrics, resources=resources, general=maximum(labels),
                            individual=[maximum([r]) for r in labels],
                            press_conflicts=violations)
    return result


def report(manifest):
    dataset, digest, train, validation = load_manifest(manifest, development=True)
    out = dict(protocol="constraint-v3", dataset=dataset, manifest_sha256=digest)
    for split, entries in (("train", train), ("validation", validation)):
        pieces = {name: audit(refs) for name, refs in entries.items()}
        summary = {}
        for rule in ("bem", "classic", "relaxed"):
            feasible = [p for p in pieces.values() if rule in p and p[rule]["general"] is not None]
            summary[rule] = dict(feasible_pieces=len(feasible),
                                 feasible_notes=sum(p["notes"] for p in feasible))
        out[split] = dict(pieces=pieces, total=len(pieces),
                          notes=sum(p["notes"] for p in pieces.values()), coverage=summary)
    return out


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
