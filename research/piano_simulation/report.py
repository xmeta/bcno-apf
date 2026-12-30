"""Summarise the searches of study.py, leap.py, chord.py and passing.py: python report.py RUN_DIR

`versions` and `versions_table` compare the passages with and without split tendons and the changed plan.

Writes reference/repetition.json, leap.json, chord.json, passing.json, passing_manners.json and passing_down.json (summaries) and prints Markdown tables.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from chord import CHORDS, LET_GO, flaws, strain
from leap import START, accepted, failures, played_well, strained
from passing import CASES, MANNERS, NOTE_FLAWS, PASSAGES, backwards, counts, wanted, well_played
from passing import flaws as passing_flaws
from repetition import TRIES
from validate import REFERENCE

MEASURES = ("activation", "activation_squared", "positive_work", "negative_work", "co_contraction",
            "peak_finger_tension", "peak_mean_activation", "roughness")
NOTES = "C", "C sharp", "D", "E flat", "E", "F", "F sharp", "G", "G sharp", "A", "B flat", "B"
PARETO = ("activation", "positive_work", "peak_finger_tension")
# 3CC-r fatigue rates of the hand muscles (1/s), Rakshit et al. 2021, as listed in MyoSim 0.3.0.
FATIGUE, RECOVERY = 0.01227, 0.00134


# The versions of the passages with a thumb that passes under: with split tendons, with the changed plan (see passing.play)
VERSIONS = {"one_before": (False, False), "one_now": (False, True), "split_before": (True, False), "split_now": (True, True)}


def load(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def fatigued_share(activation, seconds=60.0):
    """Share of a muscle's motor units fatigued after a constant load (3CC-r model).

    While the active units M cover the load, dMf/dt = F M - R Mf. The load stands for
    the average over a stroke cycle; rest between strokes gets no extra recovery.
    """
    fatigued, dt = 0.0, 0.05
    for _ in range(round(seconds / dt)):
        active = min(activation, 1 - fatigued)
        fatigued += dt * (FATIGUE * active - RECOVERY * fatigued)
    return fatigued


def pareto(rows, names):
    """Rows that no other row beats or equals in every measure while beating one."""
    values = np.array([[r[n] for n in names] for r in rows])
    keep = []
    for i, v in enumerate(values):
        beaten = ((values <= v).all(1) & (values < v).any(1)).any()
        if not beaten:
            keep.append(i)
    return [rows[i] for i in keep]


def summarise(results):
    """One row per condition: every seed's outcome and the measures of its best sturdy plan.

    Only a plan that also plays with half the time step counts. Only the cheapest plans of a search
    are checked for that (`checked_half_step` of `feasible_rollouts`). If none of them passes, the best
    plan is described, `feasible` is false and `one_step_only` tells whether it played at 1 ms.
    `pareto_1ms` comes from all plans that played at 1 ms; its members were not checked at half the step.
    """
    groups = {}
    for r in results:
        c = r["condition"]
        groups.setdefault((r["name"], c["ioi"], c["speed"], tuple(c["fingers"]), c["size"]), []).append(r)
    rows = []
    for (name, ioi, speed, fingers, size), runs in sorted(groups.items()):
        seeds = []
        for r in sorted(runs, key=lambda r: r["seed"]):
            plan = r["sturdy"]
            best, replay = plan["coarse"] if plan else r["best"], r["best"]["replay"]
            seeds.append({
                "seed": r["seed"], "rollouts": r["rollouts"], "first_feasible": r["first_feasible"],
                "feasible_rollouts": r["feasible_rollouts"], "feasible": bool(plan),
                "one_step_only": r["best"]["task"]["feasible"] and not plan, "rank": plan and plan["rank"],
                "checked_half_step": plan["rank"] + 1 if plan else min(TRIES, r["feasible_rollouts"]),
                "half_step": {m: plan["fine"]["effort"][m] for m in MEASURES} if plan else None,
                "best_without_controller": replay.get("same_step", {}).get("feasible", False),
                "missed": best["task"]["missed"], "violation": best["task"]["violation"],
                "onset_errors": best["task"]["onset_errors"], "speed_errors": best["task"]["speed_errors"],
                **{m: best["effort"].get(m) for m in MEASURES}, "busiest_muscle": best["effort"].get("busiest_muscle"),
                "fatigued_share_60s": fatigued_share(best["effort"].get("peak_mean_activation", 0.0)),
                "physics": best["physics"], "parameters": best["parameters"]})
        archive = [a for r in runs for a in r["archive"]]
        front = pareto(archive, PARETO) if archive else []
        rows.append({"name": name, "ioi": ioi, "speed": speed, "fingers": list(fingers), "size": size, "seeds": seeds,
                     "revision": runs[0].get("revision"), "pareto_1ms": [{k: a[k] for k in PARETO} for a in front]})
    return rows


def label(fingers):
    return "-".join(map(str, fingers))


def cell(row, measure="activation", scale=1000):
    values = [s[measure] * scale for s in row["seeds"] if s["feasible"]]
    if not values:
        return "–"
    count = f" ({len(values)}/{len(row['seeds'])})" if len(values) < len(row["seeds"]) else ""
    return " / ".join(f"{v:.0f}" for v in values) + count


def table(rows, speed, measure="activation", scale=1000):
    rows = [r for r in rows if r["name"] == "grid" and r["speed"] == speed]
    patterns = sorted({tuple(r["fingers"]) for r in rows}, key=lambda f: (len(f), f))
    print("| IOI (ms) | " + " | ".join(label(p) for p in patterns) + " |")
    print("| ---: |" + " ---: |" * len(patterns))
    for ioi in sorted({r["ioi"] for r in rows}):
        cells = {tuple(r["fingers"]): cell(r, measure, scale) for r in rows if r["ioi"] == ioi}
        print(f"| {ioi * 1000:.0f} | " + " | ".join(cells.get(p, "") for p in patterns) + " |")
    print()


def leaps(results):
    """Leap searches without their search points, in a fixed order."""
    keep = ("note", "distance_m", "seconds", "way", "seed", "revision", "searched", "x", "result", "played")
    order = {"clamped": 0, "held": 1, "mobile": 2}
    rows = [{k: r.get(k) for k in keep} for r in results]
    return sorted(rows, key=lambda r: (r["note"], r["seconds"], order[r["way"]], r["seed"]))


def spread(seeds, measure="activation", scale=1000):
    """Median and range over the seeds that found a plan; how many did."""
    values = sorted(s[measure] * scale for s in seeds if s["feasible"])
    if not values:
        return f"– (0 of {len(seeds)})"
    return f"{np.median(values):.0f} [{values[0]:.0f}, {values[-1]:.0f}] ({len(values)} of {len(seeds)})"


def size_table(rows):
    """Activation per note (s x 1000) of smaller and larger hands next to the normal one."""
    rows = [r for r in rows if r["name"] in ("grid", "sizes") and r["speed"] == 0.25]
    sizes = sorted({r["size"] for r in rows})
    if len(sizes) < 2:
        return
    intervals = sorted({r["ioi"] for r in rows if r["size"] != 1})
    print("| IOI (ms) | " + " | ".join(f"{label(f)}, size {size}" for f in ((3,), (2, 3)) for size in sizes) + " |")
    print("| ---: |" + " ---: |" * 2 * len(sizes))
    for ioi in intervals:
        seeds = {}
        for r in rows:
            if r["ioi"] == ioi:
                seeds.setdefault((tuple(r["fingers"]), r["size"]), []).extend(r["seeds"])
        cells = {k: spread(v) for k, v in seeds.items()}
        print(f"| {ioi * 1000:.0f} | " + " | ".join(cells[f, size] for f in ((3,), (2, 3)) for size in sizes) + " |")
    print()


def ablation_table(rows, names):
    patterns = sorted({tuple(r["fingers"]) for r in rows}, key=lambda f: (len(f), f))
    print("| Change | " + " | ".join(label(p) for p in patterns) + " |\n| --- |" + " ---: |" * len(patterns))
    for name in names:
        cells = {tuple(r["fingers"]): cell(r) for r in rows if r["name"] == name}
        print(f"| {name} | " + " | ".join(cells.get(p, "") for p in patterns) + " |")
    print()


def mark(row):
    """Which notes the controller's performance of a plan had. ✓: both in tolerance. ~: the right keys, but late
    or at another speed. ✗: other keys."""
    if (well := played_well(row)) is None:
        return ""
    if well:
        return "✓"
    return "~" if [o[0] for o in row["played"].get("onsets", [])] == [START, row["note"]] else "✗"


BROKEN = {
    "unmet_Nm": lambda v: f"lacks {v:.1f} N m", "overlap_m": lambda v: f"arm {1000 * v:.1f} mm into the body",
    "over_rad": lambda v: f"joint {v:.2f} rad too far", "root_N": lambda v: f"balance off by {v:.1f} N",
    "root_Nm": lambda v: f"balance off by {v:.1f} N m", "reached": lambda v: f"out of reach ({v:.0%})"}


def broken(limits):
    """Every limit that a plan or a performance breaks, with its unit."""
    return ", ".join(BROKEN[k](v) for k, v in limits.items())


def leap_cell(rows):
    """Effort of the plan of each seed and every limit it breaks; how far the hand gets where the key is out of reach."""
    texts = []
    for r in rows:
        effort, wrong = r["result"]["effort"], broken(failures(r["result"]))
        texts.append(wrong if effort is None else f"{effort:.2f}" + (f" ({wrong})" if wrong else ""))
    return " / ".join(dict.fromkeys(texts))


def leap_table(rows):
    print("| To key | Distance (cm) | Time (s) | Clamped | Held | Mobile |")
    print("| ---: | ---: | ---: | --- | --- | --- |")
    for note, seconds in dict.fromkeys((r["note"], r["seconds"]) for r in rows):
        same = [r for r in rows if (r["note"], r["seconds"]) == (note, seconds)]
        cells = [leap_cell([r for r in same if r["way"] == way]) for way in ("clamped", "held", "mobile")]
        print(f"| {note} | {abs(same[0]['distance_m']) * 100:.0f} | {seconds} | " + " | ".join(cells) + " |")
    print()


def performance_table(rows):
    """What happened when the controller played the plans, apart from whether the plans were possible."""
    print("| To key | Time (s) | Trunk | Plan possible | Notes | Into the body (mm) | Beyond a joint limit (rad) | Accepted |")
    print("| ---: | ---: | --- | --- | :---: | ---: | ---: | --- |")
    yes = {True: "yes", False: "no"}
    lines = []
    for r in rows:
        if played := r.get("played"):
            strain = [f"{abs(played[k]) * scale:.{digits}f}" + (" !" if k in strained(played) else "")
                      for k, scale, digits in (("overlap_m", 1000, 1), ("over_rad", 1, 2))] if "error" not in played else ["–", "–"]
            lines.append(f"| {r['note']} | {r['seconds']} | {r['way']} | {yes[not failures(r['result'])]} | {mark(r)} | "
                         + " | ".join(strain) + f" | {yes[accepted(r)]} |")
    print("\n".join(dict.fromkeys(lines)) + "\n")
    count = [r for r in rows if r.get("played")]
    print(len(count), "played;", sum(not failures(r["result"]) for r in count), "possible plans;", sum(map(bool, map(played_well, count))),
          "with the right notes;", sum(map(accepted, count)), "accepted\n")


def chords(results):
    """The chord searches without the course of each try, in a fixed order."""
    order = list(CHORDS)
    rows = []
    for r in sorted(results, key=lambda r: (order.index(r["chord"]), r["fingers"], r["seed"])):
        tries = [t for t in r["tries"] if "error" not in t]
        closest = min(tries, key=lambda t: (sum(wrong(t).values()), t["arm_effort"]), default=None)
        # With other tolerances for the time at which each key is let go. "together" is the rule of an earlier round.
        count = {f"{1000 * limit:.0f} ms": sum(not flaws(t, let_go=limit) and not strain(t) for t in tries) for limit in (0.01, LET_GO, 0.05)}
        count["together"] = sum(not flaws(t, let_go=np.inf) and not strain(t) and max(t["releases"]) - min(t["releases"]) <= 0.05
                                for t in tries)
        rows.append({"chord": r["chord"], "fingers": r["fingers"], "seed": r["seed"], "revision": r["revision"], "tries": len(tries),
                     "broke_off": len(r["tries"]) - len(tries), "count": count,
                     "arm_efforts": sorted(round(t["arm_effort"], 4) for t in tries if t["well"]), "kept": r["kept"], "strict": r["strict"], "replays": r["replays"],
                     "closest": None if r["kept"] else closest})
    return rows


def wrong(found):
    """All that keeps a try from counting, in the notes and in the body."""
    return {**flaws(found), **strain(found)}


def chord_table(rows):
    """Fingers that played a chord well at both time steps, least arm effort first, then the others and what was wrong."""
    print("| Chord | Fingers | Tries that count | Arm effort, first and second search | The same at half the time step | Held to the same limits there | Whole-body effort | Muscle work + / − (J) | Failed at half the time step |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in dict.fromkeys(r["chord"] for r in rows):
        sets = {}
        for r in rows:
            if r["chord"] == name:
                sets.setdefault(tuple(r["fingers"]), []).append(r)
        least = {f: min((r["kept"] for r in both if r["kept"]), key=lambda k: k["arm_effort"], default=None) for f, both in sets.items()}
        for f in sorted(sets, key=lambda f: (least[f] is None, least[f]["arm_effort"] if least[f] else 0, f)):
            both, k = sets[f], least[f]
            tried = f"| {name} | {label(f)} | {sum(len(r['arm_efforts']) for r in both)} of {sum(r['tries'] for r in both)} | "
            failed = sum(not p["well"] for r in both for p in r["replays"])
            if k:
                efforts = " | ".join(" / ".join(f"{r[rule][at]:.2f}" if r[rule] else "–" for r in both) for rule, at in
                                     (("kept", "arm_effort"), ("kept", "fine_arm_effort"), ("strict", "arm_effort")))
                print(tried + f"{efforts} | {k['effort']:.2f} | {k['work_J']:.2f} / {k['negative_work_J']:.2f} | {failed or ''} |")
            elif failed:
                print(tried + f"– (only with the coarser time step) | | | | | {failed} |")
            else:
                closest = [r["closest"] for r in both if r["closest"]]
                why = ", ".join(wrong(min(closest, key=lambda t: sum(wrong(t).values())))) if closest else "out of reach"
                print(tried + f"– ({why}) | | | | | |")
    print()


def passings(results):
    """The passages with a thumb that passes under, without what was asked of each try, in a fixed order.

    Every try is judged again from what was measured, so all of them by the present rules.
    """
    keep = ("flaws", "error", "arm_effort", "coarse_arm_effort", "thumb_clear", "room_m", "planned_room_m", "over_rad", "over_joint", "onsets", "releases", "strays")
    rows, order, cases = [], list(MANNERS), CASES + [(backwards(name), ioi) for name, ioi in CASES]
    for r in sorted(results, key=lambda r: (cases.index((r["passage"], r["ioi"])), order.index(r.get("manner", "even")), r["draw"])):
        notes = PASSAGES[r["passage"]]
        goal = wanted(len(notes), r["ioi"], r.get("manner", "even"))

        def judged(t):
            return t if "error" in t else {**t, "flaws": passing_flaws(t, notes, goal), "thumb_clear": t["room_m"] > 0}

        def short(t):
            return t and {k: round(t[k], 4) if isinstance(t[k], float) else t[k] for k in keep if k in t}

        tries = [judged(t) for t in r["tries"]]
        by_effort = sorted(filter(counts, tries), key=lambda t: t["arm_effort"])
        if [t["arm_effort"] for t in by_effort][:len(r["replays"])] != [t["coarse_arm_effort"] for t in r["replays"]] or bool(by_effort) != bool(r["replays"]):
            raise ValueError("other tries would be played again by the present rules: run passing.py again")
        rows.append({**{k: r[k] for k in ("passage", "ioi", "draw", "revision", "shift")}, "manner": r.get("manner", "even"), "tries": [short(t) for t in tries],
                     **{k: [short(judged(t)) for t in r[k]] for k in ("replays", "checks")}, "unguided": short(r["unguided"] and judged(r["unguided"]))})
    return rows


def passing_table(rows):
    """How often the notes, the thumb and the whole body were right, for each tempo and manner."""
    print("| Passage | From note to note (s) | Manner | Tries | Only the right keys | Notes right | and the thumb touches nothing | and the body within its limits | also at half the time step | Hands with right notes and a thumb that touches nothing |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, ioi, manner in dict.fromkeys((r["passage"], r["ioi"], r["manner"]) for r in rows):
        hands = [r for r in rows if (r["passage"], r["ioi"], r["manner"]) == (name, ioi, manner)]
        tries = [t for r in hands for t in r["tries"]]
        keys = lambda t: "error" not in t and not {"missed notes", "extra notes"} & set(t["flaws"])
        notes = lambda t: "error" not in t and not NOTE_FLAWS & set(t["flaws"])
        found = [len(tries), *(sum(map(rule, tries)) for rule in (keys, notes, well_played, counts)),
                  sum(counts(t) for r in hands for t in r["replays"]), sum(any(map(well_played, r["tries"])) for r in hands)]
        print(f"| {name} | {ioi} | {manner} | " + " | ".join(map(str, found[:-1])) + f" | {found[-1]} of {len(hands)} |")
    print()


def presses(t):
    """The touches of a try in which a finger pressed down with WEIGHT or more on a key where it had no note at that time."""
    return [s for s in t["strays"] if s[4] > 0]


def stray_table(rows):
    """How long fingers pressed on keys where they had no note, hard enough to push them down, in all tries.

    Apart: keys that the finger never plays, and its own keys at another time. All pressing is counted by the step, so a short
    peak in a long light touch counts only as long as the peak lasts. Tries that broke off have no measurements: they are counted
    apart, and all other columns are only about the measured ones."""
    print("| Passage | From note to note (s) | Manner | Tries | broken off | measured | with such a press | s per try, a key it never plays | s per try, its own key at another time | Longest (s) | Largest force down (N) | s per try, touches of any force | Most common: finger on key |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    cases = list(dict.fromkeys((r["passage"], r["ioi"], r["manner"]) for r in rows))
    for case in [*cases, None]:
        played = [t for r in rows if case in (None, (r["passage"], r["ioi"], r["manner"])) for t in r["tries"]]
        tries = [t for t in played if "error" not in t]
        cells = (*(case or ("Together", "", "")), len(played), len(played) - len(tries), len(tries))
        if not tries:
            print("| " + " | ".join(map(str, (*cells, *["N/A"] * 7))) + " |")
            continue
        pressed = [s for t in tries for s in presses(t)]
        mean = [sum(s[4] for s in pressed if s[2] == own) / len(tries) for own in (False, True)]
        often = Counter((finger, key) for finger, key, *_ in pressed).most_common(3)
        cells = (*cells, sum(any(presses(t)) for t in tries), *(f"{x:.3f}" for x in mean),
                 *(f"{max((s[at] for s in pressed), default=0):.2f}" for at in (4, 6)), f"{sum(s[3] for t in tries for s in t['strays']) / len(tries):.3f}",
                 ", ".join(f"{finger} on {NOTES[key % 12]} ({n})" for (finger, key), n in often))
        print("| " + " | ".join(map(str, cells)) + " |")
    print()


def versions(folder):
    """Tries of the passages with and without the split tendons and with and without the changes to the plan, all in the same
    time step: {name: rows}, from files that passing.py wrote. Without the notes, to keep the file small."""
    found = {}
    for name, (slips, changed) in VERSIONS.items():
        results = load(Path(folder) / f"{name}.jsonl")
        if len({r["revision"] for r in results}) > 1 or any((r.get("slips", slips), r.get("changed", changed)) != (slips, changed) for r in results):
            raise ValueError(f"{name}: results of different versions are mixed")
        found[name] = [{**r, **{k: [{n: v for n, v in t.items() if n not in ("onsets", "releases", "strays")} for t in r[k]] for k in ("tries", "replays", "checks")},
                        "unguided": None} for r in passings(results)]
    return found


def versions_table(found):
    """Tries of each version with right notes and a clear thumb / that passed everything / also at half the time step."""
    print("| Passage | From note to note (s) | " + " | ".join(VERSIONS) + " |")
    print("| --- | ---: |" + " ---: |" * len(VERSIONS))
    for case in [*CASES, None]:
        hands = [[r for r in found[name] if case in (None, (r["passage"], r["ioi"]))] for name in VERSIONS]
        cells = [[sum(map(rule, (t for r in rows for t in r[kind]))) for rule, kind in ((well_played, "tries"), (counts, "tries"), (counts, "replays"))]
                 for rows in hands]
        print(f"| {case[0] if case else 'Together'} | {case[1] if case else ''} | " + " | ".join(" / ".join(map(str, c)) for c in cells) + " |")
    print()


def choices(rows):
    """One row per search that picked the fingers itself: what it kept and which patterns it tried."""
    found = []
    for r in sorted(rows, key=lambda r: (r["ioi"], r["seed"])):
        kept, names = r["sturdy"] and r["sturdy"]["coarse"], [name for _, name, _ in r["history"]]
        settled = next(i for i in range(len(names)) if len(set(names[i:])) == 1)
        shown = kept or r["best"]
        found.append({
            "revision": r["revision"], "ioi": r["ioi"], "speed": r["speed"], "seed": r["seed"], "searched": r["searched"],
            "feasible": bool(kept), "fingers": shown["fingers"], **{m: shown["effort"].get(m) for m in MEASURES},
            "onset_errors": shown["task"]["onset_errors"], "speed_errors": shown["task"]["speed_errors"],
            "parameters": shown["parameters"], "settled_after": r["history"][settled][0], "tried": r["tried"]})
    return found


def choice_table(rows, grid):
    """Next to each search, the best plan of the middle finger alone from the grid."""
    print("| IOI (ms) | Seed | Kept | Activation | Middle finger alone | Playable, one finger | Playable, changing | Best pattern fixed after |")
    print("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        alone = [s["activation"] for g in grid if (g["ioi"], g["speed"], g["fingers"]) == (r["ioi"], r["speed"], [3])
                 for s in g["seeds"] if s["feasible"]]
        count = [" of ".join(str(sum(t[k] for name, t in r["tried"].items() if ("-" in name) == many)) for k in ("playable", "plans"))
                 for many in (False, True)]
        kept = (label(r["fingers"]), f"{r['activation'] * 1000:.0f}") if r["feasible"] else ("–", "–")
        print(f"| {r['ioi'] * 1000:.0f} | {r['seed']} | {kept[0]} | {kept[1]} | {min(alone) * 1000:.0f} | {count[0]} | {count[1]} | {r['settled_after']} |")
    print()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    grid, ablations, sizes = (load(folder / f"{name}.jsonl") for name in ("grid", "ablations", "sizes"))
    for name, rows in (("grid", grid), ("ablations", ablations), ("sizes", sizes), *((n, load(folder / f"{n}.jsonl")) for n in ("choice", "leap", "chord", "passing", "passing_manners", "passing_down"))):
        if len({r.get("revision") for r in rows}) > 1:
            raise SystemExit(f"{name}: results of different code are mixed")
    summary = {"grid": summarise(grid), "ablations": summarise(ablations), "sizes": summarise(sizes)}
    (REFERENCE / "repetition.json").write_text(json.dumps(summary, separators=(",", ":")) + "\n", encoding="utf-8")
    for speed in sorted({r["speed"] for r in summary["grid"]}):
        for measure, scale in (("activation", 1000), ("positive_work", 1000), ("peak_finger_tension", 1), ("fatigued_share_60s", 1000)):
            print(f"speed {speed}, {measure} x{scale}")
            table(summary["grid"], speed, measure, scale)
    ablation_table(summary["ablations"], list(dict.fromkeys(r["name"] for r in ablations)))
    size_table(summary["grid"] + summary["sizes"])
    fragile = [(r["ioi"], r["speed"], label(r["fingers"]), s["seed"]) for r in summary["grid"] for s in r["seeds"] if s["one_step_only"]]
    print(len(fragile), "searches: none of the checked plans plays with half the time step:", fragile)
    jumps = leaps(load(folder / "leap.jsonl"))
    if jumps:
        (REFERENCE / "leap.json").write_text(json.dumps(jumps, separators=(",", ":")) + "\n", encoding="utf-8")
        leap_table(jumps)
        performance_table(jumps)
    struck = chords(load(folder / "chord.jsonl"))
    if struck:
        (REFERENCE / "chord.json").write_text(json.dumps(struck, separators=(",", ":")) + "\n", encoding="utf-8")
        chord_table(struck)
    for name in ("passing", "passing_manners", "passing_down"):
        if passed := passings(load(folder / f"{name}.jsonl")):
            (REFERENCE / f"{name}.json").write_text(json.dumps(passed, separators=(",", ":")) + "\n", encoding="utf-8")
            passing_table(passed)
            stray_table(passed)
    picked = choices(load(folder / "choice.jsonl"))
    if picked:
        (REFERENCE / "choice.json").write_text(json.dumps(picked, separators=(",", ":")) + "\n", encoding="utf-8")
        choice_table(picked, summary["grid"])
