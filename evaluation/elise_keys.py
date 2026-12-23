"""Inspect a narrow NumPy protocol-4 pickle without executing its opcodes."""
import pickletools

MAX_BYTES = 128 * 1024 * 1024

def read_keys(data):
    if type(data) is not bytes or len(data) > MAX_BYTES:
        raise ValueError("invalid pickle size")
    ops = []
    stop = None
    for op, arg, pos in pickletools.genops(data):
        if op.name == "STOP":
            stop = pos
        if op.name != "FRAME":
            ops.append((op.name, arg))
        if len(ops) > 61:
            raise ValueError("too many pickle opcodes")
    if stop != len(data) - 1:
        raise ValueError("trailing or missing pickle data")
    # Compare the entire opcode sequence, not merely the presence of a payload.
    names = """PROTO SHORT_BINUNICODE MEMOIZE SHORT_BINUNICODE MEMOIZE STACK_GLOBAL MEMOIZE SHORT_BINUNICODE MEMOIZE SHORT_BINUNICODE MEMOIZE STACK_GLOBAL MEMOIZE BININT1 TUPLE1 MEMOIZE SHORT_BINBYTES MEMOIZE TUPLE3 MEMOIZE REDUCE MEMOIZE MARK BININT1 ROWS BININT1 TUPLE2 MEMOIZE BINGET SHORT_BINUNICODE MEMOIZE STACK_GLOBAL MEMOIZE SHORT_BINUNICODE MEMOIZE NEWFALSE NEWTRUE TUPLE3 MEMOIZE REDUCE MEMOIZE MARK BININT1 SHORT_BINUNICODE MEMOIZE NONE NONE NONE BININT BININT BININT1 TUPLE MEMOIZE BUILD NEWFALSE BINBYTES MEMOIZE TUPLE MEMOIZE BUILD STOP""".split()
    if len(ops) != len(names):
        raise ValueError("unsupported pickle layout")
    for (name, arg), expected in zip(ops, names):
        if expected == "ROWS":
            if name not in ("BININT1", "BININT2", "BININT"):
                raise ValueError("unsupported row count")
        elif name != expected:
            raise ValueError("unsupported pickle opcode")
    expected_args = {0:4,3:"_reconstruct",
                     7:"numpy",9:"ndarray",13:0,16:b"b",23:1,25:88,
                     28:3,29:"dtype",42:3,43:"<",
                     48:-1,49:-1,50:0}
    if ops[1][1] not in ("numpy.core.multiarray", "numpy._core.multiarray"):
        raise ValueError("unsupported NumPy module")
    if any(ops[i][1] != v for i,v in expected_args.items()):
        raise ValueError("unsupported pickle arguments")
    dtype = ops[33][1]
    if dtype not in ("f4", "f8"):
        raise ValueError("unsupported dtype")
    rows = ops[24][1]
    payload = ops[55][1]
    if rows <= 0 or len(payload) != rows * 88 * int(dtype[1]):
        raise ValueError("invalid array size")
    if not data.endswith(b"."):
        raise ValueError("invalid pickle ending")
    return rows, "<" + dtype, payload

def audit(root):
    """Aggregate binary key occupancy without publishing individual arrays."""
    import hashlib
    import json
    import numpy as np
    from collections import Counter

    counts = Counter()
    digest = hashlib.sha256()
    for d in sorted((root / "dataset").iterdir()):
        if not d.is_dir():
            continue
        with (d / "vis/pressed_keys.pkl").open("rb") as f:
            data = f.read(MAX_BYTES + 1)
        metadata = (d / "vis/metadata.json").read_bytes()
        rows, dtype, raw = read_keys(data)
        frames = json.loads(metadata)["num_frames"]
        if type(frames) is not int or frames != rows:
            raise ValueError("frame count mismatch")
        a = np.frombuffer(raw, dtype=dtype).reshape(rows, 88)
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("nonbinary key state")
        counts["recordings"] += 1
        counts[dtype] += 1
        counts["frames"] += rows
        counts["pressed_cells"] += int((a == 1).sum())
        counts["rising_edges"] += int(((a[1:] == 1) & (a[:-1] == 0)).sum())
        counts["initial_pressed"] += int((a[0] == 1).sum())
        digest.update(hashlib.sha256(data).digest())
        digest.update(hashlib.sha256(metadata).digest())
    if not counts["recordings"]:
        raise ValueError("empty dataset")
    return dict(counts, ordered_input_sha256=digest.hexdigest())


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
