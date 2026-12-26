import hashlib
from pathlib import Path
def select_windows(directory, rows, paths):
    """Validate a previously regenerated manifest and selected XML bytes."""
    directory = directory.resolve()
    lookup = {r["file"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate manifest filename")
    seen, selected = set(), []
    for path in paths:
        path = path.resolve()
        if path.parent != directory or path.name not in lookup or path in seen:
            raise ValueError("invalid or duplicate selected path")
        seen.add(path)
        row = lookup[path.name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("selected XML hash mismatch")
        selected.append(row)
    if not selected:
        raise ValueError("empty selection")
    return selected
