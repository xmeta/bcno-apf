"""Record of what a model was trained on, written next to it as MODEL.training.json.

It ties the SHA-256 of the model file to the works file, to the work of every recording
used, to a digest of each recording's notes and labels, and to the settings. A joined
model holds the records of its parts. The record is the trainer's own statement: it finds
a mix-up of files, not a forged one. Training again must give the same model.
"""
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def notes(data):
    """Digest of every note and label, in order, of each recording."""
    return {k: digest([[float(r[0]), float(r[1]), *map(int, r[2:])] for r in rows])
            for k, rows in data.items()}


def file(model):
    return Path(f"{model}.training.json")


def save(model, make):
    """Write a new model file and its record. `make` returns the model's text and the record."""
    # Bytes, because a text file would get other line ends, so another hash, on Windows.
    with model.open("xb") as f, file(model).open("x", encoding="utf-8") as g:
        text, about = make()
        data = text.encode()
        f.write(data)
        json.dump(dict(model=hashlib.sha256(data).hexdigest(), **about), g, indent=1)


def about(data, works_file, works, **settings):
    return dict(works_file=hashlib.sha256(works_file.read_bytes()).hexdigest(),
                works={k: works[k]["work"] for k in data}, notes=notes(data), settings=settings)


def load(model):
    """The record of a model. Fails if it belongs to another file."""
    found = json.loads(file(model).read_text(encoding="utf-8"))
    if found["model"] != hashlib.sha256(model.read_bytes()).hexdigest():
        raise ValueError(f"{model.name} is not the model of its training record")
    return found


def check(models, works_file, excluded):
    """Fail unless all models learned from the works file, and from no excluded recording."""
    works = json.loads(works_file.read_text(encoding="utf-8"))
    used = {k: v["work"] for k, v in works.items() if v["train"]}
    barred = {k for keys in excluded.values() for k in keys}
    if barred - set(works):
        raise ValueError(f"not in the works file: {sorted(barred - set(works))}")
    names = {works[k]["work"] for k in barred}
    first = None
    for model in models:
        found = load(model)
        for part in found.get("parts", [found]):
            if part["works_file"] != hashlib.sha256(works_file.read_bytes()).hexdigest():
                raise ValueError(f"{model.name} was trained with another works file")
            if part["works"] != used or set(part["notes"]) != set(used):
                raise ValueError(f"{model.name} was trained on other recordings than the works file says")
            if barred & set(part["works"]) or names & set(part["works"].values()):
                raise ValueError(f"{model.name} was trained on a work that is scored")
            first = first or part["notes"]
            if part["notes"] != first:
                raise ValueError(f"{model.name} was trained on other notes than the first model")
