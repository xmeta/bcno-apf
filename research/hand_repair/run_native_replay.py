"""Reproduce native BEM replay of abstract research constraints, no Cargo dependencies."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory


def copy_source(src, dest):
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"expected regular source file: {src}")
    data = src.read_bytes()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as output:
        output.write(data)
    if hashlib.sha256(dest.read_bytes()).digest() != hashlib.sha256(data).digest():
        raise ValueError("source copy mismatch")


# Extract only the exact Note type and coordinate helper from this checkout.
# Any source contract change fails closed; no code is approximated.
NOTE = """#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Note {
    p: i32,
    on: i32,
    off: i32,
}
"""
COORDINATE = """fn x(p: i32) -> i32 {
    let offsets = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12];
    14 * p.div_euclid(12) + offsets[p.rem_euclid(12) as usize]
}
"""

def exact_shim(main_source):
    source = main_source.read_text(encoding="utf-8")
    extracted = []
    for definition in (NOTE, COORDINATE):
        if source.count(definition) != 1:
            raise ValueError("BEM crate shim contract changed; review Note/x before native replay")
        start = source.index(definition)
        extracted.append(source[start:start + len(definition)])
    if source.count("struct Note {") != 1 or source.count("fn x(p: i32) -> i32 {") != 1:
        raise ValueError("ambiguous BEM crate shim")
    return "".join(extracted)


def compiler_command(name):
    compiler = shutil.which(name)
    if compiler is None:
        raise SystemExit("Rust compiler not found")
    # rustup selects its tool by the invoked proxy basename. Make a relative
    # compiler path absolute before changing cwd, but do not follow symlinks.
    return os.path.abspath(compiler)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rustc", default="rustc", help="existing Rust compiler")
    args = parser.parse_args()
    compiler = compiler_command(args.rustc)
    research = Path(__file__).resolve().parent
    repo = research.parents[1]
    bem = repo / "src" / "bem"
    if (repo / "src").is_symlink() or bem.is_symlink() or not bem.is_dir():
        raise ValueError("expected BEM source directory")
    for path in bem.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"unexpected source symlink: {path}")
    # Use the checkout itself, not a vendored approximation. Preserve the
    # original module layout because rustc resolves BEM's child modules there.
    with TemporaryDirectory(prefix="bcno-hand-native-replay-") as temp:
        work = Path(temp)
        src = work / "src"
        study = work / "research" / "hand_repair"
        # A path-attributed module resolves children relative to its file;
        # stage the exact bem.rs bytes as bem/mod.rs for this replay only.
        copy_source(repo / "src" / "bem.rs", src / "bem" / "mod.rs")
        copy_source(repo / "src" / "main.rs", src / "main.rs")
        shim = exact_shim(src / "main.rs")
        study.mkdir(parents=True)
        with (study / "source_shim.rs").open("x", encoding="utf-8", newline="\n") as output:
            output.write(shim)
        for source in sorted(bem.rglob("*.rs")):
            copy_source(source, src / "bem" / source.relative_to(bem))
        for name in ("controller.rs", "fixtures.rs", "native_replay.rs", "locked_replay.rs"):
            copy_source(research / name, study / name)
        binary = work / ("native_replay.exe" if os.name == "nt" else "native_replay")
        subprocess.run([compiler, "--edition=2021", "-O", str(study / "controller.rs"),
                        "-o", str(binary)], cwd=work, check=True, timeout=120)
        subprocess.run([str(binary)], cwd=work, check=True, timeout=60)


if __name__ == "__main__":
    main()
