"""Stage the static site from the verified Joint checkpoint."""
import hashlib
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
MODEL_SHA = "458f516e67b1b281012efbcfb55711cfd535e41d5c98a748f7d825427becad33"

def verify_assets(root):
    expected = {}
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in expected:
            raise ValueError("Duplicate asset: " + name)
        expected[name] = digest
    actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.rglob("*") if p.is_file() and p != root / "SHA256SUMS.txt"}
    if actual != expected:
        raise ValueError("IVORY asset manifest mismatch")

def stage(checkpoint, wasm, output):
    verify_assets(ROOT / "web/ivory")
    model = checkpoint.read_bytes()
    if hashlib.sha256(model).hexdigest() != MODEL_SHA:
        raise ValueError("Model checksum mismatch")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("index.html", "style.css", "app.js", "worker.js"):
        shutil.copyfile(ROOT / "web" / name, output / name)
    shutil.copytree(ROOT / "web/ivory", output / "ivory")
    shutil.copyfile(ROOT / "web/worker.js", output / "ivory/worker.js")
    shutil.copyfile(wasm, output / "ivory/bcno-apf.wasm")
    (output / "ivory/joint.model").write_bytes(model)
    shutil.copyfile(ROOT / "distribution/JOINT_MODEL_CARD.md", output / "MODEL_CARD.md")
    shutil.copyfile(wasm, output / "bcno-apf.wasm")
    (output / "joint.model").write_bytes(model)
    # Bind runtime URLs to the staged inputs and staging implementation.
    runtime = hashlib.sha256()
    for asset in (output / "app.js", output / "worker.js",
                  output / "ivory/index.html", output / "index.html",
                  Path(__file__), wasm):
        runtime.update(hashlib.sha256(asset.read_bytes()).digest())
    runtime.update(hashlib.sha256(model).digest())
    version = runtime.hexdigest()
    for root in (output, output / "ivory"):
        worker = root / "worker.js"
        source = worker.read_text(encoding="utf-8")
        source = source.replace("'bcno-apf.wasm'", f"'bcno-apf.wasm?v={version}'")
        source = source.replace("'joint.model'", f"'joint.model?v={version}'")
        wasm_sha = hashlib.sha256(wasm.read_bytes()).hexdigest()
        marker = "  const {instance:{exports:e}} = await WebAssembly.instantiate(wasm);"
        if source.count(marker) != 1:
            raise ValueError("Worker WASM verification marker missing")
        source = source.replace(marker,
            "  const wasmHash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',wasm)),b=>b.toString(16).padStart(2,'0')).join('');\n"
            f"  if(wasmHash !== '{wasm_sha}') throw new Error('Runtime version mismatch. Reload the page.');\n"
            + marker)
        worker.write_text(source, encoding="utf-8")
        page = root / "index.html"
        source = page.read_text(encoding="utf-8")
        if root == output:
            source = source.replace('src="app.js"', f'src="app.js?v={version}"')
            app = root / "app.js"
            app.write_text(app.read_text(encoding="utf-8").replace(
                "new Worker('worker.js')", f"new Worker('worker.js?v={version}')"), encoding="utf-8")
        else:
            source = source.replace("new Worker('./worker.js')", f"new Worker('./worker.js?v={version}')")
        page.write_text(source, encoding="utf-8")
    ivory = output / "ivory"
    manifest = ivory / "SHA256SUMS.txt"
    manifest.write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ivory).as_posix()}\n"
        for p in sorted(ivory.rglob("*")) if p.is_file() and p != manifest
    ), encoding="utf-8")
    verify_assets(ivory)
    (output / ".nojekyll").touch()

if __name__ == "__main__":
    stage(*(Path(arg) for arg in sys.argv[1:]))
