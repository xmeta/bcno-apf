"""Generate synthetic PyTorch reference predictions from the public Joint model."""
import hashlib
from pathlib import Path
import numpy as np
import torch
import joint_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = "458f516e67b1b281012efbcfb55711cfd535e41d5c98a748f7d825427becad33"
HEADER = b"BCNO-JOINT-F32-V1\n"


def main():
    raw = (ROOT / "distribution/joint.model").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA or not raw.startswith(HEADER):
        raise ValueError("Unexpected model")
    torch.set_num_threads(2)
    model = joint_model.Joint()
    state = model.state_dict()
    offset = len(HEADER)
    for name, tensor in sorted(state.items()):
        count = tensor.numel()
        values = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).copy()
        state[name] = torch.from_numpy(values.reshape(tuple(tensor.shape)))
        offset += count * 4
    if offset != len(raw):
        raise ValueError("Unexpected tensor length")
    model.load_state_dict(state, strict=True)
    model.eval()
    output = ROOT / "src/bem/joint_golden"
    output.mkdir(exist_ok=True)
    for n in (1, 7, 33, 385, 513, 769):
        rows = [(i // 3 * .125, i // 3 * .125 + .25,
                 40 + i % 3 + 12 * (i // 3 % 4), i % 2, 0) for i in range(n)]
        for name, values in zip(("odds", "auto", "fixed"), joint_model.predict(model, rows)):
            assert np.isfinite(values).all()
            (output / f"predict-{name}-{n}.bin").write_bytes(values.astype("<f4").tobytes())
    print(torch.__version__)


if __name__ == "__main__":
    main()
