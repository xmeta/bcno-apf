"""Export Joint reference weights locally; no training data or weights are committed."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import joint_model


def export(checkpoint, output):
    model = joint_model.restore(checkpoint)
    output = Path(output)
    output.mkdir(exist_ok=False)
    tensors = []
    with (output / 'weights.bin').open('xb') as stream:
        for name, value in sorted(model.state_dict().items()):
            array = value.detach().cpu().numpy().astype('<f4')
            if not np.isfinite(array).all():
                raise ValueError(f'Nonfinite tensor: {name}')
            tensors.append(dict(name=name, shape=list(array.shape), offset=stream.tell(), bytes=array.nbytes))
            stream.write(array.tobytes(order='C'))
    manifest = dict(format='joint-reference-f32-v1', checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(), weights_sha256=hashlib.sha256((output / 'weights.bin').read_bytes()).hexdigest(), tensors=tensors)
    packed = b'BCNO-JOINT-F32-V1\n' + (output / 'weights.bin').read_bytes()
    (output / 'joint.model').write_bytes(packed)
    manifest['model_sha256'] = hashlib.sha256(packed).hexdigest()
    manifest['model_bytes'] = len(packed)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
