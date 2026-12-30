import hashlib, json, os, struct, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
import parity

def package(base, target):
    base.mkdir(parents=True)
    exe = base / 'bcno-apf'
    # Writes its arguments, one per line, to the output file named on the command line.
    exe.write_text('#!/bin/sh\nif [ "$1" = motion ]; then out=$3; else out=$2; fi\n'
                   'case "$out" in wide-event-auto.json) echo "joint preflight: IntrinsicAttack" >&2; exit 1;; esac\n'
                   'printf "%s\\n" "$@" > "$out"\n')
    exe.chmod(0o755)
    (base / 'finger.sh').write_bytes((Path(parity.__file__).parent / 'finger.sh').read_bytes())
    (base / 'models').mkdir()
    (base / 'models/event.packed').write_bytes(target.encode())
    (base / 'MANIFEST.json').write_text(json.dumps({'target': target, 'build': {'target': target + '-triple'}}))
    sums = ''.join(hashlib.sha256((base / n).read_bytes()).hexdigest() + '  ' + n + '\n'
                   for n in ('bcno-apf', 'models/event.packed'))
    (base / 'SHA256SUMS.txt').write_text(sums)

class Parity(unittest.TestCase):
    def setUp(self):
        # Keep the stub runs' hash lists out of the CI log, where the real run prints its own.
        quiet = patch('builtins.print')
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_midi(self):
        data = parity.two_hand_midi()
        self.assertEqual(data[:4], b'MThd')
        self.assertEqual(struct.unpack('>IHHH', data[4:14]), (6, 0, 1, 480))
        self.assertEqual(data[14:18], b'MTrk')
        self.assertEqual(struct.unpack('>I', data[18:22])[0], len(data) - 22)
        self.assertTrue(data.endswith(b'\x00\xff\x2f\x00'))
        self.assertEqual(data.count(b'\x90'), 23)
        self.assertEqual(parity.vlq(0), b'\x00')
        self.assertEqual(parity.vlq(240), b'\x81\x70')
        self.assertEqual(parity.vlq(0x3fff), b'\xff\x7f')

    def test_extract_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'preview.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr(parity.PREVIEW_MODEL, b'weights')
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            with self.assertRaises(SystemExit): parity.extract_model(archive, root / 'm')
            self.assertFalse((root / 'm').exists())
            parity.extract_model(archive, root / 'm', digest)
            self.assertEqual((root / 'm').read_bytes(), b'weights')

    def test_cases(self):
        names = [name for name, _, _ in parity.cases(parity.EXAMPLES)]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn('scale-event.musicxml', names)
        for name, _, args in parity.cases(parity.EXAMPLES):
            self.assertEqual(args.count('OUT'), 1)

    @unittest.skipIf(os.name == 'nt', 'POSIX stub')
    def test_run_and_compare(self):
        with tempfile.TemporaryDirectory(prefix='parity test ') as tmp:
            root = Path(tmp)
            outs = []
            for target in ('linux-x64', 'macos-arm64'):
                package(root / target, target)
                outs.append(root / ('out ' + target))
                parity.run(root / target, outs[-1])
            info = json.loads((outs[0] / parity.INFO).read_text())
            self.assertEqual(info['package_target'], 'linux-x64')
            launched = (outs[0] / 'scale-event.musicxml').read_text().splitlines()
            self.assertEqual(launched[:2], ['scale.musicxml', 'scale-event.musicxml'])
            self.assertEqual(launched[2], '--history-model')
            self.assertEqual(Path(launched[3]).parent.name, 'models')
            self.assertEqual((outs[0] / 'scale-default.musicxml').read_text().splitlines(),
                             ['scale.musicxml', 'scale-default.musicxml'])
            self.assertEqual((outs[0] / 'scale-motion.csv').read_text().splitlines()[0], 'motion')
            self.assertFalse((outs[0] / 'wide-event-auto.json').exists())
            self.assertEqual((outs[0] / 'wide-event-auto.json.stderr.txt').read_text(), 'joint preflight: IntrinsicAttack\n')
            self.assertIn('wide-event-auto.json.stderr.txt', info['sha256'])
            # The two stub packages differ only in where their model lies, which shows in the launcher outputs.
            with self.assertRaises(SystemExit): parity.compare(outs[0], [outs[1]])
            for path in outs[1].iterdir():
                if path.name != parity.INFO:
                    path.write_bytes((outs[0] / path.name).read_bytes())
            parity.compare(outs[0], [outs[1]])
            (outs[1] / 'extra.json').write_text('{}')
            with self.assertRaises(SystemExit): parity.compare(outs[0], [outs[1]])
            (outs[1] / 'extra.json').unlink()
            (outs[1] / 'scale-motion.csv').unlink()
            with self.assertRaises(SystemExit): parity.compare(outs[0], [outs[1]])
            with self.assertRaises(SystemExit): parity.compare(outs[0], [root / 'missing'])
            # A file missing on every platform is still an error.
            for out in outs:
                (out / 'scale-motion.csv').unlink(missing_ok=True)
            with self.assertRaises(SystemExit) as raised: parity.compare(outs[0], [outs[1]])
            self.assertEqual(raised.exception.code, 1)

    @unittest.skipIf(os.name == 'nt', 'POSIX stub')
    def test_run_rejects_bad_package(self):
        with tempfile.TemporaryDirectory(prefix='parity test ') as tmp:
            root = Path(tmp)
            package(root / 'pkg', 'linux-x64')
            (root / 'pkg/models/event.packed').write_bytes(b'tampered')
            with self.assertRaises(SystemExit): parity.run(root / 'pkg', root / 'out')
            package(root / 'failing', 'linux-x64')
            (root / 'failing/bcno-apf').write_text('#!/bin/sh\necho broken >&2\nexit 3\n')
            sums = ''.join(hashlib.sha256((root / 'failing' / n).read_bytes()).hexdigest() + '  ' + n + '\n'
                           for n in ('bcno-apf', 'models/event.packed'))
            (root / 'failing/SHA256SUMS.txt').write_text(sums)
            with self.assertRaises(SystemExit) as raised: parity.run(root / 'failing', root / 'out2')
            self.assertIn('broken', str(raised.exception))

    @unittest.skipIf(os.name == 'nt', 'POSIX stub')
    def test_run_rejects_other_errors_for_expected_error(self):
        # The expected error case must fail with its own exit code and message, not any error.
        for body in ('echo "cannot read model" >&2; exit 1', 'echo "joint preflight: IntrinsicAttack" >&2; exit 101'):
            with tempfile.TemporaryDirectory(prefix='parity test ') as tmp:
                root = Path(tmp)
                package(root / 'pkg', 'linux-x64')
                exe = root / 'pkg/bcno-apf'
                exe.write_text(exe.read_text().replace(
                    'echo "joint preflight: IntrinsicAttack" >&2; exit 1', body))
                sums = ''.join(hashlib.sha256((root / 'pkg' / n).read_bytes()).hexdigest() + '  ' + n + '\n'
                               for n in ('bcno-apf', 'models/event.packed'))
                (root / 'pkg/SHA256SUMS.txt').write_text(sums)
                with self.assertRaises(SystemExit) as raised: parity.run(root / 'pkg', root / 'out')
                self.assertIn('wide-event-auto.json: expected exit 1', str(raised.exception))
                self.assertFalse((root / 'out/wide-event-auto.json.stderr.txt').exists())

    def test_expected_outputs(self):
        wanted = parity.expected_outputs()
        self.assertIn('wide-event-auto.json.stderr.txt', wanted)
        self.assertNotIn('wide-event-auto.json', wanted)
        self.assertEqual(len(wanted), len(parity.cases(parity.EXAMPLES)))

if __name__ == '__main__': unittest.main()
