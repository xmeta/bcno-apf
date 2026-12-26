import unittest
import struct
from package import validate_pe, main
from unittest.mock import patch
from pathlib import Path
import tempfile, hashlib, json, zipfile

class PackageTests(unittest.TestCase):
    def test_pe(self):
        data=bytearray(128)
        data[:2]=b"MZ"
        struct.pack_into("<I",data,60,64)
        data[64:68]=b"PE\0\0"
        struct.pack_into("<H",data,68,0x8664)
        struct.pack_into("<H",data,88,0x20b)
        validate_pe(data)
        for machine in (0x14c,0xaa64):
            struct.pack_into("<H",data,68,machine)
            with self.assertRaises(ValueError): validate_pe(data)
        with self.assertRaises(ValueError): validate_pe(b"MZ")
        with self.assertRaises(ValueError): validate_pe(data[:70])

    def test_orchestration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'distribution').mkdir()
            (root/'examples').mkdir()
            model=root/'model.packed'
            model.write_bytes(b"synthetic model")
            digest=hashlib.sha256(model.read_bytes()).hexdigest()
            for name in ('README.md','finger.ps1','MODEL_CARD.md'):
                (root/'distribution'/name).write_text(digest,encoding='utf-8')
            (root/'examples/scale.musicxml').write_text('<score/>')
            rev='a'*40
            out=root/'out.zip'
            args=['--model',str(model),'--revision',rev,'--output',str(out)]
            def output(cmd,**kwargs):
                if cmd[:2]==['git','rev-parse']: return rev
                if cmd[:2]==['git','status']: return b''
                return 'synthetic toolchain'
            def build(cmd,**kwargs):
                self.assertIn('--locked',cmd)
                target=Path(cmd[cmd.index('--target-dir')+1])
                exe=target/'x86_64-pc-windows-msvc/release/bcno-apf.exe'
                exe.parent.mkdir(parents=True)
                data=bytearray(128)
                data[:2]=b'MZ'
                struct.pack_into('<I',data,60,64)
                data[64:68]=b'PE\0\0'
                struct.pack_into('<H',data,68,0x8664)
                struct.pack_into('<H',data,88,0x20b)
                exe.write_bytes(data)
            with patch('package.subprocess.check_output',side_effect=output), patch('package.subprocess.run',side_effect=build) as runner:
                model.write_bytes(b'wrong')
                with self.assertRaises(SystemExit): main(args,root)
                runner.assert_not_called()
                self.assertFalse(out.exists())
                model.write_bytes(b'synthetic model')
                main(args,root)
                original=out.read_bytes()
                with self.assertRaises(SystemExit): main(args,root)
                self.assertEqual(out.read_bytes(),original)
                self.assertEqual(runner.call_count,1)
            with zipfile.ZipFile(out) as z: z.extractall(root/'extracted')
            stage=root/'extracted/bcno-apf-windows-x64'
            m=json.loads((stage/'MANIFEST.json').read_text())
            self.assertEqual(m['source_revision'],rev)
            self.assertEqual(m['sha256']['models/event.packed'],digest)
            self.assertEqual(m['build']['target'],'x86_64-pc-windows-msvc')
            for name,h in m['sha256'].items():
                self.assertEqual(hashlib.sha256((stage/name).read_bytes()).hexdigest(),h)
            for line in (stage/'SHA256SUMS.txt').read_text().splitlines():
                h,name=line.split('  ',1)
                self.assertEqual(hashlib.sha256((stage/name).read_bytes()).hexdigest(),h)

if __name__=="__main__": unittest.main()
