import unittest
import struct
from package import validate_pe, validate_elf, validate_macho, main, TARGETS
from unittest.mock import patch
from pathlib import Path
import tempfile, hashlib, json, zipfile, os, stat, subprocess, shutil

def pe():
    data=bytearray(128)
    data[:2]=b'MZ'
    struct.pack_into('<I',data,60,64)
    data[64:68]=b'PE\0\0'
    struct.pack_into('<H',data,68,0x8664)
    struct.pack_into('<H',data,88,0x20b)
    return data

def elf():
    data=bytearray(64)
    data[:6]=b'\x7fELF\x02\x01'
    struct.pack_into('<HH',data,16,3,62)
    return data

def macho():
    data=bytearray(32)
    data[:4]=b'\xcf\xfa\xed\xfe'
    struct.pack_into('<III',data,4,0x0100000C,0,2)
    return data

ROOT=Path(__file__).resolve().parent
BINARIES={'windows-x64':pe,'linux-x64':elf,'macos-arm64':macho}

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

    def test_elf(self):
        data=elf()
        validate_elf(data)
        struct.pack_into('<H',data,16,2)
        validate_elf(data)
        for offset,value in ((16,1),(18,183),(18,3)):
            bad=bytearray(data)
            struct.pack_into('<H',bad,offset,value)
            with self.assertRaises(ValueError): validate_elf(bad)
        for index,value in ((4,1),(5,2)):
            bad=bytearray(data)
            bad[index]=value
            with self.assertRaises(ValueError): validate_elf(bad)
        with self.assertRaises(ValueError): validate_elf(pe())
        with self.assertRaises(ValueError): validate_elf(data[:20])

    def test_macho(self):
        data=macho()
        validate_macho(data)
        for offset,value in ((4,0x01000007),(4,12),(12,6)):
            bad=bytearray(data)
            struct.pack_into('<I',bad,offset,value)
            with self.assertRaises(ValueError): validate_macho(bad)
        with self.assertRaises(ValueError): validate_macho(elf())
        with self.assertRaises(ValueError): validate_macho(b'\xca\xfe\xba\xbe'+bytes(28))
        with self.assertRaises(ValueError): validate_macho(data[:16])

    def test_targets(self):
        for name,(triple,exe,launcher,check) in TARGETS.items():
            self.assertTrue(ROOT.joinpath(launcher).is_file())
            check(BINARIES[name]())
            for other,make in BINARIES.items():
                if other!=name:
                    with self.assertRaises(ValueError): check(make())

    def test_orchestration(self):
        for target in TARGETS:
            with self.subTest(target=target):
                self.orchestrate(target)

    def orchestrate(self,target):
        triple,exe_name,launcher,_=TARGETS[target]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'distribution').mkdir()
            (root/'examples').mkdir()
            model=root/'model.packed'
            model.write_bytes(b"synthetic model")
            digest=hashlib.sha256(model.read_bytes()).hexdigest()
            for name in ('README.md','finger.ps1','finger.sh','MODEL_CARD.md'):
                (root/'distribution'/name).write_text(digest,encoding='utf-8')
            (root/'examples/scale.musicxml').write_text('<score/>')
            rev='a'*40
            out=root/'out.zip'
            args=['--model',str(model),'--revision',rev,'--output',str(out)]
            if target!='windows-x64':
                args+=['--target',target]
            def output(cmd,**kwargs):
                if cmd[:2]==['git','rev-parse']: return rev
                if cmd[:2]==['git','status']: return b''
                return 'synthetic toolchain'
            def build(cmd,**kwargs):
                self.assertIn('--locked',cmd)
                self.assertEqual(cmd[cmd.index('--target')+1],triple)
                target_dir=Path(cmd[cmd.index('--target-dir')+1])
                exe=target_dir/triple/'release'/exe_name
                exe.parent.mkdir(parents=True)
                exe.write_bytes(BINARIES[target]())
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
            prefix='bcno-apf-'+target+'/'
            with zipfile.ZipFile(out) as z:
                infos={i.filename[len(prefix):]:i for i in z.infolist()}
                self.assertTrue(all(i.filename.startswith(prefix) for i in z.infolist()))
                z.extractall(root/'extracted')
            self.assertEqual(set(infos),{exe_name,launcher,'README.md','MODEL_CARD.md','MANIFEST.json',
                'SHA256SUMS.txt','models/event.packed','examples/scale.musicxml'})
            if target!='windows-x64':
                for name,info in infos.items():
                    self.assertEqual(info.create_system,3)
                    self.assertEqual(info.external_attr>>16,0o100755 if name in (exe_name,launcher) else 0o100644)
            stage=root/'extracted'/prefix
            m=json.loads((stage/'MANIFEST.json').read_text())
            self.assertEqual(m['target'],target)
            self.assertEqual(m['source_revision'],rev)
            self.assertEqual(m['sha256']['models/event.packed'],digest)
            self.assertEqual(m['build']['target'],triple)
            for name,h in m['sha256'].items():
                self.assertEqual(hashlib.sha256((stage/name).read_bytes()).hexdigest(),h)
            for line in (stage/'SHA256SUMS.txt').read_text().splitlines():
                h,name=line.split('  ',1)
                self.assertEqual(hashlib.sha256((stage/name).read_bytes()).hexdigest(),h)
            if target!='windows-x64' and os.name!='nt' and shutil.which('unzip'):
                unpacked=root/'unzip'
                subprocess.run(['unzip','-q',str(out),'-d',str(unpacked)],check=True)
                for name in (exe_name,launcher):
                    self.assertTrue(os.stat(unpacked/prefix/name).st_mode&stat.S_IXUSR)

if __name__=="__main__": unittest.main()
