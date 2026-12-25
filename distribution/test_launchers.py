from pathlib import Path
import subprocess, tempfile, shutil, unittest, os
ROOT=Path(__file__).resolve().parent
class Launchers(unittest.TestCase):
    def test_windows(self):
        if os.name != 'nt': self.skipTest('Windows only')
        with tempfile.TemporaryDirectory(prefix='launcher test ') as tmp:
            base=Path(tmp)/'package space'
            base.mkdir()
            shutil.copyfile(ROOT/'finger.ps1',base/'finger.ps1')
            cmd=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(base/'finger.ps1')]
            for args in ([],['input','output'],['input','output','--history-model','other']):
                self.assertNotEqual(subprocess.run(cmd+args,cwd=tmp,capture_output=True).returncode,0)
    def test_windows_forwarding(self):
        if os.name != 'nt': self.skipTest('Windows only')
        with tempfile.TemporaryDirectory(prefix='launcher test ') as tmp:
            base=Path(tmp)/'package space'
            base.mkdir()
            shutil.copyfile(ROOT/'finger.ps1',base/'finger.ps1')
            (base/'models').mkdir()
            (base/'models/event.packed').touch()
            src=Path(tmp)/'stub.rs'
            src.write_text('fn main(){for a in std::env::args().skip(1){println!("{}",a);}std::process::exit(17);}')
            subprocess.run(['rustc',str(src),'-o',str(base/'bcno-apf.exe')],check=True)
            cmd=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(base/'finger.ps1')]
            result=subprocess.run(cmd+['input space','output space'],cwd=tmp,capture_output=True,text=True)
            self.assertEqual(result.returncode,17)
            args=result.stdout.splitlines()
            self.assertEqual(len(args),4)
            self.assertEqual(args[:3],['input space','output space','--history-model'])
            self.assertTrue(os.path.samefile(args[3],base/'models/event.packed'))
            result=subprocess.run(cmd+['input','output','--history-model','other'],cwd=tmp,capture_output=True)
            self.assertNotEqual(result.returncode,17)
            self.assertIn(b'Use bcno-apf.exe directly',result.stderr)
    def test_posix(self):
        if os.name=='nt': self.skipTest('POSIX only')
        with tempfile.TemporaryDirectory(prefix='launcher test ') as tmp:
            base=Path(tmp)/'package space'
            base.mkdir()
            shutil.copyfile(ROOT/'finger.sh',base/'finger.sh')
            cmd=['sh',str(base/'finger.sh')]
            self.assertNotEqual(subprocess.run(cmd+['input','output'],cwd=tmp).returncode,0)
            (base/'models').mkdir()
            (base/'models/event.packed').touch()
            exe=base/'bcno-apf'
            exe.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 17\n')
            exe.chmod(0o755)
            result=subprocess.run(cmd+['input space','output space'],cwd=tmp,capture_output=True,text=True)
            self.assertEqual(result.returncode,17)
            self.assertEqual(result.stdout.splitlines(),['input space','output space','--history-model',str(base/'models/event.packed')])
            self.assertNotEqual(subprocess.run(cmd+['input','output','--history-model','other'],cwd=tmp).returncode,17)
if __name__=='__main__': unittest.main()
