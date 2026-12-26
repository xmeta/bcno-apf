import unittest
import pickle
import struct
from pathlib import Path
import tempfile
import json
from elise_keys import read_keys


def fixture(dtype="f8", module="numpy.core.multiarray"):
    def u(s):
        b=s.encode()
        return b"\x8c"+bytes([len(b)])+b
    raw=struct.pack("<"+("d" if dtype=="f8" else "f")*26400,*([0]*26399+[1]))
    data=(b"\x80\x04"+u(module)+b"\x94"+u("_reconstruct")+b"\x94\x93\x94"+
          u("numpy")+b"\x94"+u("ndarray")+b"\x94\x93\x94K\x00\x85\x94C\x01b\x94\x87\x94R\x94(K\x01M,\x01KX\x86\x94h\x03"+
          u("dtype")+b"\x94\x93\x94"+u(dtype)+b"\x94\x89\x88\x87\x94R\x94(K\x03"+u("<")+
          b"\x94NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK\x00t\x94b\x89B"+
          struct.pack("<I",len(raw))+raw+b"\x94t\x94b.")
    return data,raw

class KeysTests(unittest.TestCase):
    def test_array(self):
        for dtype in ("f4","f8"):
            for module in ("numpy.core.multiarray","numpy._core.multiarray"):
                data,raw=fixture(dtype,module)
                self.assertEqual(read_keys(data),(300,"<"+dtype,raw))

    def test_reject(self):
        data,_=fixture()
        for bad in (data+b".",data[:-1],pickle.dumps({"a":1}),fixture("i4")[0],fixture(module="evil")[0]):
            with self.assertRaises(ValueError):
                read_keys(bad)
