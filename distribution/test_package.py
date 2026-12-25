import unittest
import struct
from package import validate_pe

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

if __name__=="__main__": unittest.main()
