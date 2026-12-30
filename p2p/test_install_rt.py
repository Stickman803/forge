import hashlib
import os
from pathlib import Path
import tempfile
import unittest

import install_rt as rt


@unittest.skipUnless(os.name == "nt" and (rt.SOURCE / rt.HIP).exists(), "needs the Windows HIP 7.17 build")
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = (rt.SOURCE / rt.HIP).read_bytes()

    def test_only_read_branch_and_checksum_change(self):
        data, info = rt.patched(self.stock)
        offset, field = rt.locate(self.stock)
        self.assertEqual(self.stock[offset - 2:offset + 14].hex(), "a8080f8485000000a8040f847d000000")
        self.assertEqual(data[offset:offset + 6], rt.NOP)
        self.assertEqual(rt.checksum(data), (info["pe_checksum"],) * 2)
        self.assertEqual(hashlib.sha256(data).hexdigest(), info["patched_sha256"])
        data[field:field + 4] = self.stock[field:field + 4]
        data[offset:offset + 6] = self.stock[offset:offset + 6]
        self.assertEqual(data, self.stock)

    def test_reject_ambiguous_missing_and_unknown_builds(self):
        stock = bytearray(self.stock)
        offset, _ = rt.locate(stock)
        match = rt.COMPAT.search(stock)
        stock[offset + 64:offset + 64 + len(match[0])] = match[0]
        with self.assertRaisesRegex(ValueError, "found 2"):
            rt.locate(stock)
        stock = bytearray(self.stock)
        stock[offset] ^= 1
        with self.assertRaisesRegex(ValueError, "found 0"):
            rt.locate(stock)
        with self.assertRaisesRegex(ValueError, "Unrecognized HIP build"):
            rt.patched(self.stock + b"x")

    def test_repeat_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "runtime"
            manifest = rt.install(package=package)
            hip = package / "bin" / rt.HIP
            timestamp = hip.stat().st_mtime_ns
            self.assertEqual(rt.install(package=package), manifest)
            self.assertEqual(hip.stat().st_mtime_ns, timestamp)
            hip.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Left unchanged"):
                rt.install(package=package)
            self.assertEqual(hip.read_bytes(), b"changed")
            self.assertEqual(rt.digest(rt.SOURCE / rt.HIP), rt.STOCK)


if __name__ == "__main__":
    unittest.main()
