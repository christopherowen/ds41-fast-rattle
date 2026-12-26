import struct
import unittest
from tp2_artifacts import DECLS, SYMBOL, moe, standalone


def artifact(image, kind=0x200):
    size = 32 + 3 + 24
    header = b"OXIDEART" + struct.pack("<2HI3H", 2, 32, size + len(image), 3, 0, 1)
    return header.ljust(32, b"\0") + b"moe" + struct.pack("<2H2I", kind, 0, size, len(image)).ljust(24, b"\0") + image


class ArtifactTests(unittest.TestCase):
    def test_exact_binary_only(self):
        image = b"\x7fELF" + SYMBOL
        self.assertEqual(moe(b"host" + artifact(b"unrelated") + artifact(image)), image)
        for invalid in [artifact(image, 1), artifact(SYMBOL), artifact(image) + artifact(image + b"!")]:
            with self.assertRaises(ValueError):
                moe(invalid)

    def test_standalone_declarations(self):
        source = standalone()
        self.assertEqual(source.count("pub "), 17)
        self.assertNotIn("Rattle", source)
        for names in DECLS.values():
            for name in names:
                self.assertEqual(source.count(f"pub {name} : "), 1)
