import io
import unittest
from zipfile import ZipFile

from PIL import Image

from .korie import fields


class KorieTest(unittest.TestCase):
    def test_group_before_sampling_preserves_all_fields_and_whitespace(self):
        jpeg = io.BytesIO()
        Image.new("RGB", (3, 2), "white").save(jpeg, "JPEG")
        with ZipFile(io.BytesIO(), "w") as archive:
            for index in reversed(range(11)):
                for key in ["A", "B_C"]:
                    stem = f"test/IMG{index:02}_{key}"
                    archive.writestr(stem + ".jpg", jpeg.getvalue())
                    archive.writestr(stem + ".txt", "  가\n")
            rows = list(fields(archive, 0))
            self.assertEqual([r[0] for r in rows], ["IMG00"] * 2 + ["IMG10"] * 2)
            self.assertTrue(all(t == "  가\n" and im.mode == "L" for _, t, im in rows))
            self.assertEqual([r[0] for r in fields(archive, 5)], ["IMG05"] * 2)

    def test_unpaired_field_fails_even_outside_sample(self):
        with ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("test/IMG00_A.txt", "a")
            with self.assertRaises(ValueError):
                list(fields(archive, 5))
