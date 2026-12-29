"""Small PAGE extraction and scoring tests. Run python3 -m unittest bench.test_ocrd."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .ocrd import lines
from .unlv import score


class PageTests(unittest.TestCase):
    def test_polygon_and_verbatim_text(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.xml"
            path.write_text("""<PcGts xmlns="urn:page">
              <Page imageFilename="GT-PAGE/example.png" imageWidth="6" imageHeight="5">
                <TextRegion>
                  <TextLine>
                    <Coords points="2,2 4,2 2,4"/>
                    <TextEquiv><Unicode> ſ  é </Unicode></TextEquiv>
                  </TextLine>
                  <TextEquiv><Unicode>Region text</Unicode></TextEquiv>
                </TextRegion>
              </Page>
            </PcGts>""", encoding="utf-8")
            Image.new("L", (6, 5), 0).save(path.with_suffix(".png"))
            (image, ref), = lines(path)
            self.assertEqual(ref, " ſ  e\u0301 ")
            self.assertEqual(image.size, (3, 3))
            self.assertEqual(image.tobytes(), bytes([0, 0, 0, 0, 0, 255, 0, 255, 255]))
            Image.new("L", (5, 6), 0).save(path.with_suffix(".png"))
            with self.assertRaises(ValueError):
                list(lines(path))

    def test_empty_reference_keeps_insertions(self):
        result = score([("", "x")])
        self.assertEqual((result["edits"], result["word_edits"]), (1, 1))
        self.assertIsNone(result["cer"])
        self.assertIsNone(result["wer"])
        result = score([("", "x"), ("ab", "ab")])
        self.assertEqual((result["cer"], result["wer"], result["exact"]), (0.5, 1, 1))
