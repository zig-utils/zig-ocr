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

    def test_layout_matches_once_and_can_reassign(self):
        from .ocrd_layout import matches
        left, right = (0, 0, 10, 4), (10, 0, 20, 4)
        both = (0, 0, 20, 4)
        self.assertEqual(matches([both, left], [left, right], .5), 2)
        self.assertEqual(matches([both, left], [left, right], .75), 1)
        self.assertEqual(matches([left], [left, left], .5), 1)
        self.assertEqual(matches([left, right], [both], .5), 1)

    def test_layout_reading_counts_extra_lines_in_returned_order(self):
        import io
        import json
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from . import ocrd_layout

        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.xml"
            path.write_text("""<PcGts xmlns="urn:page">
              <Page imageFilename="example.png" imageWidth="6" imageHeight="5">
                <TextRegion>
                  <TextLine>
                    <Coords points="2,2 4,2 2,4"/>
                    <TextEquiv><Unicode>ſ</Unicode></TextEquiv>
                  </TextLine>
                </TextRegion>
              </Page>
            </PcGts>""")
            Image.new("L", (6, 5), 0).save(path.with_suffix(".png"))
            result = {"lines": [{"bbox": [0, 0, 2, 2]}, {"bbox": [2, 2, 3, 3]}]}

            def read(config, directory, count):
                self.assertEqual(count, 2)
                with Image.open(directory / "0.png") as first:
                    self.assertEqual(first.size, (2, 2))
                return ["?", "ſ"]

            with (patch("sys.argv", ["layout", folder, "--model", "test"]),
                  patch("subprocess.check_output", return_value=json.dumps(result)),
                  patch.object(ocrd_layout, "predict_batch", read),
                  redirect_stdout(io.StringIO()) as output):
                ocrd_layout.main()
            report = json.loads(output.getvalue())
            self.assertEqual(report["total"]["matched75"], 1)
            self.assertEqual(report["reading"]["total"]["edits"], 2)
            self.assertEqual(report["reading"]["total"]["word_edits"], 1)

    def test_whole_page_keeps_blank_lines_and_ignores_region_text(self):
        import xml.etree.ElementTree as ET
        from .ocrd_pages import transcription

        page = ET.fromstring("""<Page xmlns="urn:page">
            <TextRegion>
              <TextLine><TextEquiv><Unicode> Z </Unicode></TextEquiv></TextLine>
              <TextLine><TextEquiv><Unicode/></TextEquiv></TextLine>
              <TextEquiv><Unicode>other</Unicode></TextEquiv>
            </TextRegion>
            <TextRegion>
              <TextLine><TextEquiv><Unicode>A</Unicode></TextEquiv></TextLine>
            </TextRegion>
        </Page>""")
        self.assertEqual(transcription(page), " Z \n\nA")
        ET.SubElement(page, "TextLine")
        with self.assertRaises(ValueError):
            transcription(page)
        with self.assertRaises(ValueError):
            transcription(ET.Element("Page"))
