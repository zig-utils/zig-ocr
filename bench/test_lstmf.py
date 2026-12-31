from io import BytesIO
import unittest

from .lstmf import records


def size(value):
    return value.to_bytes(4, "little")


def field(data):
    return size(len(data)) + data


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.image = b"\x89PNG\r\n\x1a\n"
        self.text = "한 글  "
        record = (b"\x01" + field(b"a.png") + size(5) + field(self.image)
                  + field(b"kor") + field(self.text.encode()) + size(1)
                  + bytes(8) + size(1) + field(b"box") + b"\x00")
        self.data = size(2) + record * 2

    def test_record_boundaries_and_verbatim_text(self):
        self.assertEqual(list(records(BytesIO(self.data))), [(self.image, self.text)] * 2)

    def test_incomplete_and_extra_records_fail(self):
        for data in [self.data[:-1], self.data + b"\x00", size(1) + b"\x00",
                     size(1) + b"\x01" + size(0xffffffff)]:
            with self.assertRaises(ValueError):
                list(records(BytesIO(data)))
