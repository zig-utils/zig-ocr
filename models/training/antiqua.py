"""Generate synthetic Greek and Latin lines from separate print and scan grids."""
import random
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from generate import WORDS
from scans import FONTS

GREEK = """ὁ ἡ τό καί ὅτι δὴ μὲν δὲ ἀλλά οὐ γὰρ ὅς ὦ τῆς τοῦ περὶ διὰ ὑπὸ
πρὸς αὐτός ὡς ἐν τῶν τὰ τὸν ἢ ἐπί ἐκ μή ἵνα εἰ οἱ αἱ ἄν ὧν ὃν ὅτε τις ἔτι
οὕτως τοῖς σὺν εἰς ἐστὶν ἄνθρωπος λόγος βίος κόσμος σοφία ἔργον ψυχή βουλή
γῆ πρᾶξις λέγει φαίνεται ἀρχή φίλος ζῷον ναῦς βωμός χάρις ψῆφος φύσις
μέγα νόμος θεός ἀνήρ ἔχει ἦν δίκη ὄνομα ἀεί γένος ἡμέρα ἐγώ ὄψις ζεῦγος
νῦν νέος βραχύς ὕδωρ μῦθος ὁδός πόλις καρδία εἶναι ῥῆμα ἔθος λαός ὀρθῶς
τῷ ἀπὸ χρὴ σοί κοινὸν ἐγὼ πάλιν ἑαυτῷ σῶμα τέλος ἔτος χώρα ἀγαθός
Κόρινθος Ἀθήνα Φίλιππος Ζεύς Ἥρα χρόνου οὗτος σήμερον τούτῳ ἔφη""".split()
LETTERS = "αβγδεζηθικλμνξοπρστυφχψω"
VOWELS = "αεηιουωάέήίόύώὰὲὴὶὸὺὼᾶῆῖῦῶ"
LATIN = WORDS + """für über können Größe März früher heißt wird wäre mit seine
unter auch durch quae autem quod tamen igitur etiam neque omnia sunt dixit""".split()


def greek_word(rng):
    if rng.random() < 0.55:
        return rng.choice(GREEK)
    chars = rng.choices(LETTERS, k=rng.randint(3, 7))
    chars[rng.randrange(len(chars))] = rng.choice(VOWELS)
    if chars[-1] == "σ":
        chars[-1] = "ς"
    return "".join(chars)


def label(rng, i):
    if i % 4 == 0:
        text = " ".join(rng.choices(LATIN, k=rng.choice([1, 2, 2, 3])))
        if rng.random() < 0.55:
            text = rng.choice(["§ ", "p. ", "V. ", ""]) + str(rng.randrange(1, 2000)) + ". " + text
    else:
        text = " ".join(greek_word(rng) for _ in range(rng.choice([1, 2, 2, 3])))
        if rng.random() < 0.12:
            text = "".join(c for c in unicodedata.normalize("NFD", text.upper())
                           if not unicodedata.combining(c))
        if rng.random() < 0.15:
            text += " " + rng.choice(LATIN)
    return text + rng.choice([""] * 10 + [".", ",", "·", "ʼ", "’", ":", " —"])


def render(rng, text):
    face = rng.choice(["Times New Roman", "Times New Roman Italic",
                       "Times New Roman Bold", "Times New Roman", "Arial"])
    font = ImageFont.truetype(str(FONTS / (face + ".ttf")), 96)
    x0, y0, x1, y1 = font.getbbox(text)
    x, y = rng.randint(1, 12), rng.randint(0, 20)
    size = (x1 - x0 + x + rng.randint(1, 12), y1 - y0 + y + rng.randint(0, 20))
    page = Image.new("L", size, 255)
    ImageDraw.Draw(page).text((x - x0, y - y0), text, font=font, fill=0)
    h = rng.randint(30, 72)
    w = round(page.width * h / page.height * rng.uniform(0.82, 1.18))
    page = page.resize((w, h), Image.Resampling.LANCZOS)
    threshold = rng.randint(100, 186)
    return page.point(lambda p: 0 if p < threshold else 255)


def main():
    rng = random.Random(438713)
    seen = {p.read_text(encoding="utf-8").strip()
            for group in ("latin", "letters", "scans", "documents", "glyph", "thermal")
            for p in Path(".").glob(group + "-*.gt.txt")}
    for split, count in (("train", 1536), ("val", 160), ("test", 240)):
        with open(f"antiqua-{split}.lst", "w") as manifest:
            for i in range(count):
                text = label(rng, i)
                while text in seen:
                    text = label(rng, i)
                seen.add(text)
                stem = f"antiqua-{split}-{i}"
                render(rng, text).save(stem + ".png")
                Path(stem + ".gt.txt").write_text(text + "\n", encoding="utf-8")
                print(stem + ".png", file=manifest)


if __name__ == "__main__":
    main()
