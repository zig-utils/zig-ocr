"""Make deterministic, disjoint train, validation and evaluation lists for render.m."""
import itertools
import random
import string

WORDS = """
the be to of and a in that have I it for not on he as you do at this but his by from they
say her she or an my one all so up out if about get go me can like time no him know take
people into year your good some could them see other than then look only come its over
think also back after use two how our first even any these give day most us day reading
paper page forms title sample number rotate Latin list ink handwriting machine archive case
register Roman range Section print letters model camera street road foot house entries
table train token paragraph river tree note approval font shapes document report audit
total date tempo type lower flag answer choice match page quarter example quality
unexpected method message tablet limits press silver across online rule policy input card
school class box round east west file perfect book search reader map mail contact river
winter dawn clue Tom time True tone thing directory stay tea teach tech tool trip term
under unit until certain city London Paris Athens York Lisbon Madrid Oxford Dresden Bonn
London Leipzig Erfurt Bremen Munich Hamburg Salzburg Leipzig Bahnhof Seite Stadt Haus
Archiv Zeit Januar Hamburg Handel Buch Namen Bitte Schule Daten Frau Vater Beitrag
""".split()
FACES = ["system", "system", "system", "Helvetica", "ArialMT"]
SYRIAC_FACES = ["EstrangeloEdessa", "EstrangeloTalada", "NotoSansSyriac-Regular"]
SYRIAC = "ܐܕܗܘܝܟܠܡܢܣܦܪܬ"


def phrase(rng, i):
    def digits():
        return "".join(rng.choices(string.digits, k=rng.choice([3, 4, 4, 5, 6, 8, 10])))

    if i % 4 == 0:
        return digits()
    word = rng.choice(WORDS).capitalize()
    if i % 4 == 1:
        return f"{word} {rng.randrange(1500, 2099)}"
    if i % 4 == 2:
        return f"{word} {rng.choice(WORDS)}"
    return f"{word} {digits()}"


def letters(rng, i):
    # Give uppercase and lowercase letters coverage independent of word frequency.
    words = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 7)))
             for _ in range(2)]
    if i % 4 == 0:
        return " ".join(words).upper()
    return " ".join(words).capitalize()


def syriac(rng, i):
    words = []
    for _ in range(rng.randint(3, 5)):
        word = "".join(rng.choices(SYRIAC, k=rng.choice([2, 3, 3, 4, 5])))
        words.append(word + ("." if rng.random() < 0.09 else ""))
    return " ".join(words)


def write_row(rows, images, base, face, size, label):
    print(base, face, size, label, file=rows, sep="\t")
    print(base + ".png", file=images)


def generate(name, seed, make, counts, seen, *, balanced=False):
    rng = random.Random(seed)
    with open(name + ".tsv", "w", encoding="utf-8") as rows:
        for split, count in zip(["train", "val", "test"], counts):
            with open(f"{name}-{split}.lst", "w") as images:
                for i in range(count):
                    label = make(rng, i)
                    while label in seen:
                        label = make(rng, i)
                    seen.add(label)
                    if make in (syriac, clusters):
                        # Draw once in both modes so changing the font distribution
                        # does not change the text or sizes for a given seed.
                        face = rng.choices(SYRIAC_FACES, [60, 15, 25])[0]
                        if balanced:
                            face = SYRIAC_FACES[i % len(SYRIAC_FACES)]
                        size = rng.choice([32, 40, 46, 54])
                    else:
                        face = rng.choice(FACES)
                        size = rng.choice([32, 40, 44, 52, 56, 60])
                    base = f"{name}-{split}-{i}"
                    write_row(rows, images, base, face, size, label)


def clusters(rng, i):
    words = []
    count = rng.randint(3, 5)
    position = rng.randrange(count)
    for j in range(count):
        if j == position:
            # Cover each letter alone, doubled and tripled in varying word positions.
            word = SYRIAC[i % len(SYRIAC)] * (1 + i // len(SYRIAC) % 3)
        else:
            word = "".join(rng.choices(SYRIAC, k=rng.randint(1, 5)))
        words.append(word + ("." if rng.random() < 0.09 else ""))
    return " ".join(words)


def varied_context(rng, cycle, letter, length):
    """Rotate each repeated letter through both edges and the interior."""
    words = ["".join(rng.choices(SYRIAC, k=rng.choice([1, 1, 2, 2, 3, 4, 5])))
             for _ in range(rng.randint(2, 4))]
    position = (0, len(words), rng.randrange(1, len(words)))[cycle % 3]
    words.insert(position, letter * length)
    return " ".join(w + ("." if rng.random() < 0.10 else "") for w in words)


def neighbors(rng, _cycle, left, right):
    """Preserve an ordered pair of adjacent one-letter words in each line."""
    words = ["".join(rng.choices(SYRIAC, k=rng.choice([1, 1, 2, 3, 4])))
             for _ in range(rng.randint(2, 3))]
    pos = rng.randint(0, len(words))
    words[pos:pos] = [left, right]
    if rng.random() < 0.5:
        repeat = rng.choice([i for i in range(len(words)) if i not in (pos, pos + 1)])
        words[repeat] = rng.choice(SYRIAC) * rng.randint(2, 3)
    return " ".join(w + ("." if rng.random() < 0.12 else "") for w in words)


def generate_cycles(name, seed, make, variants, counts, seen):
    # Assign the font within the product. Cycling it by row index can couple
    # each repeated-letter pattern to a single font across the entire split.
    rng = random.Random(seed)
    with open(name + ".tsv", "w", encoding="utf-8") as rows:
        for split, cycles in counts.items():
            with open(f"{name}-{split}.lst", "w") as images:
                for cycle in range(cycles):
                    cases = list(itertools.product(SYRIAC, variants, SYRIAC_FACES))
                    rng.shuffle(cases)
                    for i, (letter, variant, face) in enumerate(cases):
                        label = make(rng, cycle, letter, variant)
                        while label in seen:
                            label = make(rng, cycle, letter, variant)
                        seen.add(label)
                        base = f"{name}-{split}-{cycle * len(cases) + i}"
                        size = rng.choice([32, 40, 46, 54])
                        write_row(rows, images, base, face, size, label)


if __name__ == "__main__":
    seen = set()
    generate("latin", 81342, phrase, (180, 24, 40), seen)
    generate("letters", 7291, letters, (192, 48, 80), seen)
    generate("book", 36810, syriac, (700, 42, 90), seen)
    generate("clusters", 9721, clusters, (1092, 78, 156), seen)
    generate("faces-words", 25445, syriac, (720, 60, 120), seen, balanced=True)
    generate("faces-short", 26082, clusters, (1170, 78, 156), seen, balanced=True)
    generate_cycles("contexts", 570247, varied_context, range(1, 4),
                    dict(train=30, val=3, test=3), seen)
    generate_cycles("neighbors", 791218, neighbors, SYRIAC, dict(train=6, val=1), seen)
