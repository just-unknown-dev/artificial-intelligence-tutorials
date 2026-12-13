# AI15 helper: builds corpus.txt, the small text the hands-on model learns from: the spoken narration of this
# channel's AI episodes 1-13 (the owner's own text), one paragraph per line, in episode order.
# Rule: in each script.long.md, after the first "## S" scene heading, keep every non-empty line that isn't a heading
# ("#"), a visual / components / timing line (">") or a rule ("---"). That's exactly the text the narrator reads.
# One change: the 4 accented letters ("resumes" in AI06) are written without accents, so every character is plain ASCII.
# Run:  python make_corpus.py > make_corpus.txt      (standard library only); writes corpus.txt

import collections
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = os.path.abspath(os.path.join(HERE, "..", ".."))
paths = sorted(glob.glob(os.path.join(SERIES, "ai[01][0-9]-*", "script.long.md")))
paths = [p for p in paths if 1 <= int(os.path.basename(os.path.dirname(p))[2:4]) <= 13]

paragraphs, per_episode = [], []
for path in paths:
    in_scenes, n_before = False, len(paragraphs)
    for line in open(path, encoding="utf-8").read().splitlines():
        line = line.strip()
        if line.startswith("## S"):
            in_scenes = True
            continue
        if not in_scenes or not line or line.startswith(("#", ">", "---")):
            continue
        paragraphs.append(line.replace("é", "e"))
    words = sum(len(p.split()) for p in paragraphs[n_before:])
    per_episode.append((os.path.basename(os.path.dirname(path)), len(paragraphs) - n_before, words))

text = "\n".join(paragraphs) + "\n"
with open(os.path.join(HERE, "corpus.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write(text)

print("corpus.txt: the narration of AI01-AI13 (the channel's own scripts), one paragraph per line")
for name, n_par, n_words in per_episode:
    print(f"  {name}: {n_par} paragraphs, {n_words:,} words")
counts = collections.Counter(text)
print(f"total: {len(paragraphs):,} paragraphs, {len(text.split()):,} words, {len(text):,} characters")
print(f"distinct characters (the model's vocabulary): {len(counts)}")
print("characters by frequency:", " ".join(repr(c) + f":{n}" for c, n in counts.most_common()))
print("first 200 characters:", repr(text[:200]))
