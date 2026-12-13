# AI20 helper: builds series_scenes.json, the knowledge base for this episode's RAG: the spoken narration of this
# channel's AI episodes 1-14 (the owner's own text), one record per scene, with where it came from.
# Rule (the same as AI14's and AI15's corpus): in each script.long.md, after the first "## S" scene heading, keep every
# non-empty line that isn't a heading ("#"), a visual / components / timing line (">") or a rule ("---"). That's exactly
# the text the narrator reads. Each record keeps the scene's paragraphs separately, so we can chunk by sentence,
# paragraph or scene later.
# Episodes 15-19 were still being written when this snapshot was taken (2026-12-04; AI15's script still had unfilled
# number slots), so the knowledge base stops at 14, the last finished episode;
# the snapshot is frozen in series_scenes.json so every later run sees exactly the same documents.
# Run:  python make_kb.py > make_kb.txt      (standard library only); writes series_scenes.json

import glob
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = os.path.abspath(os.path.join(HERE, "..", ".."))
paths = sorted(glob.glob(os.path.join(SERIES, "ai[0-9][0-9]-*", "script.long.md")))
paths = [p for p in paths if 1 <= int(os.path.basename(os.path.dirname(p))[2:4]) <= 14]

scenes = []
for path in paths:
    lines = open(path, encoding="utf-8").read().splitlines()
    episode = "AI" + os.path.basename(os.path.dirname(path))[2:4]
    title = re.sub(r"^# AI\d\d · | \(long form\)$", "", lines[0].strip())
    current = None
    for line in lines:
        line = line.strip()
        m = re.match(r"^## (S\d\d) · (.+)$", line)
        if m:
            current = {"id": f"{episode} {m.group(1)}", "episode": episode, "episode_title": title,
                       "scene": m.group(1), "scene_title": m.group(2), "paragraphs": []}
            scenes.append(current)
            continue
        if current is None or not line or line.startswith(("#", ">", "---")):
            continue
        current["paragraphs"].append(line)

with open(os.path.join(HERE, "series_scenes.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(scenes, f, ensure_ascii=False, indent=1)

print("series_scenes.json: the narration of AI01-AI14 (the channel's own scripts), one record per scene")
for ep in sorted({s["episode"] for s in scenes}):
    ss = [s for s in scenes if s["episode"] == ep]
    words = sum(len(p.split()) for s in ss for p in s["paragraphs"])
    print(f"  {ep} · {ss[0]['episode_title']}: {len(ss)} scenes, "
          f"{sum(len(s['paragraphs']) for s in ss)} paragraphs, {words:,} words")
n_words = [sum(len(p.split()) for p in s["paragraphs"]) for s in scenes]
print(f"total: {len(scenes)} scenes, {sum(len(s['paragraphs']) for s in scenes):,} paragraphs, {sum(n_words):,} words")
print(f"words per scene: min {min(n_words)}, median {sorted(n_words)[len(n_words) // 2]}, max {max(n_words)}")
print("first record:", json.dumps(scenes[0], ensure_ascii=False)[:400])
