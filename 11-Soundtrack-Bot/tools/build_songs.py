"""Combine data/songs/*.txt into data/songs.local.json (and python/songs.local.json for the board),
then print a coverage report: which songs contain each common command word.

Run:  python3 tools/build_songs.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SONG_DIR = ROOT / "data" / "songs"
OUTPUTS = [ROOT / "data" / "songs.local.json", ROOT / "python" / "songs.local.json"]
COMMAND_WORDS = ["hi", "hello", "turn", "around", "left", "right", "go", "stop", "up", "down",
                 "look", "move", "dance", "spin", "wait", "come"]
LINE = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$")


def parse(path):
    meta, lines, in_header = {}, [], True
    for raw in path.read_text().splitlines():
        if in_header:
            if not raw.strip():
                in_header = False
                continue
            key, _, value = raw.partition(":")
            meta[key.strip()] = value.strip()
            continue
        match = LINE.match(raw)
        if match:
            text = match.group(3).strip()
            if text:
                lines.append({"t": int(match.group(1)) * 60 + float(match.group(2)), "text": text})
        elif raw.strip():
            lines.append({"t": None, "text": raw.strip()})     # plain (untimed) lyrics
    return {
        "title": meta.get("title", path.stem),
        "artist": meta.get("artist", ""),
        "youtube": meta.get("youtube", ""),
        "offset": float(meta.get("offset", 0) or 0),
        "bpm": float(meta.get("bpm", 100) or 100),
        "lines": lines,
    }


def words(text):
    return set(re.findall(r"[a-z']+", text.lower().replace("'", "")))


def main():
    songs = []
    for path in sorted(SONG_DIR.glob("*.txt")):
        song = parse(path)
        if not song["lines"]:
            print(f"skip (no lyrics): {path.name}")
            continue
        if song["youtube"] in ("", "TODO"):
            print(f"note: {song['title']} has no YouTube ID yet (the page can't play it)")
        songs.append(song)
    for out in OUTPUTS:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(songs))
    print(f"\nWrote {len(songs)} songs to " + ", ".join(str(o.relative_to(ROOT)) for o in OUTPUTS))

    print("\nCoverage: command word -> songs containing it")
    vocab = [(s["title"], set().union(*(words(l["text"]) for l in s["lines"]))) for s in songs]
    for word in COMMAND_WORDS:
        hits = [title for title, vocabulary in vocab if word in vocabulary]
        print(f"  {word:7s} {len(hits):2d}  {', '.join(hits[:4])}")
    print("\nAdd songs to data/song_list.txt for any word with 0 matches.")


main()
