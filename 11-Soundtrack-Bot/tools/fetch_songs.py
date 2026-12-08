"""Fetch timestamped lyrics from LRCLIB (free, no key) for every song in data/song_list.txt.

Run on the laptop during setup:   python3 tools/fetch_songs.py
Writes one editable file per song to data/songs/. Existing files are kept (so your hand-edited
offset/bpm survive); pass --force to overwrite. Lyrics stay out of git (see .gitignore).
"""
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST_FILE = ROOT / "data" / "song_list.txt"
OUT_DIR = ROOT / "data" / "songs"
FORCE = "--force" in sys.argv


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def fetch(artist, title):
    query = urllib.parse.urlencode({"track_name": title, "artist_name": artist})
    request = urllib.request.Request(f"https://lrclib.net/api/get?{query}",
                                     headers={"User-Agent": "ME193-soundtrack-bot-class-project"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for raw in LIST_FILE.read_text().splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) != 3:
            print(f"Skipping malformed line: {raw}")
            continue
        artist, title, video = parts
        path = OUT_DIR / f"{slug(artist)}-{slug(title)}.txt"
        if path.exists() and not FORCE:
            print(f"have  {artist} - {title}")
            continue
        try:
            data = fetch(artist, title)
        except Exception as e:                      # network trouble: report and keep going
            print(f"ERROR {artist} - {title}: {e}")
            missing.append(f"{artist} - {title}")
            continue
        lyrics = (data or {}).get("syncedLyrics") or (data or {}).get("plainLyrics")
        if not lyrics:
            print(f"MISS  {artist} - {title}")
            missing.append(f"{artist} - {title}")
            continue
        header = f"title: {title}\nartist: {artist}\nyoutube: {video}\noffset: 0\nbpm: 100\n\n"
        path.write_text(header + lyrics.strip() + "\n")
        print(f"saved {artist} - {title} ({'synced' if (data or {}).get('syncedLyrics') else 'plain'})")
    if missing:
        print("\nCould not find lyrics for:")
        for name in missing:
            print("  " + name)


main()
