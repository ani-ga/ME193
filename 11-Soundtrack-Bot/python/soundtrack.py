"""Soundtrack search: plain Python over a local lyrics file (no LLM, milliseconds).

Matching order (see the plan):
  1. clean the command (lowercase, no punctuation, drop filler words)
  2. longest run of consecutive command words found inside one lyric line ("turn around" beats "turn")
  3. else the song containing the most distinct command words
  4. else the same again after a small synonym map (hi -> hello, ...)
  Ties are broken at random, skipping the last 3 songs shown. No match -> None.
Whole words only, so "hi" never matches "this".
"""
import json
import random
import re
import time
from pathlib import Path

FILLER = {"the", "a", "an", "and", "please", "me", "tell", "when", "you", "your", "done", "then",
          "on", "led", "matrix", "mqtt", "over", "that", "it", "is", "i", "am", "to", "of", "my",
          "say", "write", "type", "show", "display", "play", "something", "about", "let", "know",
          "youre", "yourself", "youll", "im"}
SYNONYMS = {"hi": ["hello", "hey"], "hello": ["hi", "hey"], "go": ["run", "leave"],
            "spin": ["round", "turn"], "around": ["round"], "left": ["right"], "dance": ["move"]}
MAX_LINES_SENT = 200            # the web page ignores songs with more lines than this
LEAD_IN_S = 2                   # start playing this long before the matched line
RECENT_KEEP = 3

HERE = Path(__file__).resolve().parent
SONG_FILES = [HERE / "songs.local.json", HERE.parent / "data" / "songs.local.json"]


def tokens(text):
    """Lowercase words with apostrophes removed (don't -> dont)."""
    return re.findall(r"[a-z]+", text.lower().replace("'", ""))


def clean(command):
    return [w for w in tokens(command) if w not in FILLER]


class Soundtrack:
    def __init__(self):
        self.songs = []
        for path in SONG_FILES:
            if path.exists():
                self.songs = json.loads(path.read_text())
                break
        for song in self.songs:                 # tokenise every line once at startup
            song["_tokens"] = [tokens(line["text"]) for line in song["lines"]]
            song["_vocab"] = set(w for t in song["_tokens"] for w in t)
        self.recent = []

    # ---- finding a song ----
    def find(self, command):
        """Return a song message (dict) for the command, or None."""
        start = time.perf_counter()
        words = clean(command)
        hit = self._phrase(words) or self._count(words)
        if hit is None:
            expanded = list(words)
            for w in words:
                expanded += SYNONYMS.get(w, [])
            hit = self._count(expanded)
        return self._finish(hit, command, start)

    def find_word(self, word):
        """The click-to-hop shortcut: a song containing this exact word."""
        start = time.perf_counter()
        word = "".join(tokens(word)[:1])
        candidates = [s for s in self.songs if word and word in s["_vocab"]]
        hit = (self._pick(candidates), [word]) if candidates else None
        return self._finish(hit, f"word: {word}", start)

    def random_song(self):
        start = time.perf_counter()
        hit = (self._pick(self.songs), []) if self.songs else None
        return self._finish(hit, "(shake)", start)

    def _phrase(self, words):
        for n in range(len(words), 1, -1):
            for i in range(len(words) - n + 1):
                phrase = words[i:i + n]
                found = [s for s in self.songs if self._line_with(s, phrase) is not None]
                if found:
                    return self._pick(found), phrase
        return None

    def _count(self, words):
        words = list(dict.fromkeys(words))      # distinct, in order
        # A song whose whole title is one of the words wins ("hello" -> the song called "Hello").
        titled = [(s, t[0]) for s in self.songs for t in [tokens(s["title"])] if len(t) == 1 and t[0] in words]
        if titled:
            song, word = random.choice([x for x in titled if x[0]["title"] not in self.recent] or titled)
            return song, [word]
        scored = {}
        for song in self.songs:
            present = [w for w in words if w in song["_vocab"]]
            if present:
                scored.setdefault(len(present), []).append((song, present))
        if not scored:
            return None
        best = scored[max(scored)]
        song = self._pick([s for s, _ in best])
        present = next(p for s, p in best if s is song)
        return song, present

    def _pick(self, candidates):
        """Random choice, skipping recently shown songs when possible."""
        fresh = [s for s in candidates if s["title"] not in self.recent] or candidates
        return random.choice(fresh)

    @staticmethod
    def _line_with(song, phrase):
        """Index of the first line containing all of `phrase` as consecutive words, else None."""
        n = len(phrase)
        for index, line in enumerate(song["_tokens"]):
            for i in range(len(line) - n + 1):
                if line[i:i + n] == phrase:
                    return index
        return None

    @staticmethod
    def _line_with_any(song, words):
        for index, line in enumerate(song["_tokens"]):
            if any(w in line for w in words):
                return index
        return 0

    # ---- the message the web page gets ----
    def _finish(self, hit, said, start):
        if hit is None:
            return None
        song, matched = hit
        index = 0
        if matched:
            index = self._line_with(song, matched) if len(matched) > 1 else None
            if index is None:
                index = self._line_with_any(song, matched)
        line_time = song["lines"][index]["t"]
        start_s = max(0, line_time - LEAD_IN_S) if line_time is not None else 0
        self.recent = (self.recent + [song["title"]])[-RECENT_KEEP:]
        return {
            "said": said,
            "title": song["title"],
            "artist": song["artist"],
            "youtube": song["youtube"],
            "start": round(start_s, 1),
            "offset": song["offset"],
            "bpm": song["bpm"],
            "lyrics": [[l["t"], l["text"]] for l in song["lines"][:MAX_LINES_SENT]],
            "matched": matched,
            "search_ms": round((time.perf_counter() - start) * 1000, 2),
        }
