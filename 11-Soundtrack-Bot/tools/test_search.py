"""Run the soundtrack search on the laptop (no board needed) over the commands in
data/test_commands.json, for the "commands that found a song" number in results.md.

Run:  python3 tools/test_search.py        (after tools/build_songs.py)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from soundtrack import Soundtrack          # noqa: E402

bot = Soundtrack()
if not bot.songs:
    sys.exit("No songs loaded. Run tools/fetch_songs.py and tools/build_songs.py first.")

commands = [c["command"] for c in json.loads((ROOT / "data" / "test_commands.json").read_text())]
found, times = 0, []
for command in commands:
    result = bot.find(command)
    if result:
        found += 1
        times.append(result["search_ms"])
        print(f"OK    {command[:55]:55s} -> {result['title']} (matched {result['matched']})")
    else:
        print(f"NONE  {command[:55]:55s}")
print(f"\n{found} / {len(commands)} commands found a song")
if times:
    print(f"average search time {sum(times) / len(times):.2f} ms over {len(times)} searches ({len(bot.songs)} songs)")
