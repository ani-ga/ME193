# Soundtrack Bot (ME193 final project)

An Arduino UNO Q robot that takes commands over MQTT, plans them with a small on-device LLM, runs them
on its hardware, and gives every command a "soundtrack": a song whose lyrics match the command, shown on a
web page. A mic arm on a servo carries out moves, stays level with an IMU stabilizer, and leans out and
bobs to the beat when a song is shown.

Constraints: the LLM runs **on the board** (llama.cpp behind App Lab's LLM brick, `Qwen3.5-0.8B-Q4_0`, grammar-constrained
JSON plans), the board talks to the outside only through MQTT, and every MQTT message is treated as untrusted.

## What it does

1. A command arrives on `ME193/q/<name>/cmd`, for example `turn left and say hi, then tell me when you're done`.
2. The planner turns it into at most 4 steps from 7 skills (`show_text`, `turn`, `stabilize`, `read_imu`, `song`, `wait`, `reply`),
   forced into valid JSON by `python/grammar.gbnf`. `skills.py` re-checks every argument before anything runs.
3. The board runs the steps (matrix text, mic arm, IMU reads, replies on topic `<name>`).
4. A plain-Python search (no LLM) finds a song whose lyrics contain the command's words and publishes it on
   `ME193/q/<name>/song`. The matrix scrolls the title, the arm leans out and bobs at the tempo.
5. `web/index.html` plays the song from the matched line and highlights the lyrics. Clicking a lyric word
   sends `word: <w>` and hops to another song with that word (no LLM).

Shortcuts that skip the LLM: `stop` (always works), `status`, `word: <w>`. Shaking the board picks a random song.
Test words: `left`, `right`, `center`, `around`, `present`, `bob`, `imu`, `zero`, `stab on|off`, `gain <k>`, `alpha <a>`,
`log <seconds>`, `llmprobe`, `plantest grammar|nogrammar`.

## Safety (enforced in code, not in the prompt)

- The model can only produce the 7 skills; there is no shell, file or network skill.
- Python re-validates every step (`python/skills.py`); invalid steps are skipped and reported.
- Commands over 200 characters are rejected, retained messages are ignored, at most 6 commands per minute and 3 queued.
- The sketch clamps the servo to 20-160 degrees and limits its speed whatever Python sends.

## Hardware

| Part | Connection |
| --- | --- |
| Arduino UNO Q (4 GB) | USB-C |
| MPU-6050 IMU | VCC to 3.3V, GND, SDA, SCL (address 0x68, AD0 low) |
| Hobby servo (mic arm) | signal D9, red 5V, brown GND, with a 470 uF capacitor across 5V and GND |
| 3D-printed mic and stand | on the servo horn |

A hobby servo only moves 180 degrees, so "turn around" is a sweep and back. The MPU-6050 has no magnetometer, so yaw drifts.

## Setup

1. **Laptop:** `pip install paho-mqtt matplotlib`.
2. **App Lab:** create an app, add the **LLM** brick, pick **Qwen 3.5 0.8B** and let it download, and add the **Servo** library to the sketch.
   Copy `sketch/sketch.ino`, everything in `python/` and `app.yaml`.
3. **Name:** set `NAME` (your lowercase first name) in `python/config.py`, `web/index.html`, `tools/send_test.py`, `tools/listen.py` and `tools/log_fusion.py`.
4. **Lyrics library (kept out of git):**
   ```bash
   # put "Artist | Title | youtubeID" lines in data/song_list.txt (see the comments in that file)
   python3 tools/fetch_songs.py      # timestamped lyrics from LRCLIB
   python3 tools/build_songs.py      # writes data/songs.local.json and python/songs.local.json, prints coverage
   python3 tools/test_search.py      # how many test commands find a song
   ```
   Copy `python/songs.local.json` into the app's `python/` folder. Review each song for lyric timing and set `offset:` in its file if needed.
5. **Web page:** `cd web && python3 -m http.server 8000`, open `http://localhost:8000`, click Start once.
   Serve it; do not open the file directly (YouTube embeds fail from disk).
6. **Send a command:** `python3 tools/send_test.py "turn left and say hi" 1`; watch replies with `python3 tools/listen.py`.
7. **Level the stabilizer:** hold the board level and still, send `zero`, then `stab on`.

## Tools

| File | Use |
| --- | --- |
| `tools/send_test.py` | send a command and time send to reply |
| `tools/listen.py` | print replies and status |
| `tools/log_fusion.py` | record `log <s>` data to `results/` and plot raw / gyro-only / filtered roll |
| `tools/fetch_songs.py`, `build_songs.py`, `test_search.py` | build and check the lyrics library |

## Results

See [results.md](results.md). Raw sensor-fusion data and charts are in `results/`.

## Limitations

Seconds per plan on a 0.8B model; a hand-built lyrics library with exact-word matching; lyric timing from a clock can drift by a second
or two (the YouTube API player did not start on the development setup, so the page uses a plain embed); some videos block embedding;
a 180-degree servo cannot truly turn around; yaw drifts; the broker is public; the page needs a laptop and internet.
