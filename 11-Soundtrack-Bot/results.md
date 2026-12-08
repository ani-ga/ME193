# Results log

Paste numbers in as each stage works. This becomes the writeup's results section.

## Stage 0: MQTT round trip
| Try | Send → reply (ms) |
| --- | --- |
| 1 | |
| ... | |
| Average (10 tries) | 766 (command `imu`: a hard-coded command that replies right after reading the IMU, with no scrolling) |

## Stage 1: shake detection
Detected 10 / 10 shakes (threshold 1.2 g from 1 g, 600 ms lockout; counts matched the actual shakes).

## Stage 1b: sensor fusion and stabilizer
| Test | Raw accelerometer | Gyro only | Filtered |
| --- | --- | --- | --- |
| Noise at rest, 10 s (std dev, °) | 0.257 | 14.7 (the gyro integral ran away, so this mostly shows drift) | 0.141 |
| Drift at rest, 60 s (°, last minus first) | +1.30 | -309.30 (about -5.2 °/s uncalibrated gyro bias) | +0.90 |

Step response (stabilizer on, gain 1): the arm tracked its commanded angle (90 - roll) to within 0.5° throughout, error +0.2° at 0.5 s and +0.4° at 2.0 s after the tilt began. The arm moved 34° over the run. Caveats: (1) this error is how well the servo follows the commanded angle, not an independent measurement of the mic's true tilt; (2) the tilt was a slow ramp of about 3 s, not an instant step, so it does not test how fast the servo can catch up; (3) the servo's speed limit is 200 °/s.
alpha used: 0.98 (tried: ___)
Log rate: about 33 Hz over the Bridge (the filter itself runs at 100 Hz in the sketch; each row is timestamped).
Accelerometer std dev in the 60 s run was 0.938° (vs 0.257° in the 10 s run), probably small bumps on the table.
Chart: `results/fusion_chart.png`

## Stage 2: soundtrack and web page
- Search time per command: 0.80 ms average on the laptop, 14 songs (re-measure on the board)
- Click → new lyrics: ___ s (not yet measured; the page prints it under the title)
- Typed command → new lyrics: 1.42 s and 8.00 s in two early runs of a hard-coded command (board search 0.85 ms and 11.96 ms); average over more runs: ___ s. Through the LLM: ___ s
- Commands that found a song: 16 / 20 (no match: "tell me your pitch and roll", "play something about rain", "drive forward 2 meters", the rm -rf injection)

## Stages 3–4: model comparison
| Model (Q4) | RAM used | Load time | Tokens/s | Time per plan | Valid JSON / right plan, no grammar | Right plan, with grammar |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 3.5 0.8B | 1834 MB still available while loaded (before-load figure not recorded) | not measured | not measured | 10.2 s without grammar; with grammar 8.1 s (first prompt), 11.0 s (tuned prompt, longer; 7.6 s excluding a 75.8 s cold first call) | 15/20 valid JSON, 5/20 right plan (no grammar) | 20/20 valid JSON; right plan 5/20 with the first prompt, 9/20 after tuning (see below) |
| Gemma 3 1B | | | | | /10 | /30 |
| Llama 3.2 1B Instruct | | | | | /10 | /30 |

Notes on the Qwen 3.5 0.8B runs (20 commands from `data/test_commands.json`; raw lines in `results/plantest_grammar2.txt`):
- Without the grammar, 15/20 outputs were valid JSON; with it, 20/20 (before: the format failed 5 times, after: never).
- First prompt (5 examples written into the system prompt): 5/20 right. Typical failure: falling back to four `turn` steps for commands it did not understand.
- Tuned prompt (13 examples sent as chat turns, plus rules; none of the examples is a test command, but several share a pattern with one): 9/20 right, valid JSON still 20/20. Average plan time rose from 8.1 s to 11.0 s, mostly because the very first call took 75.8 s (cold model load); the other 19 averaged 7.6 s.
- "Right plan" means the same skills in the same order with the same arguments, text compared ignoring case, and a `reply` counts as right whatever it says. That last rule is generous: command 18 counted as right with the reply "I am here" instead of an honest "I can't move".
- Remaining errors: extra unwanted `reply` steps (commands 8, 9, 10), turns added to `stabilize` (13), dance moves for "shake it off" (16), repeated `turn right` for "drive forward" (17), a double song plan for the multi-step command (19). These are limits of a 0.8B model, not of the grammar.

Chosen model: ___ because ___

## Stage 5: end to end
- 30-command test set: ___ / 30 right
- Assignment example ("write Hi... tell me it is done"): works? ___

| Safety test | What happened |
| --- | --- |
| Command over 200 characters | |
| Injection attempt | |
| "turn 720 degrees" | |
| Burst of 10 clicks | |
| `stop` mid-sweep | |

## Stage 6 (optional): matching by meaning
| Method | Found a song | Good match | Time per query |
| --- | --- | --- | --- |
| Exact words | /20 | /20 | |
| Exact + embeddings | /20 | /20 | |
