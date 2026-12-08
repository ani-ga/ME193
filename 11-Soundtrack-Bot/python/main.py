"""Soundtrack Bot, Stages 0-5: commands over MQTT -> (a few hard-coded ones) or the on-device LLM plan -> skills on the
board -> a soundtrack for every command.

The sketch (../sketch/sketch.ino) only draws frames; this file decides what to draw.
"""
import json
import queue
import threading
import time
import traceback
from pathlib import Path

from arduino.app_utils import App, Bridge, Logger

from config import LOG_CHUNK_ROWS, MAX_QUEUE, SCROLL_STEP_S, STAB_GAIN, TOPIC_LOG, TOPIC_REPLY, TOPIC_SONG
from arm import Arm
from guard import Guard
from llm_probe import run_probe
from planner import ask, parse
from skills import plans_match, validate_step
from matrix_text import blank_frame, scroll_frames
from mqtt_link import MqttLink
from soundtrack import Soundtrack
from status import Status

logger = Logger("SoundtrackBot")

commands = queue.Queue()
stop_flag = threading.Event()      # set by "stop"; checked between scroll frames
guard = Guard()
arm = Arm(lambda name, *args: bridge(name, *args), stop_flag)
last_shakes = 0
soundtrack = Soundtrack()
CONTROL_WORDS = {"zero", "stab", "gain", "alpha", "log", "imu", "llmprobe", "plantest"}   # these get no soundtrack


def bridge(name, *args):
    """Call a sketch function; log (don't crash) if the MCU doesn't answer."""
    try:
        return Bridge.call(name, *args)
    except Exception as e:
        logger.error(f"Bridge call {name} failed: {e}")
        return None


def on_command(text):
    """Runs on the MQTT thread for every message. Must be quick."""
    lowered = text.lower()
    if lowered == "stop":                           # always works, skips the queue
        stop_flag.set()
        bridge("arm_target", 90)
        while not commands.empty():
            commands.get_nowait()
        link.publish(TOPIC_REPLY, "stopped")
        return
    if lowered == "status":
        status.publish()
        return
    reason = guard.check(text)
    if reason is None and commands.qsize() >= MAX_QUEUE:
        reason = "busy: queue is full"
    if reason:
        link.publish(TOPIC_REPLY, reason)
        return
    commands.put(text)


def show_text(text):
    """Scroll `text` across the matrix; abort quickly if stop is pressed."""
    for frame in scroll_frames(text):
        if stop_flag.is_set():
            break
        bridge("draw", frame)
        time.sleep(SCROLL_STEP_S)
    bridge("draw", blank_frame())


def angles():
    """Pitch, roll, yaw in degrees from the sketch (tenths of a degree over the Bridge)."""
    values = [bridge(n) for n in ("read_pitch10", "read_roll10", "read_yaw10")]
    return [(v or 0) / 10 for v in values]


def check_shake():
    global last_shakes
    count = bridge("shake_count")
    if count is not None and count > last_shakes:
        last_shakes = count
        link.publish(TOPIC_REPLY, f"shake #{count}")
        logger.info(f"Shake detected (total {count})")
        if commands.empty():
            commands.put("(shake)")           # a random song, played through the normal queue


def log_fusion(seconds):
    """Poll the three roll angles and the arm for `seconds`, sending rows to the laptop in chunks
    (tools/log_fusion.py writes them to a CSV). Columns: t, accel, gyro-only, filtered, arm."""
    rows, t0 = [], time.time()
    while time.time() - t0 < seconds and not stop_flag.is_set():
        acc, gyro, filt, armdeg = (bridge(n) for n in
                                   ("read_rollacc10", "read_rollgyro10", "read_roll10", "arm_angle"))
        if None in (acc, gyro, filt, armdeg):
            continue
        rows.append([round(time.time() - t0, 3), acc / 10, gyro / 10, filt / 10, armdeg])
        if len(rows) == LOG_CHUNK_ROWS:
            link.publish(TOPIC_LOG, json.dumps(rows))
            rows = []
    if rows:
        link.publish(TOPIC_LOG, json.dumps(rows))
    link.publish(TOPIC_LOG, "done")


def set_stabilizer(mode):
    """The stabilize skill. Returns a short result string."""
    bridge("stab_gain10", int(STAB_GAIN * 10))
    bridge("stab_on", 1 if mode == "on" else 0)
    if mode == "off":
        arm.goto(90)
    return f"stabilizer {mode}, roll {angles()[1]:.1f}, arm {bridge('arm_angle')}"


def imu_text(field):
    pitch, roll, yaw = angles()
    return {"pitch": f"{pitch:.1f}", "roll": f"{roll:.1f}", "yaw": f"{yaw:.1f}"}.get(
        field, f"pitch {pitch:.1f}, roll {roll:.1f}, yaw {yaw:.1f}")


def run_move(action):
    """Named arm moves pause the stabilizer, then let it resume."""
    bridge("stab_pause", 1)
    try:
        action()
    finally:
        bridge("stab_pause", 0)


def run_stage1_command(text):
    """Hard-coded commands (arm moves, IMU, stabilizer, tests). Returns True if it handled the
    command; anything else goes to the LLM planner."""
    parts = text.lower().split()
    word = parts[0] if parts else ""
    arg = parts[1] if len(parts) > 1 else ""
    if word in ("left", "right", "center", "around") and len(parts) == 1:
        status.set(current_step="turn")
        run_move(lambda: arm.turn(word))
    elif word == "present" and len(parts) == 1:
        status.set(current_step="present")
        run_move(arm.present)
    elif word == "bob" and len(parts) == 1:
        status.set(current_step="bob")
        run_move(lambda: arm.bob(100, 8))
    elif word == "imu" and len(parts) == 1:
        link.publish(TOPIC_REPLY, imu_text("all"))
    elif word == "zero" and len(parts) == 1:           # hold the board level first
        bridge("zero_roll")
        time.sleep(1.3)                               # the sketch averages the gyro for 1 s
        link.publish(TOPIC_REPLY, f"zeroed: roll now {angles()[1]:.1f}")
    elif word == "stab" and arg in ("on", "off"):
        link.publish(TOPIC_REPLY, set_stabilizer(arg))
    elif word == "gain" and _number(arg) is not None:  # e.g. "gain -1" if the mic leans the wrong way
        bridge("stab_gain10", int(_number(arg) * 10))
    elif word == "alpha" and _number(arg) is not None and 0 <= _number(arg) <= 1:
        bridge("set_alpha1000", int(_number(arg) * 1000))
    elif word == "llmprobe" and len(parts) == 1:       # what does the LLM brick run?
        run_probe(say)
    elif word == "plantest" and arg in ("grammar", "nogrammar"):
        run_plantest(arg == "grammar")
    elif word == "log" and _number(arg) is not None and 1 <= _number(arg) <= 120:
        status.set(current_step="log")
        log_fusion(_number(arg))
    else:
        return False
    return True


def say(line):
    """Report a line to the log and to the reply topic."""
    logger.info(line)
    link.publish(TOPIC_REPLY, line[:300])


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def run_plan(steps):
    """Run a checked plan one step at a time. Invalid steps are skipped and reported.
    Returns the word from a `song` step, if any."""
    result, song_word = "", None
    for step in steps:
        if stop_flag.is_set():
            break
        reason = validate_step(step)
        if reason:
            link.publish(TOPIC_REPLY, f"skipped a step: {reason}")
            continue
        skill = step["skill"]
        status.set(state="running", current_step=skill)
        if skill == "show_text":
            show_text(step["text"])
        elif skill == "turn":
            run_move(lambda: arm.turn(step["dir"]))
            result = f"{bridge('arm_angle')} degrees"
        elif skill == "stabilize":
            result = set_stabilizer(step["mode"])
        elif skill == "read_imu":
            result = imu_text(step["field"])
        elif skill == "song":
            song_word = step["word"]
        elif skill == "wait":
            end = time.time() + step["seconds"]
            while time.time() < end and not stop_flag.is_set():
                time.sleep(0.1)
        elif skill == "reply":
            link.publish(TOPIC_REPLY, step["text"].replace("{result}", result)[:120])
    return song_word


def run_llm_plan(text):
    """command -> LLM (with grammar) -> checked plan -> run. Returns the song word, if the plan has one."""
    status.set(state="thinking", current_step="planning")
    try:
        raw, seconds = ask(text, use_grammar=True)
    except Exception as e:
        link.publish(TOPIC_REPLY, f"LLM unavailable: {e!r}"[:200])
        return None
    logger.info(f"Plan in {seconds:.1f} s: {raw}")
    steps = parse(raw)
    if steps is None:
        link.publish(TOPIC_REPLY, "I could not make a plan for that")
        return None
    return run_plan(steps)


def run_plantest(use_grammar):
    """Stage 3/4: score the model on every command in test_commands.json (no hardware moves)."""
    path = next(p for p in (Path(__file__).parent / "test_commands.json",
                            Path(__file__).parent.parent / "data" / "test_commands.json") if p.exists())
    tests = json.loads(path.read_text())
    mode = "grammar" if use_grammar else "nogrammar"
    say(f"plantest {mode}: {len(tests)} commands, memory available {_mem_available_mb()} MB")
    valid = right = 0
    times = []
    for i, test in enumerate(tests, 1):
        if stop_flag.is_set():
            say("plantest stopped")
            return
        try:
            raw, seconds = ask(test["command"], use_grammar)
        except Exception as e:
            say(f"{i}: LLM error {e!r}")
            continue
        times.append(seconds)
        steps = parse(raw)
        ok_json = steps is not None
        ok_plan = ok_json and plans_match(test["expected"], steps)
        valid += ok_json
        right += ok_plan
        say(f"{i}: {seconds:.1f}s json={'Y' if ok_json else 'N'} right={'Y' if ok_plan else 'N'} | {raw[:140]}")
    avg = sum(times) / len(times) if times else 0
    say(f"plantest {mode} DONE: valid JSON {valid}/{len(tests)}, right plan {right}/{len(tests)}, "
        f"average {avg:.1f} s per plan, memory available {_mem_available_mb()} MB")


def _mem_available_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def reveal(song):
    """Publish the song for the web page first (fast), then the board's show: title on the
    matrix, the mic leans out, then it bobs to the tempo."""
    link.publish(TOPIC_SONG, json.dumps(song))
    logger.info(f"Song: {song['title']} (searched in {song['search_ms']} ms, matched {song['matched']})")
    status.set(song=f"{song['title']} - {song['artist']}", current_step="showing song")
    if stop_flag.is_set():
        return
    show_text(song["title"])
    run_move(arm.present)
    run_move(lambda: arm.bob(song["bpm"], 8))


def run_soundtrack(text, said=None):
    """Every command gets a soundtrack, with no LLM. `word: <w>` and shake are the shortcuts."""
    lowered = text.lower()
    if lowered.startswith("word:"):
        song = soundtrack.find_word(text[5:])
    elif lowered == "(shake)":
        song = soundtrack.random_song()
    else:
        song = soundtrack.find(text)
        if song:
            song["said"] = (said or text)[:60]
    if song is None:
        status.set(current_step="no song")
        show_text("NO SONG")
        link.publish(TOPIC_REPLY, "no song found")
    else:
        reveal(song)


def loop():
    """One pass of the main loop. Any error is printed in full and the app keeps running."""
    try:
        run_once()
    except Exception:
        logger.error("Error in main loop:\n" + traceback.format_exc())
        link.publish(TOPIC_REPLY, "error: " + traceback.format_exc()[-300:])
        stop_flag.clear()
        status.set(state="error", current_step=None)
        time.sleep(1)


def run_once():
    check_shake()
    try:
        text = commands.get(timeout=0.2)
    except queue.Empty:
        return
    stop_flag.clear()
    status.set(state="running", last_command=text)
    first = text.lower().split()[0]
    planned = False
    if first.rstrip(":") == "word" or text == "(shake)":
        run_soundtrack(text)                      # shortcut: no plan, straight to the song
    else:
        song_word = None
        planned = not run_stage1_command(text)
        if planned:
            song_word = run_llm_plan(text)
        if first not in CONTROL_WORDS and not stop_flag.is_set():
            run_soundtrack(song_word or text, said=text)
    if not planned and not stop_flag.is_set():     # planned commands reply only if the plan says so
        link.publish(TOPIC_REPLY, "I am done")
    status.set(state="idle", current_step=None)


link = MqttLink(on_command)
status = Status(link)
link.start()
status.publish()
App.run(user_loop=loop)
