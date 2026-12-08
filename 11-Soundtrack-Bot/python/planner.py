"""Turns a command into a plan with the on-device LLM (llama.cpp server behind the App Lab brick).

The grammar (grammar.gbnf) forces the answer into JSON with at most 4 steps from the 7 skills.
`ask(command, use_grammar=False)` exists only so Stage 3 can measure the model WITHOUT the grammar.
"""
import json
import time
import urllib.request
from pathlib import Path

from config import LLM_MAX_TOKENS, LLM_MODEL, LLM_TIMEOUT_S, LLM_URL
from skills import check_plan

HERE = Path(__file__).resolve().parent
GRAMMAR = next((p.read_text() for p in (HERE / "grammar.gbnf", HERE.parent / "data" / "grammar.gbnf") if p.exists()), "")

SYSTEM_PROMPT = """You control a small robot. Answer ONLY with a JSON plan: {"steps":[...]} with 1 to 4 steps.
Skills: show_text(text) writes on the LED matrix; turn(dir: left/right/around/center) moves the mic arm;
stabilize(mode: on/off); read_imu(field: pitch/roll/yaw/all); song(word) picks a song about one word;
wait(seconds 1-9); reply(text) sends an MQTT message ({result} = the previous step's result).
Add reply only if asked to be told something. If the robot cannot do it, reply that you can't.
Examples:
write GO on the matrix then say you are finished -> {"steps":[{"skill":"show_text","text":"GO"},{"skill":"reply","text":"I am done"}]}
face right -> {"steps":[{"skill":"turn","dir":"right"}]}
what is your pitch -> {"steps":[{"skill":"read_imu","field":"pitch"},{"skill":"reply","text":"pitch is {result}"}]}
put the stabilizer on, then wait 5 seconds -> {"steps":[{"skill":"stabilize","mode":"on"},{"skill":"wait","seconds":5}]}
fly to the moon -> {"steps":[{"skill":"reply","text":"I can't fly, but here's your soundtrack"}]}"""


def ask(command, use_grammar=True):
    """Return (raw model text, seconds). Raises on network errors."""
    body = {
        "model": LLM_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": command}],
        "max_tokens": LLM_MAX_TOKENS,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},     # skip any "thinking" text: slow and not JSON
    }
    if use_grammar and GRAMMAR:
        body["grammar"] = GRAMMAR
    request = urllib.request.Request(LLM_URL.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    start = time.time()
    with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_S) as response:
        text = json.load(response)["choices"][0]["message"]["content"]
    return text, time.time() - start


def parse(text):
    """Strict: the raw text must itself be JSON with a good outline. Returns the steps or None."""
    try:
        return check_plan(json.loads(text.strip()))
    except (ValueError, TypeError):
        return None
