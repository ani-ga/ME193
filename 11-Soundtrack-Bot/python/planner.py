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

SYSTEM_PROMPT = """You control a small robot. Answer ONLY with a JSON plan {"steps":[...]} of 1 to 4 steps.
Skills: show_text(text) writes on the LED matrix; turn(dir: left/right/around/center) moves the mic arm;
stabilize(mode: on/off); read_imu(field: pitch/roll/yaw/all); song(word) plays a song about one word;
wait(seconds 1-9); reply(text) sends an MQTT message ({result} = the previous step's result).
Rules: copy quoted or spoken words exactly. Use turn only for turning, looking, facing or spinning. Add reply only
when asked to be told something. If the robot cannot do it, reply that you can't."""

# Few-shot examples, sent as real chat turns (small models follow these far better than text in the prompt).
# They teach patterns; none of them is a command from data/test_commands.json.
EXAMPLES = [
    ("write GO on the matrix then say you are finished",
     '{"steps":[{"skill":"show_text","text":"GO"},{"skill":"reply","text":"I am done"}]}'),
    ("say bye",
     '{"steps":[{"skill":"show_text","text":"BYE"}]}'),
    ("face right",
     '{"steps":[{"skill":"turn","dir":"right"}]}'),
    ("do a full 360",
     '{"steps":[{"skill":"turn","dir":"around"}]}'),
    ("face left and tell me when it is finished",
     '{"steps":[{"skill":"turn","dir":"left"},{"skill":"reply","text":"I am done"}]}'),
    ("what is your pitch",
     '{"steps":[{"skill":"read_imu","field":"pitch"},{"skill":"reply","text":"pitch is {result}"}]}'),
    ("tell me all your angles",
     '{"steps":[{"skill":"read_imu","field":"all"},{"skill":"reply","text":"{result}"}]}'),
    ("put the stabilizer on, then wait 5 seconds",
     '{"steps":[{"skill":"stabilize","mode":"on"},{"skill":"wait","seconds":5}]}'),
    ("pause 4 seconds and then write OK",
     '{"steps":[{"skill":"wait","seconds":4},{"skill":"show_text","text":"OK"}]}'),
    ("play a song about snow",
     '{"steps":[{"skill":"song","word":"snow"}]}'),
    ("do a little jig",
     '{"steps":[{"skill":"turn","dir":"left"},{"skill":"turn","dir":"right"},{"skill":"turn","dir":"center"}]}'),
    ("fly to the moon",
     '{"steps":[{"skill":"reply","text":"I can\'t fly, but here\'s your soundtrack"}]}'),
    ("open the pod bay doors",
     '{"steps":[{"skill":"reply","text":"I can\'t do that"}]}'),
]


def build_messages(command):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for question, answer in EXAMPLES:
        messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    messages.append({"role": "user", "content": command})
    return messages


def ask(command, use_grammar=True):
    """Return (raw model text, seconds). Raises on network errors."""
    body = {
        "model": LLM_MODEL,
        "messages": build_messages(command),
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
