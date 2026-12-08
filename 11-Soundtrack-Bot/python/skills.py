"""Safety checks and scoring for plans. Pure Python (no hardware), so it can be tested on a laptop.

The grammar already limits what the model can write, but every argument is checked again here
before anything runs: the plan comes from a model, and the plan is only as safe as this file.
"""
import re

TEXT_OK = re.compile(r"^[a-zA-Z0-9 .,!?'{}:-]{1,40}$")
WORD_OK = re.compile(r"^[a-zA-Z]{1,15}$")
MAX_STEPS = 4
# skill name -> (argument name, allowed values or None for free text/word/seconds)
ARGS = {
    "show_text": ("text", None),
    "turn": ("dir", {"left", "right", "around", "center"}),
    "stabilize": ("mode", {"on", "off"}),
    "read_imu": ("field", {"pitch", "roll", "yaw", "all"}),
    "song": ("word", None),
    "wait": ("seconds", None),
    "reply": ("text", None),
}


def validate_step(step):
    """Return None if the step is safe to run, otherwise a short reason."""
    if not isinstance(step, dict) or step.get("skill") not in ARGS:
        return "unknown skill"
    name, allowed = ARGS[step["skill"]]
    if set(step) != {"skill", name}:
        return "wrong arguments"
    value = step[name]
    skill = step["skill"]
    if allowed is not None:
        return None if isinstance(value, str) and value in allowed else f"bad {name}"
    if skill in ("show_text", "reply"):
        return None if isinstance(value, str) and TEXT_OK.match(value) else "bad text"
    if skill == "song":
        return None if isinstance(value, str) and WORD_OK.match(value) else "bad word"
    if skill == "wait":
        return None if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 9 else "bad seconds"
    return "unknown skill"


def check_plan(plan):
    """Return the list of steps if `plan` has the right outline, else None."""
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        return None
    steps = plan["steps"]
    return steps if 1 <= len(steps) <= MAX_STEPS else None


def plans_match(expected, got):
    """Right plan? Same skills in the same order, same arguments. Text is compared ignoring
    case, and a reply only has to be a reply (its wording is free)."""
    if len(expected) != len(got):
        return False
    for want, have in zip(expected, got):
        if want.get("skill") != have.get("skill"):
            return False
        if want["skill"] == "reply":
            continue
        for key in want:
            if key == "skill":
                continue
            a, b = want[key], have.get(key)
            if isinstance(a, str) and isinstance(b, str):
                if a.strip().lower() != b.strip().lower():
                    return False
            elif a != b:
                return False
    return True
