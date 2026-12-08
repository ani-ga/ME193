"""Input limits. Every MQTT message is untrusted (public broker)."""
import time
from collections import deque

from config import MAX_COMMAND_CHARS, MAX_COMMANDS_PER_MIN


class Guard:
    def __init__(self):
        self._times = deque()          # when recent commands were accepted

    def check(self, text):
        """Return None if the command is OK, otherwise a short reason to reply with."""
        if len(text) > MAX_COMMAND_CHARS:
            return f"too long (max {MAX_COMMAND_CHARS} characters)"
        now = time.time()
        while self._times and now - self._times[0] > 60:
            self._times.popleft()
        if len(self._times) >= MAX_COMMANDS_PER_MIN:
            return "busy: too many commands this minute"
        self._times.append(now)
        return None
