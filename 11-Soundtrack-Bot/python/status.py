"""Publishes the board's state as JSON on every change, plus a heartbeat every few seconds."""
import json
import threading
import time

from config import HEARTBEAT_S, TOPIC_STATUS


class Status:
    def __init__(self, link):
        self.link = link
        self.start = time.time()
        self.state = {"alive": True, "state": "idle", "current_step": None,
                      "last_command": None, "song": None}
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def set(self, **changes):
        self.state.update(changes)
        self.publish()

    def publish(self):
        self.state["uptime_s"] = int(time.time() - self.start)
        self.link.publish(TOPIC_STATUS, json.dumps(self.state))

    def _heartbeat(self):
        while True:
            time.sleep(HEARTBEAT_S)
            self.publish()
