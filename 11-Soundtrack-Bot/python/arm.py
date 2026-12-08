"""Named mic-arm moves (see the plan's position table). The sketch clamps and speed-limits
every angle itself; the checks here just keep the code honest."""
import time

REST, LEFT, RIGHT = 90, 30, 150
SWEEP_LOW, SWEEP_HIGH = 20, 160
PRESENT = 60
BOB_SWING = 8
ARRIVE_TOLERANCE = 3        # degrees
ARRIVE_TIMEOUT_S = 3.0


class Arm:
    def __init__(self, bridge, stop_flag):
        self.bridge = bridge            # function(name, *args)
        self.stop = stop_flag           # threading.Event

    def goto(self, angle):
        """Command an angle and wait until the arm gets there (or stop / timeout)."""
        self.bridge("arm_target", int(angle))
        deadline = time.time() + ARRIVE_TIMEOUT_S
        while time.time() < deadline and not self.stop.is_set():
            now = self.bridge("arm_angle")
            if now is not None and abs(now - angle) <= ARRIVE_TOLERANCE:
                return
            time.sleep(0.02)

    def turn(self, direction):
        if direction == "left":
            self.goto(LEFT)
        elif direction == "right":
            self.goto(RIGHT)
        elif direction == "center":
            self.goto(REST)
        elif direction == "around":      # a servo only moves 180 deg: sweep and come back
            for a in (SWEEP_LOW, SWEEP_HIGH, REST):
                if self.stop.is_set():
                    break
                self.goto(a)

    def present(self, hold_s=2.0):
        self.goto(PRESENT)
        self._wait(hold_s)
        self.goto(REST)

    def bob(self, bpm, beats):
        """Rock the arm 90 +- 8 deg, one swing per beat."""
        beat = 60.0 / bpm
        for i in range(beats):
            if self.stop.is_set():
                break
            self.bridge("arm_target", REST + (BOB_SWING if i % 2 == 0 else -BOB_SWING))
            self._wait(beat)
        self.goto(REST)

    def _wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end and not self.stop.is_set():
            time.sleep(0.02)
