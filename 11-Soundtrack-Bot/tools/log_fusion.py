"""Laptop side of the sensor-fusion tests: records the board's log rows to a CSV and, when
the run finishes, prints noise / drift numbers and saves the raw / gyro-only / filtered chart.

Run (leave it running), then send the board:   log 10      (or: log 60)
   python3 tools/log_fusion.py noise10        -> results/noise10.csv, results/noise10.png

Needs: pip install paho-mqtt matplotlib
"""
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paho.mqtt.client as mqtt

NAME = "ani"                      # must match python/config.py
TOPIC_LOG = f"ME193/q/{NAME}/log"
K = 1.0                           # stabilizer gain used on the board (config.STAB_GAIN)

label = sys.argv[1] if len(sys.argv) > 1 else "run"
out_dir = Path(__file__).resolve().parent.parent / "results"
out_dir.mkdir(exist_ok=True)
rows = []


def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe(TOPIC_LOG)
    print(f"Listening on {TOPIC_LOG}. Now send the board:  log 10   (seconds)")


def on_message(client, userdata, msg):
    text = msg.payload.decode(errors="replace")
    if text == "done":
        client.disconnect()
        return
    try:
        rows.extend(json.loads(text))
    except ValueError:
        pass


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
client.on_connect = on_connect
client.on_message = on_message
client.connect("test.mosquitto.org", 8080)
client.loop_forever()

if not rows:
    sys.exit("No data received.")

csv_path = out_dir / f"{label}.csv"
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t_s", "roll_accel_deg", "roll_gyro_only_deg", "roll_filtered_deg", "arm_deg"])
    w.writerows(rows)

t = [r[0] for r in rows]
acc, gyro, filt, arm = ([r[i] for r in rows] for i in (1, 2, 3, 4))
n = len(rows)
print(f"\n{n} samples over {t[-1]:.1f} s ({n / t[-1]:.0f} Hz)")
for name, series in (("accelerometer", acc), ("gyro only", gyro), ("filtered", filt)):
    print(f"{name:14s} std dev {statistics.pstdev(series):.3f} deg   drift (last - first) {series[-1] - series[0]:+.2f} deg")

# Step response: with arm = 90 - K*roll, the mic is level when (90 - arm)/K equals the roll.
# Time is counted from when the tilt starts (first sample 5 deg away from the starting angle).
residual = [f - (90 - a) / K for f, a in zip(filt, arm)]
onset = next((i for i in range(n) if abs(filt[i] - filt[0]) > 5), 0)
print(f"tilt starts at {t[onset]:.2f} s; arm moved {max(arm) - min(arm):.0f} deg during the run")
if max(arm) - min(arm) < 3:
    print("WARNING: the arm never moved. Is the stabilizer on ('stab on')? This is not a valid step response.")
for after in (0.5, 2.0):
    near = min(range(n), key=lambda i: abs(t[i] - (t[onset] + after)))
    print(f"mic angle error {after} s after the tilt starts: {residual[near]:+.1f} deg")

plt.figure(figsize=(9, 4.5))
plt.plot(t, acc, label="accelerometer only", alpha=0.6, lw=0.8)
# The gyro integral has been running since the filter started, so shift it to begin where the
# accelerometer does (drift above is still measured from the raw values).
gyro_plot = [g - gyro[0] + acc[0] for g in gyro]
plt.plot(t, gyro_plot, label="gyro only", alpha=0.8)
plt.plot(t, filt, label="filtered", lw=1.6)
plt.xlabel("time (s)")
plt.ylabel("roll (degrees)")
plt.title("Roll: accelerometer vs. gyro vs. complementary filter")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / f"{label}.png", dpi=150)
print(f"Saved {csv_path} and {out_dir / (label + '.png')}")
