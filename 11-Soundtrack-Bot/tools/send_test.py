"""Laptop-side test client: send commands to the board and time send -> reply.

Run:  python3 tools/send_test.py            (10 timed tries with "Hi")
      python3 tools/send_test.py "turn left" 3   (command, number of tries)

Needs: pip install paho-mqtt
"""
import sys
import threading
import time

import paho.mqtt.client as mqtt

NAME = "ani"                      # must match python/config.py
BROKER, PORT = "test.mosquitto.org", 8080
TOPIC_CMD = f"ME193/q/{NAME}/cmd"
TOPIC_REPLY = NAME
TOPIC_STATUS = f"ME193/q/{NAME}/status"

command = sys.argv[1] if len(sys.argv) > 1 else "Hi"
tries = int(sys.argv[2]) if len(sys.argv) > 2 else 10

got_reply = threading.Event()
connected = threading.Event()


def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe([(TOPIC_REPLY, 0), (TOPIC_STATUS, 0)])
    connected.set()


def on_message(client, userdata, msg):
    text = msg.payload.decode(errors="replace")
    if msg.topic == TOPIC_REPLY:
        got_reply.set()
        print(f"  reply: {text}")
    else:
        print(f"  status: {text}")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT)
client.loop_start()
if not connected.wait(10):
    sys.exit("Could not connect to the broker.")
time.sleep(1)                      # let the subscriptions reach the broker

times = []
for i in range(1, tries + 1):
    got_reply.clear()
    start = time.time()
    client.publish(TOPIC_CMD, command)
    if got_reply.wait(30):
        ms = (time.time() - start) * 1000
        times.append(ms)
        print(f"try {i}: {ms:.0f} ms")
    else:
        print(f"try {i}: no reply in 30 s")
    time.sleep(11)                 # stay under 6 commands/minute

if times:
    print(f"\naverage over {len(times)} tries: {sum(times) / len(times):.0f} ms")
client.loop_stop()
