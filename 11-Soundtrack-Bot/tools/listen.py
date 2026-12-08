"""Print everything the board publishes to the reply topic and the status topic.
Run:  python3 tools/listen.py        (Ctrl+C to stop)"""
import time

import paho.mqtt.client as mqtt

NAME = "ani"                       # must match python/config.py


def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe([(NAME, 0), (f"ME193/q/{NAME}/status", 0)])
    print(f"Listening on '{NAME}' and the status topic. Start the app in App Lab.")


def on_message(client, userdata, msg):
    print(f"[{msg.topic}] {msg.payload.decode(errors='replace')}\n")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
client.on_connect = on_connect
client.on_message = on_message
client.connect("test.mosquitto.org", 8080)
client.loop_start()
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass
