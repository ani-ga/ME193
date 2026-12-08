"""MQTT over websockets to the public broker (paho-mqtt 2.x)."""
import paho.mqtt.client as mqtt

from config import BROKER, PORT, TOPIC_CMD


class MqttLink:
    def __init__(self, on_command):
        """`on_command(text)` is called for every fresh (non-retained) message on the cmd topic."""
        self.on_command = on_command
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def start(self):
        self.client.connect(BROKER, PORT)
        self.client.loop_start()          # network traffic on a background thread

    def publish(self, topic, payload):
        self.client.publish(topic, payload)

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        client.subscribe(TOPIC_CMD)       # re-subscribes after every reconnect
        print(f"Connected to {BROKER}:{PORT}, listening on {TOPIC_CMD}")

    def _on_message(self, client, userdata, msg):
        if msg.retain:
            return                        # ignore retained messages (safety rule)
        try:
            text = msg.payload.decode().strip()
        except UnicodeDecodeError:
            return
        if text:
            self.on_command(text)
