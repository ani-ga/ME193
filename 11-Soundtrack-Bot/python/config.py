"""Settings you may change. Everything else reads from here."""

NAME = "ani"                       # your lowercase first name: sets the MQTT topics (CHANGE IF NEEDED)
BROKER = "test.mosquitto.org"
PORT = 8080                        # websockets port (plain MQTT is 1883)

TOPIC_CMD = f"ME193/q/{NAME}/cmd"        # commands in
TOPIC_REPLY = NAME                       # replies out
TOPIC_STATUS = f"ME193/q/{NAME}/status"  # JSON state + heartbeat
TOPIC_LOG = f"ME193/q/{NAME}/log"        # fusion data for the chart (Stage 1b)
TOPIC_SONG = f"ME193/q/{NAME}/song"      # used from Stage 2

HEARTBEAT_S = 5
MAX_COMMAND_CHARS = 200            # longer commands are rejected
MAX_COMMANDS_PER_MIN = 6
MAX_QUEUE = 3
SCROLL_STEP_S = 0.08               # seconds per column of scrolling text

STAB_GAIN = -1.0                   # k in: servo = 90 - k * roll. -1 on my build: the mic leaned the wrong way with +1
LOG_CHUNK_ROWS = 50

# ---- on-device LLM (App Lab LLM brick: a llama.cpp server inside the board) ----
LLM_URL = "http://llamacpp-models-runner:9999/v1"   # found by the llmprobe command
LLM_MODEL = "Qwen3.5-0.8B-Q4_0"                     # change when you pick another model in App Lab (Gemma: "gemma-3-1b-it-Q4_0")
LLM_MAX_TOKENS = 150                                # a 4-step plan is about 100 tokens
LLM_TIMEOUT_S = 120
