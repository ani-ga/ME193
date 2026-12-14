"""Draw the Soundtrack Bot wiring diagram -> wiring_diagram.png (run from 11-Soundtrack-Bot/).

Wiring (same as README.md): MPU-6050 on 3.3V / GND / SDA / SCL, servo signal on D9,
servo red on 5V, servo brown on GND, a 470 uF capacitor across 5V and GND.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
ax.axis("off")


def box(x, y, w, h, title, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#333", lw=1.5))
    ax.text(x + w / 2, y + h + 0.25, title, ha="center", fontsize=13, weight="bold")


def wire(y, x0, x1, color, left_label, right_label, style="-"):
    ax.plot([x0, x1], [y, y], color=color, lw=3, ls=style, solid_capstyle="round")
    ax.plot([x0, x1], [y, y], "o", color=color, ms=7)
    ax.text(x0 - 0.1, y, left_label, ha="right", va="center", fontsize=10)
    ax.text(x1 + 0.1, y, right_label, ha="left", va="center", fontsize=10)


BOARD_R, PART_L = 3.6, 8.4

# the board and the two parts
box(1.0, 0.8, 2.6, 6.5, "Arduino UNO Q", "#e8f0fe")
box(PART_L, 4.3, 2.4, 3.0, "MPU-6050 IMU", "#e6f4ea")
box(PART_L, 0.8, 2.4, 2.6, "Servo (mic arm)", "#fef3e0")

# I2C to the IMU (power, ground, clock, data)
wire(6.6, BOARD_R, PART_L, "#d62728", "3.3V", "VCC")
wire(6.0, BOARD_R, PART_L, "#222222", "GND", "GND")
wire(5.4, BOARD_R, PART_L, "#2ca02c", "SCL", "SCL")
wire(4.8, BOARD_R, PART_L, "#1f77b4", "SDA", "SDA")
ax.text(PART_L + 1.2, 4.45, "AD0 low  ->  address 0x68", ha="center", fontsize=9, style="italic")

# servo
wire(2.9, BOARD_R, PART_L, "#ff7f0e", "D9", "signal")
wire(2.2, BOARD_R, PART_L, "#d62728", "5V", "red (power)")
wire(1.5, BOARD_R, PART_L, "#8c564b", "GND", "brown (ground)")

# 470 uF capacitor across the servo supply (5V rail to GND rail)
cx = 6.0
ax.plot([cx, cx], [2.2, 2.0], color="#d62728", lw=3)
ax.plot([cx, cx], [1.5, 1.7], color="#8c564b", lw=3)
ax.plot([cx - 0.3, cx + 0.3], [2.0, 2.0], color="#222", lw=3)      # + plate
ax.plot([cx - 0.3, cx + 0.3], [1.7, 1.7], color="#222", lw=3)      # - plate
ax.text(cx + 0.45, 2.02, "+", fontsize=12, weight="bold", va="center")
ax.text(cx + 0.45, 1.68, "-", fontsize=12, weight="bold", va="center")
ax.text(cx, 1.05, "470 uF capacitor across 5V and GND\n(+ leg to 5V, striped - leg to GND)",
        ha="center", va="center", fontsize=9)

ax.text(6.0, 0.25,
        "Servo runs from 5V, not 3.3V. Keep the capacitor close to the servo's power wires.",
        ha="center", fontsize=10)
ax.text(6.0, 7.75, "Soundtrack Bot wiring", ha="center", fontsize=16, weight="bold")

fig.savefig("wiring_diagram.png", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote wiring_diagram.png")
