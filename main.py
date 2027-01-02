import numpy as np
import matplotlib.pyplot as plt
from radar import Radar, Target
from processing import get_rd_map, apply_window

c = 3e8
N_CHIRPS = 256
NOISE_LEVEL = 0.0


# Settings of the radar that will generate the IF signal
radar = Radar(
    bandwidth=150e6,
    chirp_time=50e-6,
    n_samples=256,
    start_frequency=77e9,
    n_chirps=N_CHIRPS,
    noise_level=NOISE_LEVEL
)

targets = [
    Target(distance=40, speed=10),
    # same distance, different speed
    Target(distance=40, speed=-8),
    # same speed, different distance
    Target(distance=90, speed=10, strength=0.5),
    Target(distance=150, speed=0, strength=0.5),   # not moving
    Target(distance=120, speed=-14, strength=0.05),  # weak
]
NOISE_LEVEL = 1

data = radar.get_n_chirps(targets)


