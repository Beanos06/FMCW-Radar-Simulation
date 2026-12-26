import numpy as np
import matplotlib.pyplot as plt
from radar import Radar, Target
from processing import estimate_range, estimate_speed, range_fft

c = 3e8
N_CHIRPS = 128

# Generate an IF signal
radar = Radar(
    bandwidth=150e6,
    chirp_time=50e-6,
    n_samples=256,
    start_frequency=77e9
)

target = Target(distance=50, speed=10)

data = radar.get_n_chirps(target, N_CHIRPS)

rfft = range_fft(data)
R = estimate_range(rfft, radar)
v = estimate_speed(rfft, radar)

print(f"Range: {R} m")
print(f"Speed: {v} m/s")