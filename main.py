import numpy as np
import matplotlib.pyplot as plt
from radar import Radar, Target
from processing import get_rd_map, apply_window

c = 3e8
N_CHIRPS = 256
NOISE_LEVEL = 0.0


# Generate an IF signal
radar = Radar(
    bandwidth=150e6,
    chirp_time=50e-6,
    n_samples=256,
    start_frequency=77e9,
    n_chirps=N_CHIRPS
)

target = Target(distance=50.5, speed=10)
target2 = Target(distance=60, speed=10, strength=0.01)

targets = [
    target,
    target2,
]

data = radar.get_n_chirps(targets)

noise = np.random.randn(*data.shape)  + 1j * np.random.randn(*data.shape)
data = data + NOISE_LEVEL / np.sqrt(2) * noise


rd_map = get_rd_map(data)
rd_map2 = get_rd_map(data, window=False)

speed_bin_of_interest = np.argmax(np.mean(np.abs(rd_map), axis=1))
speed_of_interest = rd_map[speed_bin_of_interest, :]

speed_bin_of_interest2 = np.argmax(np.mean(np.abs(rd_map2), axis=1))
speed_of_interest2 = rd_map2[speed_bin_of_interest, :]

plt.plot(
    radar.ranges,
    20 * np.log10(np.abs(speed_of_interest)), 
    label="Hann window"
)

plt.plot(
    radar.ranges, 
    20 * np.log10(np.abs(speed_of_interest2)),
    label="No window"
)

plt.xlim(30, 80)
plt.ylim(0, 100)
plt.xlabel("Range (m)")
plt.ylabel("Magnitude (dB)")
plt.legend()
plt.savefig("figures/windowing.png")
plt.show()