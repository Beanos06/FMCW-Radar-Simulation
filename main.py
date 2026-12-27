import numpy as np
import matplotlib.pyplot as plt
from radar import Radar, Target
from processing import get_rd_map

c = 3e8
N_CHIRPS = 128
NOISE_LEVEL = 10


# Generate an IF signal
radar = Radar(
    bandwidth=150e6,
    chirp_time=50e-6,
    n_samples=256,
    start_frequency=77e9
)

target = Target(distance=50, speed=10)
target2 = Target(distance=50, speed=-10)
target3 = Target(distance=100, speed=2)

targets = [
    target,
    target2,
    target3
]

data = radar.get_n_chirps(targets, N_CHIRPS)

noise = np.random.randn(*data.shape)  + 1j * np.random.randn(*data.shape)
data = data + NOISE_LEVEL / np.sqrt(2) * noise

rd_map = get_rd_map(data)

ranges = ( np.arange(radar.N) / radar.T ) * c / (2 * radar.S)
velocities = (np.arange(-N_CHIRPS // 2, N_CHIRPS // 2) / (N_CHIRPS * radar.T)) * (radar.lbd / 2)

print(f"Range resolution: {radar.range_resolution} m")
print(f"Speed resolution: {radar.speed_resolution} m/s")
print(f"Max range: {radar.max_range} m")
print(f"Max speeds: {radar.max_speeds} m/s")

plt.pcolormesh(ranges, velocities, np.abs(rd_map))
plt.xlabel("Range (m)")
plt.ylabel("Velocity (m/s)")
plt.colorbar(label="Magnitude")
plt.show()