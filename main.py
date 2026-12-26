import numpy as np
import matplotlib.pyplot as plt
from radar import Radar, Target
from processing import range_fft, doppler_fft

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
target2 = Target(distance=50, speed=-10)
target3 = Target(distance=100, speed=2)

targets = [
    target,
    target2,
    target3
]

data = radar.get_n_chirps(targets, N_CHIRPS)

rfft = range_fft(data)
rd_map = doppler_fft(rfft)
rd_map = np.fft.fftshift(rd_map, axes=0)

ranges = ( np.arange(radar.N) / radar.T ) * c / (2 * radar.S)
velocities = (np.arange(-N_CHIRPS // 2, N_CHIRPS // 2) / (N_CHIRPS * radar.T)) * (radar.lbd / 2)

plt.pcolormesh(ranges, velocities, np.abs(rd_map))
plt.xlabel("Range (m)")
plt.ylabel("Velocity (m/s)")
plt.colorbar(label="Magnitude")
plt.show()