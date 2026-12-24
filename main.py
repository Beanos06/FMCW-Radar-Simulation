import numpy as np
import matplotlib.pyplot as plt
from radar import Radar

c = 3e8

# Generate an IF signal
radar = Radar(
    bandwidth=150e6,
    chirp_time=50e-6,
    n_samples=256,
    start_frequency=77e9
)

signal = radar.if_signal(R=50)
signal2 = radar.if_signal(R=50.0005)

# Apply FFT
spectrum = np.fft.fft(signal)
spectrum2 = np.fft.fft(signal2)
magnitude = np.abs(spectrum)

angle1 = np.degrees(np.angle(spectrum[50]))
angle2 = np.degrees(np.angle(spectrum2[50]))

print((angle2 - angle1) % 360)

# Distance per bin
bin_frequencies = np.arange(radar.N) / radar.T
ranges = (bin_frequencies * c) / (2 * radar.S)

# Get peak
peak = np.argmax(magnitude)
print(f"Target at {ranges[peak]:.1f} m")

# plt.plot(ranges, magnitude)
# plt.plot(ranges, magnitude2)

plt.title("Range vs Magnitude for a generated IF signal")
plt.xlabel("Range (m)")
plt.ylabel("Magnitude")

plt.savefig("figures/range_fft_50m.png")

plt.show()