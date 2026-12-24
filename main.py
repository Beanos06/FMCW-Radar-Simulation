import numpy as np
import matplotlib.pyplot as plt

# Constants
c = 3e8             # Speed of light (m/s)
B = 150e6           # Bandwidth (Hz)
T = 50e-6           # Chirp time (s)
N = 256             # Samples per chirp
fs = N / T          # Sampling rate (samples per second)

R = 50              # Target distance (m)

# Timestamp of each sample
t = np.arange(N) / fs   

# Frequency of IF signal
S = B / T           # Slope
f_beat = S*2*R/c    # Beat frequency for an object at distance R

# Generate an IF signal
signal = np.exp(1j * 2 * np.pi * f_beat * t)

# Apply FFT
spectrum = np.fft.fft(signal)
magnitude = np.abs(spectrum)

# Distance per bin
bin_frequencies = np.arange(N) / T
ranges = (bin_frequencies * c) / (2 * S)

# Get peak
peak = np.argmax(magnitude)
print(f"Target at {ranges[peak]:.1f} m")

plt.plot(ranges, magnitude)
plt.title("Range vs Magnitude for a generated IF signal")
plt.xlabel("Range (m)")
plt.ylabel("Magnitude")

plt.savefig("figures/range_fft_50m.png")

plt.show()