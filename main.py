import numpy as np
import matplotlib.pyplot as plt
from radar import Radar, Target

c = 3e8

# Generate an IF signal
radar = Radar(
    bandwidth=150e6,
    chirp_time=50e-6,
    n_samples=256,
    start_frequency=77e9
)

target = Target(distance=50, speed=10)

N_CHIRPS = 128

data = []

for m in range(N_CHIRPS):
    new_pos = target.get_range(m * radar.T)
    signal = radar.if_signal(new_pos)
    data.append(signal)
    
data = np.array(data)       # data is now 128 x 256 (128 chirps, 256 samples per chirp)

range_fft = np.fft.fft(data, axis=1)    # Apply fft on each chirp

magnitude = np.abs(range_fft[0])        # Get the magnitudes of the frequencies for the first chirp
peak_freq_bin = np.argmax(magnitude)    # Get the peak frequency; we will observe this bin

peak_bin = range_fft[:, peak_freq_bin]  # Take out the peak bin from the 128 chirps

angles = np.angle(peak_bin)             # Get the angles for each chirp
angles = np.unwrap(angles)              # Unwrap

# Get the average of all the phase differences and calculate the avg movement
avg_phase_diff = np.mean(np.diff(angles))   
avg_movement = avg_phase_diff * radar.lbd / (4 * np.pi)

# Calculate the speed
speed = avg_movement / radar.T
print(speed)

fig, ax = plt.subplots(1,1)
ax.plot(np.arange(N_CHIRPS), angles)
plt.show()
