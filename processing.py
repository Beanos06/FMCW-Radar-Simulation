# Signal processing

import numpy as np
from numpy import ndarray
from numpy.ma import true_divide
from radar import Radar, c

def range_fft(data: ndarray):
    # Apply an FFT for each IF signal (every row of data)
    return np.fft.fft(data, axis=1)    # Apply fft on each chirp

def get_peak_bin(rfft):
    # Get the bin of the FFT with the peak frequency
    
    magnitudes = np.abs(rfft)
    
    # Averages all the magnitude signals into one signal
    avg_magnitudes = np.mean(magnitudes, axis=0)
    
    # Get the bin with the highest frequency 
    peak_bin = np.argmax(avg_magnitudes)    
    return peak_bin
    
def estimate_range(rfft, radar: Radar):
    # Estimates the range of a target
    
    peak_bin = get_peak_bin(rfft)
    
    # Get the frequency corresponding to that bin
    f_beat = peak_bin / radar.T
    
    # Calculate the range corresponding to that frequency
    R = (f_beat * c) / (2*radar.S)
    
    return R

def estimate_speed(rfft, radar: Radar):
    # Estimate the speed of a SINGLE target
    peak_bin = get_peak_bin(rfft)
    
    # Get the peak-th bin for each signal
    peak_column = rfft[:, peak_bin]
    
    # Calculate the angles of each signal's bin
    angles = np.angle(peak_column)             # Get the angles for each chirp
    angles = np.unwrap(angles)              # Unwrap
    
    # Get the average phase difference between each bin
    avg_phase_diff = np.mean(np.diff(angles))
    
    # Get the average displacement
    avg_movement = avg_phase_diff * radar.lbd / (4 * np.pi)

    # Calculate the speed
    speed = avg_movement / radar.T
    
    return speed

def doppler_fft(rfft):
    # Apply FFT along the columns
    return np.fft.fft(rfft, axis=0)

def apply_window(data):
    n_chirps, n_samples = data.shape
    
    chirps_window = np.hanning(n_chirps)[:, None]
    samples_window = np.hanning(n_samples)

    data = data * chirps_window
    data = data * samples_window
    
    return data


def get_rd_map(data, window=true_divide):
    
    if window:
        data = apply_window(data)
        
    rfft = range_fft(data)
    rd_map = doppler_fft(rfft)
    rd_map = np.fft.fftshift(rd_map, axes=0)
    
    return rd_map
