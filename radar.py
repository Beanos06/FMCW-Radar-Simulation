import numpy as np

# Constants
c = 3e8

class Radar:
    def __init__(self, bandwidth, chirp_time, n_samples, start_frequency):
        self.B = bandwidth
        self.T = chirp_time
        self.N = n_samples
        self.S = self.B/self.T
        self.fc = start_frequency
        
        self.fs = self.N / self.T               # sampling frequency
        self.t = np.arange(self.N) / self.fs
        self.lbd = c / self.fc                  # wavelength lambda  
    
    def if_signal(self, R):
        # Generate an IF signal detected for an object at R meters away
        
        
        f_beat = self.S*2*R / c
        w = 2*np.pi*f_beat
        
        phase = (4*np.pi*R) / self.lbd
        
        signal = np.exp(1j * (w*self.t + phase))
        
        return signal
