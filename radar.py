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
        # Generate an IF signal for an object detected R meters away
        
        # Frequency of the IF signal
        f_beat = self.S*2*R / c
        w = 2*np.pi*f_beat
        
        # Phase of the IF signal
        phase = (4*np.pi*R) / self.lbd
        
        # Signal as a complex exponential
        signal = np.exp(1j * (w*self.t + phase))
        
        return signal
    
    def get_n_chirps(self, target, N_CHIRPS=128):
        # Generate N_CHIRPS rows of IF signals for a target
        data = []

        for m in range(N_CHIRPS):
            new_pos = target.get_range(m * self.T)
            signal = self.if_signal(new_pos)
            data.append(signal)

        # data is now 128 x 256 (128 chirps, 256 samples per chirp)
        data = np.array(data)
        
        return data

    
    
class Target:
    def __init__(self, distance, speed):
        self.R_0 = distance          # Starting distance
        self.v = speed               # Speed
        
    def get_range(self, t):
        # Gets the range of the target from the radar at time t
        
        return self.R_0 + self.v * t
    

        
