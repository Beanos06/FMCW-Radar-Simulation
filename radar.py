from typing import List

import numpy as np

# Constants
c = 3e8

class Target:
    def __init__(self, distance: float, speed: float):
        self.R_0 = distance          # Starting distance
        self.v = speed               # Speed

    def get_range(self, t) -> float:
        # Gets the range of the target from the radar at time t

        return self.R_0 + self.v * t


class Radar:
    def __init__(self, 
                 bandwidth: float, 
                 chirp_time: float, 
                 n_samples: int, 
                 start_frequency: float
                 ):
        self.B = bandwidth
        self.T = chirp_time
        self.N = n_samples
        self.S = self.B/self.T
        self.fc = start_frequency
        
        self.fs = self.N / self.T               # sampling frequency
        self.t = np.arange(self.N) / self.fs    
        self.lbd = c / self.fc                  # wavelength lambda  
    
    def if_signal(self, R: float) -> np.ndarray:
        # Generate an IF signal for an object detected R meters away
        
        # Frequency of the IF signal
        f_beat = self.S*2*R / c
        w = 2*np.pi*f_beat
        
        # Phase of the IF signal
        phase = (4*np.pi*R) / self.lbd
        
        # Signal as a complex exponential
        signal = np.exp(1j * (w*self.t + phase))
        
        return signal
    
    def get_n_chirps(self, targets: List[Target], N_CHIRPS=128) -> np.ndarray:
        # Generate N_CHIRPS rows of IF signals for a list of targets
        data = []

        # Loop over the chirps
        for m in range(N_CHIRPS):
            signal = np.zeros(self.N, dtype=complex)
            
            # Get the signal of each target and add it
            for target in targets:
                new_pos = target.get_range(m * self.T)
                signal += self.if_signal(new_pos)
            
            data.append(signal)

        # data is now 128 x 256 (128 chirps, 256 samples per chirp)
        data = np.array(data)
        
        return data

    


        
