from typing import List

import numpy as np

# Constants
c = 3e8

class Target:
    def __init__(
            self, 
            distance: float, 
            speed: float,
            strength:float = 1.0,
        ):
        self.R_0 = distance          # Starting distance
        self.v = speed               # Speed
        self.strength = strength     

    def get_range(self, t) -> float:
        # Gets the range of the target from the radar at time t

        return self.R_0 + self.v * t


class Radar:
    def __init__(
            self, 
            bandwidth: float, 
            chirp_time: float, 
            n_samples: int, 
            start_frequency: float,
            n_chirps: int = 128,
            noise_level:float = 0.0,
        ):
        self.B = bandwidth
        self.T = chirp_time
        self.N = n_samples
        self.n_chirps = n_chirps
        self.noise_level=noise_level
        
        self.S = self.B/self.T
        self.fc = start_frequency
        
        self.fs = self.N / self.T               # sampling frequency
        self.t = np.arange(self.N) / self.fs    
        self.lbd = c / self.fc                  # wavelength lambda  
        
        # Get all the detectable ranges and velocities
        self.ranges = (np.arange(self.N) / self.T) * c / (2 * self.S)
        self.velocities = (np.arange(-self.n_chirps // 2, self.n_chirps //
                           2) / (self.n_chirps * self.T)) * (self.lbd / 2)
        
        self._set_resolutions()
        self._set_max()
    
    def _set_resolutions(self):
        self.range_resolution = (c) / (2 * self.B)
        self.speed_resolution = self.lbd / (2 * self.n_chirps * self.T)
        
    def _set_max(self):
        self.max_range = self.N * self.range_resolution
        self.max_speeds = [
            -(self.n_chirps / 2) * self.speed_resolution, 
            (self.n_chirps / 2) * self.speed_resolution
        ]
    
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
    
    def get_n_chirps(self, targets: List[Target]) -> np.ndarray:
        
        # Generate n_chirps rows of IF signals for a list of targets
        data = []

        # Loop over the chirps
        for m in range(self.n_chirps):
            signal = np.zeros(self.N, dtype=complex)
            
            # Get the signal of each target and add it
            for target in targets:
                new_pos = target.get_range(m * self.T)
                signal += self.if_signal(new_pos) * target.strength
            
            data.append(signal)

        data = np.array(data)
        
        # Add noise to data
        noise = np.random.randn(*data.shape) + 1j * \
            np.random.randn(*data.shape)

        data = data + self.noise_level / np.sqrt(2) * noise
        
        return data

    


        
