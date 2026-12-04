import numpy as np
from scipy.io.wavfile import write

fs = 48000
duration = 10
frequency = 1000
amplitude = 0.1
t = np.arange(int(fs * duration)) / fs

signal = amplitude * np.sin(
    2 * np.pi * frequency * t
)

audio = np.int16(signal * 32767)

write("sine_1kHz.wav", fs, audio)
