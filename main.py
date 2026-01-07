import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

fs = 256
T = 10
t = np.arange(0, T, 1/fs)

delta = 1.2*np.sin(2*np.pi*2*t)
theta = 0.8*np.sin(2*np.pi*6*t)
alpha = 1.5*np.sin(2*np.pi*10*t)
beta  = 0.5*np.sin(2*np.pi*20*t)

noise = 0.5*np.random.randn(len(t))
eeg = delta + theta + alpha + beta + noise

f, psd = welch(eeg, fs, nperseg=1024)

plt.figure(figsize=(10,6))
plt.subplot(2,1,1)
plt.plot(t, eeg)
plt.title("Simulated EEG Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

plt.subplot(2,1,2)
plt.semilogy(f, psd)
plt.title("Power Spectral Density (Welch)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power")
plt.show()
