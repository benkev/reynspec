import numpy as np
import spec_calc as sc
import sys

# import matplotlib
# matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
#plt.ion()

# np.set_printoptions(precision=4, suppress=True, legacy='1.25')

dist = 5.49e21
#
# These values were found through MCMC
#
#    Sv_func(theta0,  lambda1,  T0,   psi,  r0,   ymax,  nu,  dist)
varnames = ['theta0','lambda1','T0', 'psi','r0', 'ymax']
# vars = np.array([7.41046200e-01, 3.55741472e+13, 5.57499845e+04,
#                  2.22732395e-02, 1.49888240e+15, 2.00072145e+15])
# vars = np.array([1.55525104e-01, 3.56702809e+13, 9.12710527e+03,
#                  4.97804315e-02, 1.23225984e+15, 4.50836392e+15])
vars = np.array([0.82, 10**(13.08), 1e4, np.radians(10),
                 10**(14.89), 10**(16.24)])
# vars = np.array([2.4912e-01, 1.7048e+13, 9.3478e+03, 6.0774e-01, 1.3742e+15,
#        3.2853e+15])

#
# Read spectrums and frequencies
#
f1 = plt.figure()
ax1 = f1.add_subplot(111)
f2 = plt.figure()
ax2 = f2.add_subplot(111)

#
# These two points are to be added to nu and spec
# 
nu_04 =  0.4e9
nu_142 = 1.42e9
Sv_04 = 2.5e-3
Sv_142 = 3.93e-3

#
# Read spectrums and frequencies.
# Plot frequency bands in different colors.
# Frequencies and spectra are read from the directories under
# ./fit_26.01.2017/gauss/,  freqs_{band} and spec_{band}, band by band.
# nu1: frequencies of an individual band
# sp1: spectrum of an individual band for the nu1[:] frequencies
#
spec = []
nu = []
x = []
n0 = 0
bands = "LSCXKQ"
cols = "bgrcmykw"
for ib in range(len(bands)):
    band = bands[ib]
    
    nu1 = np.loadtxt(f'./fit_26.01.2017/gauss/freqs_{band}.txt')
    nu = np.append(nu, nu1)
    
    sp1 = np.loadtxt(f'./fit_26.01.2017/gauss/spec_{band}.txt')
    spec = np.append(spec, sp1)

    npt = len(nu1) 
    
    x = np.arange(n0, n0+npt)
    print("n0, npt, n0+npt = ", n0, npt, n0+npt, ", color=", cols[ib])
    n0 = n0 + npt
    # plt.plot(x, nu1, color=cols[ib], lw=3)
    # plt.plot(x[0], nu1[0], '.', color='k', lw=3)
    # plt.plot(x[-1], nu1[-1], '.', color='k', lw=3)
    ax1.plot(x, nu1, color=cols[ib], lw=3, label=bands[ib])
    ax1.plot(x[0], nu1[0], '.', color='k', lw=3)
    ax1.plot(x[-1], nu1[-1], '.', color='k', lw=3)
    ax2.plot(nu1, sp1, color=cols[ib], lw=2, label=bands[ib])

    #        Sv_func(theta0, lambda1, T0, psi, r0, ymax, nu, dist)
    # spm = sc.Sv_func(*vars, nu1, dist)
    # ax2.plot(nu1, spm, 'k')

nu_aug = np.insert(nu, 0, (nu_04, nu_142)) # nu "augmented": two freqs added
spec_aug = np.insert(spec, 0, (Sv_04, Sv_142)) # Sv "augmented" for new freqs
ix_nu = nu_aug.argsort()  # Find indices to set new values in ascending order
spec_aug = spec_aug[ix_nu] # Arrange spec_aug according to nu_aug


    
ax2.plot(nu_04, Sv_04, 'bo', lw=2)
ax2.plot(nu_142, Sv_142, 'bo', lw=2)
         
ax1.grid(1)
ax1.set_title("Frequencies from fit_26.01.2017")
ax1.set_ylabel(r"$\nu$ (Hz)", fontsize=14)
ax1.legend()

freq_m = np.linspace(1e9, 5e10, 1000)              # Model frequency
print("freq_m = ", freq_m[:10])

flux_m = sc.Sv_func(*vars, freq_m, dist)           # Model flux
print("freq_m = ", freq_m[:10])

ax2.plot(freq_m, flux_m, 'k')
# ax2.loglog(freq_m, flux_m, 'k')

ax2.grid(1)
ax2.set_xlabel(r"$\nu$ (Hz)", fontsize=14)
# ax2.set_ylabel(r"Spectra", fontsize=14)
ax2.set_ylabel(r"Flux", fontsize=14)
ax2.legend()

plt.show()

