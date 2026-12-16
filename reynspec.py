#
# reynspec.py  -- Reynolds Spectra fitting
#
#
# Using MCMC on CUDA GPU through the Python class imgpu.Mcgpu.
#
import imgpu
from imgpu import MCMC_REAL
import numpy as np
import matplotlib.pyplot as plt
import time
import sys

# np.set_printoptions(precision=4, suppress=True, legacy='1.25')

# from numpy import pi, array, float32, int32, uint8, int64, uint64, where, \
#      zeros, ones, arange, ones_like, linspace, sqrt, argsort
# from matplotlib.pyplot import figure, plot, subplot, show, hist, grid, axis, \
#     xlabel, ylabel, title

ndim = 6
varnames = ['theta0','lambda1','T0', 'psi','r0', 'ymax']


vars = np.array([
    [0.05, 0.879,   1.55],
    [1e13, 1.28e13, 3.7e13],
    [9000,  9836, 11000],
    [1e-5, 0.20718812,1.57],
    [ 7e14, 1.15e15, 1.5e15],
    [2e15, 2.44593e16, 3e16]
    ], dtype=MCMC_REAL)

# logvar = [1,2,4,5]
# vars[logvar] = np.log10(vars[logvar])



#
# Read the observation data into memory: spec: spectra, nu: frequencies.
#

spec = []        # Spectra
nu = []          # Frequencies
bands = 'LSCXK'
for band in bands:
    fgdir = './fit_26.01.2017/gauss/'
    spec = np.append(spec, np.loadtxt(fgdir + f'spec_{band}.txt'))
    nu = np.append(nu, np.loadtxt(fgdir + f'freqs_{band}.txt'))

#
# These two points are to be added to nu and spec
# 
nu_04 =  0.4e9
nu_142 = 1.42e9
Sv_04 = 2.5e-3
Sv_142 = 3.93e-3

nu_aug = np.insert(nu, 0, (nu_04, nu_142)) # nu "augmented": two freqs added
spec_aug = np.insert(spec, 0, (Sv_04, Sv_142)) # Sv "augmented" for new freqs
ix_nu = nu_aug.argsort()  # Find indices to set new values in ascending order
spec_aug = spec_aug[ix_nu] # Arrange spec_aug according to nu_aug

#
# Save table [nu, spec] as float32 binary file
#
#nu_spec = np.column_stack((nu, spec)).astype(dtype=MCMC_REAL)
nu_spec = np.column_stack((nu_aug, spec_aug)).astype(dtype=MCMC_REAL)
nu_spec.tofile("test/nu_spec.bin")

#
# The following three arrays MUST be determined and passed to imgpu.Mcgpu.
#
# pdescr1[6]: 1 - nonangular, 2 - angular parameter
#
pdescr1 = np.array((1, 1, 1, 1, 1, 1),  dtype=MCMC_REAL)
# pmint1[6] & pmaxt1[6]: lower and upper limits (the prior boundaries)
pmint1 = np.array(vars[:,0], dtype=MCMC_REAL)
pmaxt1 = np.array(vars[:,2], dtype=MCMC_REAL)


# sys.exit(0)

#
# Create the 'rspc' object of the 'Mcgpu' class.
# At creation, all the variables and arrays needed for the MCMC algorithm
# work are created and initialized. They are the rspc 'attributes'
# and they are accessible as rspc.<attributte-name>.
#
# coor: set of frequencies, nu
# dat:  spectra
#

# rspc = imgpu.Mcgpu(pdescr=pdescr1, pmint=pmint1, pmaxt=pmaxt1,
#                    coor=nu, dat=spec, nburn=500, niter=1500)
rspc = imgpu.Mcgpu(pdescr=pdescr1, pmint=pmint1, pmaxt=pmaxt1,
                   coor=nu_aug, dat=spec_aug, nburn=500, niter=1500)

# sys.exit(0)

#
# The burnin_and_search() method does everything. 
#
rspc.set_gpu(2)

rspc.burnin_and_search()

rspc.reset_gpu()

#
# The best solution is at the lowest chi2
#

chi2 = rspc.chi2
im = chi2.argmin()   # Indices of the chi^2 minimums 
pout = rspc.pout

print('The minimum chi^2 at chi2[%d] = %f' % (im, chi2[im]))
print('pout[:,%d] = ' % im, pout[:,im])


#
# Histograms of the all the parameters "random walk" are sometimes
# really helpful. Below is the case of only two parameters, x and y.
#
                                              
plt.figure(figsize=(12,8))

for ip in range(6):
    plt.subplot(2,3,ip+1); plt.hist(pout[ip,:], 50, color='b'); plt.grid(1)
    # xlabel('x')
    # title(r'MCMC Output Distribution for X')

plt.show()
