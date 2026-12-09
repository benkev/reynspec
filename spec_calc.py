#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 11 13:56:48 2026

@author: szacharova
"""

import numpy as np
import math


ak = 0.212
myu = 1.67e-24# * u.g

#Bv - распределение Планка
def planck(T,nu):
    #from scipy.constants import h,k,c
    h = 6.626e-27  # erg-sec, Planck constant
    k = 1.38e-16   # erg/deg, Boltzmann constant
    c = 3e10       # cm/sec,  Speed of light
    return 2*h*nu**3/c**2/(np.exp(h*nu/k/T)-1)


def y1_func (theta0, lambda1, T0, psi,nu):
    y1 = np.ones(len(nu))
    y1 *= ak/(16*myu**2)
    y1*=lambda1**2
    y1*=T0**(-1.35)
    y1=y1*nu**(-2.1)
    y1*=(1+(np.tan(theta0))**2)
    y1*=1/(np.tan(theta0))**2
    y1*=np.sin(2*theta0)*np.cos(2*psi)+ 2*theta0
    y1*=1/(2*theta0**2)
    y1 **=(1/3) 
    return np.array(y1)

def Sv_func_old(theta0,lambda1,T0,psi,r0,ymax, nu,d):
    y0 = r0*np.cos(psi)
    y1 = y1_func(theta0,lambda1,T0,psi,nu)
    thetam = np.arctan((np.tan(theta0))/(np.cos(psi)))
    
    Br = planck(T0,nu)
    Sv = [None]*len(y1)
    
    for i in range(len(y1)):
      if y1[i]<y0:
         Sv[i] = 2*thetam*Br[i]/(d**2)*(y1[i]**3)*(1/y0 - 1/ymax)
      elif  y0< y1[i]<ymax:
         Sv[i] = 2*thetam*Br[i]/(d**2) #отражает множитель перед фигурной скобкой
         yn = y1[i]**3
         Sv[i] *=((y1[i]**2-y0**2)/2 + yn*(1/y1[i] -1/ymax))#отражает при y0<y1<ym
      else:
         Sv[i] = 2*thetam*Br[i]/(d**2)*(ymax**2 - y0**2)/2
    
    return np.array(Sv)/1e-23 # to Jy

def Sv_func(theta0,lambda1,T0,psi,r0,ymax, nu,d):
    y0 = r0*np.cos(psi)
    y1 = y1_func(theta0,lambda1,T0,psi,nu)
    thetam = np.arctan((np.tan(theta0))/(np.cos(psi)))
    
    Br = planck(T0,nu)
    Sv = np.zeros(y1.shape)
    
    # y1 < y0
    mask = y1 < y0
    Sv[mask] = (2*thetam*Br)[mask]/(d**2)*((y1**3)*(1/y0 - 1/ymax))[mask]
    
    # y0 <= y1 <ymax
    mask = (y0<=y1)&(y1<ymax)
    Sv[mask] = 2*(thetam*Br)[mask]/(d**2)
    Sv[mask] *=((y1**2-y0**2)[mask]/2 + (y1**3)[mask]*(1/y1 -1/ymax)[mask])
    
    # y1 >= ymax
    mask = y1 >= ymax
    Sv[mask] = ((thetam*Br)/(d**2)*(ymax**2 - y0**2))[mask]
    
    return Sv/1e-23 # to Jy
