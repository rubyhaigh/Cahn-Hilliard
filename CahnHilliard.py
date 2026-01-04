#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  7 13:22:57 2023

@author: s1930614
"""
import matplotlib.pyplot as plt
import numpy as np
import sys

def init_array(lattice_size, phi):
    array = np.random.normal(phi, 1/10, size = (lattice_size, lattice_size))
    return array

def chem_pot(array, lattice_size, a, k, dx):
    mu = -a*array + a*np.power(array, 3)-(k/dx**2)*(np.roll(array, 1, axis=0) + np.roll(array, -1, axis=0) + np.roll(array, 1, axis=1) + np.roll(array, -1, axis=1)-4*array)
    
    return mu

def update_phi(array, lattice_size, m, dt, dx, mu):
    newarray = array + ((m*dt)/dx**2) * ((np.roll(mu, 1, axis=0))+ (np.roll(mu, -1,axis=0)) + (np.roll(mu, 1, axis=1)) + (np.roll(mu, -1, axis=1))-4*mu)
    
    return newarray

def free_energy(array, a, k, dx):
    gradphisq = 1/(dx**2)*(np.power((np.roll(array, 1, axis=0)-array), 2) + np.power((np.roll(array, 1, axis=1)-array), 2))
    f = -(a/2) * np.power(array, 2) + (a/4) * np.power(array, 4) + (k/2) * gradphisq
    return f

def plot_free(time_list, free_list):
    plt.clf()
    plt.scatter(time_list, free_list, s=0.01)
    plt.plot(time_list, free_list)
    plt.title("Plot of Free Energy vs Time")
    plt.xlabel("Time")
    plt.ylabel("Free Energy")
    plt.savefig("freeEnergyDroplet.png")
    plt.show()
    
    
def main(lattice_size, iterations, phi, dx, dt):
    
    array = init_array(lattice_size, phi)
    
    a = 0.1
    m = 0.1
    k = 0.1
    n = 100
    
    mu_list = []
    free_list = []
    time_list = []
    
    
    for q in range(iterations):
        mu_list = chem_pot(array,lattice_size, a, k, dx)
        
        newphi = update_phi(array, lattice_size, m, dt, dx, mu_list)
        
        if (q%n==0) and q>101:
            print("{}/{}".format(q, iterations))
            print()
            plt.clf()
            im = plt.imshow(array, animated=True)
            plt.draw()
            plt.colorbar(im)
            plt.pause(0.00005)
            time_list.append(q)
            
            free_list.append(np.sum(free_energy(array, a, k, dx)))
            
            
        array = np.copy(newphi)
        
        
    np.savetxt("time_free_droplet.csv", np.array([time_list, free_list]).T, delimiter=",")
    
    plot_free(time_list, free_list)
    
    
if __name__ == "__main__":
    if len(sys.argv) == 6:
        main(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
        
        
    else:
        print("\nScript takes exactly 5 arguments, " + str(len(sys.argv)-1) + " were given")
        print("\nPlease input:\n\nLattice Size (square)\n\nIterations\n\nphi0\n\ndx\n\ndt")