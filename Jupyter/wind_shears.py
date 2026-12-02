'''
Exploratory script to investigate typical radiosonde wind shear values/ranges.

This is to establish that radiosonde wind shears of 2.5 m/s is unphysical.
Therefore, verifying this initerbin wind threshold is a good choice in `post_process_me.py`.
'''
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt


def main():

    # Selection Herstmonceux radiosonde launch on 25/09/2026 at 23:15 Z
    df_sonde = pd.read_csv('2026092523-03882.csv')
 
    sonde_wind_speeds = df_sonde['wind speed_m/s'].to_numpy()
    # calculating the wind speed difference between adjacent altitude levels
    # i.e. the wind shear
    sonde_wind_shears = np.diff(sonde_wind_speeds)

    sonde_heights = df_sonde['geopotential height_m'].to_numpy()
    # calculating the mid-point height between two adjacent altitudes
    sonde_midpoint_heights = (sonde_heights[1:] + sonde_heights[:-1]) / 2


    # finding the index positon of 5000 m height
    idx_5km = np.argmin(np.abs(sonde_heights - 5000))


    # wind speed vs height
    plt.plot(sonde_wind_speeds[:idx_5km], sonde_heights[:idx_5km], color='darkorange', linestyle='-')
    plt.xlabel('Wind Speed (m/s)')
    plt.ylabel('Geopotential Height (m)')
    plt.show()
    
    # wind shear vs mid-point height
    plt.plot(sonde_wind_shears[:idx_5km], sonde_midpoint_heights[:idx_5km], color='mediumorchid', linestyle='-')
    plt.xlabel('Wind Shear (m/s)')
    plt.ylabel('Mid-point Geopotential Height (m)')
    plt.show()

if __name__ == "__main__":
    main()