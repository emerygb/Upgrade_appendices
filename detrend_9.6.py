import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.stats import sigma_clip
from wotan import flatten
from wotan import t14
from wotan import slide_clip
import os
from os.path import join, basename, splitext
from glob import glob
import matplotlib.pyplot as plt
import batman
import corner
import emcee
import pickle
import multiprocessing
from multiprocessing import Pool
import pandas as pd
import argparse
import sys
import logging
from pathlib import Path

#multiprocessing needs this line for set up 
multiprocessing.set_start_method("fork")
os.environ["OMP_NUM_THREADS"] = "1"


# # Configure logging to show everything by default (useful for debugging this codebase)
# logging.basicConfig(
#     level=logging.DEBUG,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     datefmt='%Y-%m-%d %H:%M:%S'
# )

#Wotan uploading functionality 
def load_file(filename):
    """Loads a TESS *spoc* FITS file and returns TIME, PDCSAP_FLUX"""
    hdu = fits.open(filename)
    time = hdu[1].data['TIME']
    flux = hdu[1].data['PDCSAP_FLUX']
    flux_err = hdu[1].data['PDCSAP_FLUX_ERR']
    flux[flux == 0] = np.nan # makes zero flux values nans
    flux_err[flux_err == 0] = np.nan
    return time, flux, flux_err

print("Loading TESS data from folder...")

# methods to compare
methods = ["gp_squared_exp"]

path = "mstar_alldatapresent"
files = glob(os.path.join(path, "*.fits"))
# files = [
#     f for f in files
#     if any(planet in os.path.basename(f) for planet in test_planets)
# ]

outdir = "mstar_alldatapresent/detrended/fitsfiles/sqexp2"
os.makedirs(outdir, exist_ok=True)

plot_dir = "mstar_alldatapresent/detrended/plots/sqexp2"
os.makedirs(plot_dir, exist_ok=True)

# time-based scale for methods that use time windows
tdur = t14(R_s=0.862, M_s=0.117, P=100, small_planet=True)

for filepath in files:
    time, flux, flux_err = load_file(filepath)
    print(f"starting {filepath}")

    flux = sigma_clip(flux, sigma_upper=3, maxiters=3, masked=True)
    mask = flux.mask
    flux = flux.filled(np.nan)
    flux_err = np.where(mask, np.nan, flux_err)

    name = os.path.splitext(os.path.basename(filepath))[0]
    name_stripped = name.replace("_", " ").replace("sector", "Sector ")

    # one top raw panel + one flattened panel per method
    fig, axes = plt.subplots(
        len(methods) + 1, 1,
        figsize=(10, 3 * (len(methods) + 1)),
        sharex=True
    )

    axes[0].scatter(time, flux, s=1, c="black", alpha=0.6, label="Raw flux")
    axes[0].set_ylabel("Flux")
    axes[0].set_title(name)

    for i, method in enumerate(methods):
        print(f"flattening {name} with {method}")

        try:
            if method == "savgol":
                cadence = np.median(np.diff(time))
                wl = int(round((3 * tdur) / cadence))
                if wl % 2 == 0:
                    wl += 1

                flattened, trend = flatten(
                    time,
                    flux,
                    window_length=wl,
                    return_trend=True,
                    method="savgol",
                    cval=2,
                )

            elif method == "gp_squared_exp":
                flattened, trend = flatten(
                    time,
                    flux,
                    method="gp",
                    kernel="squared_exp",
                    kernel_size= 5 * tdur,
                    return_trend=True,
                )
            elif method == "gp_matern":
                    flattened, trend = flatten(
                        time,
                        flux,
                        method="gp",
                        kernel="matern",
                        kernel_size= 5 * tdur,
                        return_trend=True,
                    )

            success = True

        except Exception as e:
            print(f"{method} failed for {name}: {e}")
            success = False

        # top panel: only plot trend if it worked
        if success:
            axes[0].plot(time, trend, lw=2, color = "#3EB9EC", alpha=0.9, label=method)

        # bottom panel
        ax = axes[i + 1]

        if success:
            ax.scatter(time, flattened, s=1, c="black", alpha=0.6)
            ax.axhline(1.0, color="#51F186", lw=1, ls="--")

            # save FITS only if flattening worked
            with fits.open(filepath) as hdul:
                tab = Table(hdul[1].data)
                flat_arr = np.asarray(flattened)
                trend_arr = np.asarray(trend)
                err_arr = np.asarray(flux_err / trend)
                if mask is not None:
                    flat_arr = np.where(mask, np.nan, flat_arr)
                    trend_arr = np.where(mask, np.nan, trend_arr)
                    err_arr = np.where(mask, np.nan, err_arr)
                tab["FLUX"] = flat_arr
                tab["TREND"] = trend_arr
                tab["FLUX_ERR"] = err_arr
                hdul[1] = fits.BinTableHDU(tab, header=hdul[1].header)
                hdul.writeto(
                    os.path.join(outdir, f"{name}_{method}_flat.fits"),
                    overwrite=True
                )

        ax.set_ylabel("Normalized Flux")
        ax.set_title(f"{name_stripped} detrended via {method}")

    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Time in BJD - 2457000, days")

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{name}_{method}_detrend.png"), dpi=200)
    plt.show()
    plt.close()

    print(f"finished {filepath}")
    
print("All done!")

    
