import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.stats import sigma_clip
from wotan import flatten
from wotan import t14
from astroquery.mast import Observations
from astroquery.mast import Catalogs
from astropy.io import fits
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

planets_csv = pd.read_csv('Crossmatch_nea_bioverse/planets_complete_plus_ratdor_filled_bioverse_temp_cut.csv') # read in my csv of the tics that are relevant based on preliminary search of archive


df = planets_csv.copy() # limit to 3 rows for testing - can change to full df later

# Clean up TIC ID column - remove "TIC " prefix
df['tic_id'] = df['tic_id'].str.replace("TIC ", "")

# Keep only the archive default parameter set
df = df[df["default_flag"] == 1].copy()

# Define required transit parameters
required_cols = ["pl_tranmid", "pl_orbper", "pl_ratdor", "pl_rade"]

# Keep only planets with all required parameters -- shouldn't be necessary since we already filtered for this earlier, but just in case
df = df.dropna(subset=required_cols)

#clean strings 
df['hostname'] = df['hostname'].str.replace(r'[\s-]+', '_', regex=True)
df['pl_name'] = df['pl_name'].str.replace(r'[\s-]+', '_', regex=True)

#index planet name
df = df.reset_index().set_index('pl_name', drop=False)
df.columns = df.columns.str.strip()

#keep only needed columns 
cols_to_keep = [
        "tic_id", "pl_name", "hostname", "pl_letter", "sy_snum", "sy_pnum", "cb_flag",
        "pl_rade", "pl_radeerr1", "pl_radeerr2", "pl_radelim", 
        "pl_orbper", "pl_orbpererr1", "pl_orbpererr2", 
        "pl_orbincl", "pl_orbinclerr1", "pl_orbinclerr2", 
        "pl_orbeccen", "pl_orbeccenerr1", "pl_orbeccenerr2", 
        "pl_orblper", "pl_orblpererr1", "pl_orblpererr2",
        "pl_tranmid", "pl_tranmiderr1", "pl_tranmiderr2", 
        "pl_ratdor", "pl_ratdorerr1", "pl_ratdorerr2", 
        "pl_ratror", "pl_ratrorerr1", "pl_ratrorerr2", 
        "GaiaDR3", "Name", 
        "Teff", "e_Teff", 
        "Lstar", "e_Lstar",
        "Rstar", "e_Rstar",
        "Mstar", "e_Mstar",
        "RUWE"
    ]

df = df[cols_to_keep]

planets_pulled = df.copy()
planets_pulled.to_csv("planets_pulled.csv", index=True)


import os
import re
from astroquery.mast import Observations

def download_MAST_TESS_exoplanets(tic_ids, save_dir="MAST_TESS_Exoplanets"):
    """
    Download TESS SPOC short-cadence light curve FITS files for a list of TIC IDs.
    """

    os.makedirs(save_dir, exist_ok=True)
    all_downloaded_files = []

    for tic_id in tic_ids:
        tic_id = str(int(float(tic_id)))  # removes .0 if TIC came from pandas
        target = f"TIC {tic_id}"

        print(f"Searching for {target}")

        try:
            # More reliable than query_criteria(target_name=...)
            obs_table = Observations.query_object(
                target,
                radius="0.0 deg"
            )

            obs_table = obs_table[
                (obs_table["obs_collection"] == "TESS") &
                (obs_table["dataproduct_type"] == "timeseries")
            ]

            if len(obs_table) == 0:
                print(f"No TESS time-series data found for {target}")
                continue

            products = Observations.get_product_list(obs_table)

            lc_products = Observations.filter_products(
                products,
                productSubGroupDescription="LC",
                extension="fits"
            )

            # Keep short-cadence SPOC light curves
            lc_products = lc_products[
                [
                    str(fn).endswith("-s_lc.fits")
                    for fn in lc_products["productFilename"]
                ]
            ]

            if len(lc_products) == 0:
                print(f"No SPOC short-cadence LC products found for {target}")
                continue

            manifest = Observations.download_products(
                lc_products,
                download_dir=save_dir,
                flat=True,
                mrp_only=False
            )

            for row in manifest:
                local_path = row["Local Path"]

                if not os.path.exists(local_path):
                    continue

                basename = os.path.basename(local_path)
                match = re.search(r"-s(\d{4})-", basename)
                sector = int(match.group(1)) if match else "unknown"

                new_name = f"TIC_{tic_id}_sector{sector}.fits"
                new_path = os.path.join(save_dir, new_name)

                os.replace(local_path, new_path)
                all_downloaded_files.append(new_path)

            print(f"Downloaded {len(manifest)} files for {target}")

        except Exception as e:
            print(f"Error for {target}: {e}")
            continue

    return all_downloaded_files

tic_ids = planets_pulled["tic_id"].dropna().unique()  # limit to 3 for testing

downloaded_files = download_MAST_TESS_exoplanets(
    tic_ids,
    save_dir="pull_18.6_crossmatched"
)

print("Total files downloaded:", len(downloaded_files))
print("All done!")


