#### IMPORTS AND SETUP ####

import os
import re
from glob import glob
import cmasher as cmr
import lightkurve as lk
import matplotlib.pyplot as plt

# multiprocessing setup
os.environ["OMP_NUM_THREADS"] = "1"


#### LOAD DATA ####

print("Loading flattened data from folder...")

path = "mstar_alldatapresent/detrended/fitsfiles/sqexp2"
files = sorted(glob(os.path.join(path, "*_flat.fits")))

# output directories
outdir = "mstar_alldatapresent/stitched/fitsfiles/sqexp2"
plot_dir = "mstar_alldatapresent/stitched/plots/sqexp2"

os.makedirs(outdir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)


#### GROUP FILES BY TIC ID ####

tess_files = {}

for f in files:
    tic_id = os.path.basename(f).split("_sector")[0]
    tic_id_clean = tic_id.replace("_", " ")

    sector_match = re.search(r"_sector(\d+)", f)
    sector = int(sector_match.group(1)) if sector_match else None

    method_match = re.search(r"gp_(.*?)_flat", f)
    method = method_match.group(1) if method_match else "unknown"

    tess_files.setdefault(tic_id_clean, []).append((sector, method, f))


#### STITCH PER TIC ID ####

for tic_id_clean, file_list in tess_files.items():

    print(f"\nProcessing {tic_id_clean}")

    lcs = lk.LightCurveCollection([])

    # read all sector files first
    for sector, method, filepath in sorted(file_list):

        lc = lk.read(filepath)
        lc.meta["SECTOR"] = sector
        lc.meta["METHOD"] = method

        print(f"Read {filepath} sector {sector} detrended with {method}")

        # IMPORTANT: add each light curve to the collection
        lcs.append(lc)

    # stitch only after all sectors have been read
    lc_stitched = lcs.stitch()

    outfile_tic = tic_id_clean.replace(" ", "_")

    # use method name from the first file
    method = file_list[0][1]

    #### PLOT STITCHED LIGHT CURVE BY SECTOR ####

    fig, ax = plt.subplots(figsize=(12, 4))

    # make one colour per sector
    cmap = cmr.get_sub_cmap("cmr.neon", 0.05, 0.95, N=len(lcs))

    # plot each sector separately so each gets its own colour and label
    for i, lc in enumerate(lcs):
        sector = lc.meta["SECTOR"]

        ax.scatter(
            lc.time.value,
            lc.flux.value,
            s=1,
            alpha=0.6,
            color=cmap(i),
            label=f"Sector {sector}"
        )

    ax.axhline(1.0, color="black", lw=1, ls="--")
    ax.set_xlabel("Time in BJD - 2457000 days")
    ax.set_ylabel("Normalized Flux")
    ax.set_title(f"{tic_id_clean} stitched light curve, {method}")

    # markerscale makes tiny scatter points visible in legend
    ax.legend(
    fontsize=8,
    markerscale=5,
    bbox_to_anchor=(1.02, 1),
    loc="upper left")
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])

    plot_file = os.path.join(
        plot_dir,
        f"{outfile_tic}_stitched_{method}_lc.png"
    )

    plt.savefig(plot_file, dpi=200)
    plt.show()
    plt.close()

    #### SAVE STITCHED FITS ####

    outfile = os.path.join(
        outdir,
        f"{outfile_tic}_stitched_{method}.fits"
    )

    lc_stitched.write(outfile, overwrite=True)

    print(f"Saved {outfile}")
print("\nAll done!")