#!/usr/bin/env python
# coding: utf-8

# ## Basic Imports 
import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.table import Table
from wotan import flatten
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


# Configure logging to show everything by default (useful for debugging this codebase)
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


# -----------------------------------
# SET UP  
# -----------------------------------

#Pull TIC Data from CSV
archive_data = pd.read_csv("cleaned_planets_defflag.csv")
archive_data = archive_data.reset_index().set_index('pl_name', drop=False)


## Load Pre-Stitched Light Curves 
print("Loading stitched data from folder...")

path = "mstar_alldatapresent/stitched/fitsfiles/sqexp2"
files = sorted(glob(os.path.join(path, "*_stitched_*.fits")))

tess_data = {} # Dictionary

for filepath in files:
    tic_id = os.path.basename(filepath).split("_stitched_")[0]

    with fits.open(filepath) as hdul:
        data = hdul[1].data

        t_data = np.array(data['time'])
        if t_data.ndim == 2 and t_data.shape[1] == 2:
            t_data = t_data[:, 0] + t_data[:, 1]

        y_data = np.array(data['flux'])

        if 'flux_err' in data.names:
            yerr = np.array(data['flux_err'])
        else:
            yerr = np.full_like(y_data, np.nanstd(y_data - np.nanmedian(y_data)))
    
    mask = np.isfinite(t_data) & np.isfinite(y_data) & np.isfinite(yerr) & (yerr > 0)
    t_data, y_data, yerr = t_data[mask], y_data[mask], yerr[mask]

    t_data = np.ascontiguousarray(t_data)
    y_data = np.ascontiguousarray(y_data)
    yerr = np.ascontiguousarray(yerr)

    tess_data[tic_id] = (t_data, y_data, yerr)
    print(f'Loaded {tic_id}')

#basic function to create mu and sigma from the tic data pulled from archive
def get_mu_sigma(row, value_col, err1_col, err2_col, min_sigma=None, default_mu=None, default_sigma=None):
    mu = row[value_col]
    err1 = row[err1_col]
    err2 = row[err2_col]

    # NEW: allow defaults for missing archive values
    if pd.isna(mu):
        return default_mu, default_sigma

    # NEW: allow default sigma if errors are missing
    if pd.isna(err1) or pd.isna(err2):
        sigma = default_sigma
    else:
        sigma = max(abs(err1), abs(err2))

    if sigma is None or pd.isna(sigma):
        return mu, None

    if min_sigma is not None:
        sigma = max(sigma, min_sigma)

    return mu, sigma

def impact_parameter(a, inc, ecc, w):
    """
    Compute impact parameter from a/Rs, inclination, eccentricity, and argument of periastron.
    """
    inc_rad = np.radians(inc)
    w_rad = np.radians(w)
    b = (a * np.cos(inc_rad) * (1 - ecc**2)) / (1 + ecc * np.sin(w_rad))
    return b

# getting mu and sigma based on the errors presented in my query
planet_priors = {}

for planet, row in archive_data.iterrows():

    P_mu, P_sig = get_mu_sigma(row, 'pl_orbper','pl_orbpererr1','pl_orbpererr2', min_sigma=1e-5)
    t0_mu, t0_sig = get_mu_sigma(row, 'pl_tranmid','pl_tranmiderr1','pl_tranmiderr2', min_sigma=1e-4)
    rp_mu, rp_sig = get_mu_sigma(row, "pl_ratror", "pl_ratrorerr1", "pl_ratrorerr2", min_sigma=1e-4)
    a_mu, a_sig = get_mu_sigma(row, "pl_ratdor", "pl_ratdorerr1", "pl_ratdorerr2", min_sigma=1e-3)
    inc_mu, inc_sig = get_mu_sigma(row, "pl_orbincl", "pl_orbinclerr1", "pl_orbinclerr2", min_sigma=0.1, default_mu=90.0, default_sigma=1.5)
    ecc_mu, ecc_sig = get_mu_sigma(row, "pl_orbeccen", "pl_orbeccenerr1", "pl_orbeccenerr2", min_sigma=0.01, default_mu=0.0, default_sigma=0.05)
    w_mu, w_sig = get_mu_sigma(row, "pl_orblper", "pl_orblpererr1", "pl_orblpererr2", min_sigma=0.1, default_mu=90.0, default_sigma=30.0)
    
    if None in [a_mu, inc_mu, ecc_mu, w_mu]:
        b_mu, b_sig = None, None
    else:
        b_mu = impact_parameter(a_mu, inc_mu, ecc_mu, w_mu)
        b_sig = 0.05

    planet_priors[planet] = {
        "star": row['hostname'],
        "name": row['pl_name'].replace('-', '_'),
        "period": (P_mu, P_sig),
        "t0": (t0_mu, t0_sig),
        "rp": (rp_mu, rp_sig),
        "a": (a_mu, a_sig),
        "ecc": (ecc_mu, ecc_sig),
        "inc": (inc_mu, inc_sig),
        "w": (w_mu, w_sig),
        "b": (b_mu, b_sig)
    }
planet_priors_csv = pd.DataFrame.from_dict(planet_priors, orient='index')
planet_priors_csv.to_csv("mstar_alldatapresent/planet_priors.csv", index=False)

# -----------------------------------
# DEFINE FUNCTIONS 
# -----------------------------------

def q_to_u(q1, q2):
    """
    Convert Kipping's q1, q2 limb darkening parameters to u1, u2.
    """
    u1 = 2 * np.sqrt(q1) * q2
    u2 = np.sqrt(q1) * (1 - 2 * q2)
    return u1, u2

#  batman model 
def make_model_flux(t, per, t0, rp, a, inc, ecc, w, u1, u2): 
    p = batman.TransitParams()
    p.per = per
    p.t0 = t0
    p.rp = rp
    p.a = a
    p.inc = inc
    p.ecc = ecc
    p.w = w
    p.limb_dark = "quadratic"
    p.u = [u1, u2]

    m = batman.TransitModel(p, t)
    return m.light_curve(p)


# Gaussian priors on physical parameters + uniform priors on q1, q2, inc, ecc, w
def log_prior(theta):
    per, t0, rp, a, q1, q2, inc, ecc, w = theta

    if not np.all(np.isfinite(theta)):
        return -np.inf
    if per <= 0:
        return -np.inf
    if t0 < 0:
        return -np.inf
    if not (0.0001 < rp < 0.5):
        return -np.inf
    if not (1.0 < a < 100.0):
        return -np.inf
    if not (0.0 <= q1 <= 1.0):
        return -np.inf
    if not (0.0 <= q2 <= 1.0):
        return -np.inf
    if not (50.0 <= inc <= 90.0):
        return -np.inf
    if not (0.0 <= ecc < 0.5):
        return -np.inf
    if not (0.0 <= w <= 360.0):
        return -np.inf

    # Gaussian priors on per, t0, rp, a
    lp = -0.5 * np.sum(((theta[:4] - prior_mu) / prior_sigma) ** 2)

    # compute implied b
    b = impact_parameter(a, inc, ecc, w)

    if not np.isfinite(b):
        return -np.inf

    # hard transit geometry condition
    if not (0.0 <= b <= 1.0 + rp):
        return -np.inf

    # soft prior on b
    lp += -0.5 * ((b - b_mu_global) / b_sig_global) ** 2

    return lp

# Gaussian likelihood
def log_likelihood(theta):
    per, t0, rp, a, q1, q2, inc, ecc, w = theta

    try:
        u1, u2 = q_to_u(q1, q2)
        model = make_model_flux(t_global, per, t0, rp, a, inc, ecc, w, u1, u2)
    except Exception:
        return -np.inf

    if not np.all(np.isfinite(model)):
        return -np.inf

    resid = y_global - model
    inv_sigma2 = 1.0 / (yerr_global**2)
    return -0.5 * np.sum(resid**2 * inv_sigma2 + np.log(2 * np.pi * yerr_global**2))

# combined log-probability
def log_probability(theta):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll    

#summary function
def summarise_fit(result):
    """
    Summarise one MCMC fit result.
    
    Expects result from fit_one_planet(), containing:
    result["flat_samples"]

Samples columns are:
    period, t0, rp, a, q1, q2, inc, ecc, w
    """
    samples = result["flat_samples"]

    summary = {
        "per_median": np.median(samples[:, 0]),
        "t0_median":  np.median(samples[:, 1]),
        "rp_median":  np.median(samples[:, 2]),
        "a_median":   np.median(samples[:, 3]),
        "q1_median":  np.median(samples[:, 4]),
        "q2_median":  np.median(samples[:, 5]),
        "per_std":  np.std(samples[:, 0]),
        "t0_std":   np.std(samples[:, 1]),
        "rp_std":   np.std(samples[:, 2]),
        "a_std":    np.std(samples[:, 3]),
        "q1_std":   np.std(samples[:, 4]),
        "q2_std":   np.std(samples[:, 5]),
        "inc_median": np.median(samples[:, 6]),
        "ecc_median": np.median(samples[:, 7]),
        "w_median":   np.median(samples[:, 8]),
        "b_median":   np.median([
            impact_parameter(a, inc, ecc, w)
            for a, inc, ecc, w in zip(samples[:, 3], samples[:, 6], samples[:, 7], samples[:, 8])
        ]),
        "inc_std": np.std(samples[:, 6]),
        "ecc_std": np.std(samples[:, 7]),
        "w_std":   np.std(samples[:, 8]),
        "b_std":   np.std([
            impact_parameter(a, inc, ecc, w)
            for a, inc, ecc, w in zip(samples[:, 3], samples[:, 6], samples[:, 7], samples[:, 8])
        ]),
        }

    return summary

#convergence diagnostics plot functions
def make_log_prob_plot(result, outdir="diagnostics", filename=None, show=False):
    sampler = result["sampler"]
    burnin = result.get("burnin", 0)
    choice = result.get("choice", "planet")

    # FULL log-prob chain (do NOT discard burn-in)
    log_prob_samples = sampler.get_log_prob(flat=False)

    nsteps, nwalkers = log_prob_samples.shape
    x = np.arange(nsteps)

    os.makedirs(outdir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # plot all walkers
    for i in range(nwalkers):
        ax.plot(
            x,
            log_prob_samples[:, i],
            color="k",
            alpha=0.3,
            lw=0.5
        )

    # shade burn-in region
    ax.axvspan(
        0,
        burnin,
        color="red",
        alpha=0.15,
        label="burn-in"
    )

    # burn-in cutoff line
    ax.axvline(
        burnin,
        color="red",
        linestyle="--",
        lw=1.5
    )

    ax.set_xlabel("MCMC step")
    ax.set_ylabel("log posterior probability")
    ax.set_title(f"{choice}: log-probability traces with burn-in")

    ax.legend(loc="upper right")

    if filename is None:
        filename = f"{choice}_log_prob_traces_with_burnin.png"

    savepath = os.path.join(outdir, filename)

    fig.savefig(savepath, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, savepath

def gaussian_pdf(x, mu, sigma):
    return (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )


def uniform_pdf(x, lower, upper):
    y = np.zeros_like(x, dtype=float)
    y[(x >= lower) & (x <= upper)] = 1.0 / (upper - lower)
    return y


def make_prior_posterior_hist_plot(
    result,
    outdir="prior_posterior_histograms",
    filename=None,
    show_priors=True,
    show=False,
    bins=25,
):
    """
    Plot posterior histograms with prior PDFs overlaid.

    Uses your fit parameter order:
        P, t0, rp, a, q1, q2, inc, ecc, w

    Also adds derived impact parameter b.
    """

    samples = result["flat_samples"]
    choice = result.get("choice", "planet")

    os.makedirs(outdir, exist_ok=True)

    # Derived b samples
    b_samples = np.array([
        impact_parameter(a, inc, ecc, w)
        for a, inc, ecc, w in zip(
            samples[:, 3],
            samples[:, 6],
            samples[:, 7],
            samples[:, 8],
        )
    ])

    plot_samples = np.column_stack([samples, b_samples])

    labels = [
        r"$P$ (d)",
        r"$t_0$ (BTJD)",
        r"$R_p/R_s$",
        r"$a/R_s$",
        r"$q_1$",
        r"$q_2$",
        r"$i$ (deg)",
        r"$e$",
        r"$\omega$ (deg)",
        r"$b$",
    ]

    param_keys = [
        "period", "t0", "rp", "a",
        "q1", "q2", "inc", "ecc", "w", "b"
    ]

    # Same prior bounds as your log_prior()
    uniform_bounds = {
        "q1": (0.0, 1.0),
        "q2": (0.0, 1.0),
        "inc": (50.0, 90.0),
        "ecc": (0.0, 0.5),
        "w": (0.0, 360.0),
    }

    prior_mu = result.get("prior_mu", None)
    prior_sigma = result.get("prior_sigma", None)

    # Optional b prior, if saved
    b_mu = result.get("b_mu", None)
    b_sig = result.get("b_sig", None)

    n_params = plot_samples.shape[1]
    ncols = int(np.ceil(np.sqrt(n_params)))
    nrows = int(np.ceil(n_params / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4 * ncols, 3.5 * nrows)
    )
    axes = np.atleast_1d(axes).flatten()

    for i in range(n_params):
        ax = axes[i]

        vals = plot_samples[:, i]
        key = param_keys[i]

        p16, p50, p84 = np.percentile(vals, [16, 50, 84])

        ax.hist(
            vals,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.5,
            color="#957DFE",
            label="Posterior",
        )

        # Median and 68% interval
        ax.axvline(
            p50,
            color="#23E0B5",
            linewidth=2,
            label="Median"
        )

        ax.axvspan(
            p16,
            p84,
            color="#23E0B5",
            alpha=0.25,
            label="68% CI"
        )

        if show_priors:
            x_min, x_max = np.nanmin(vals), np.nanmax(vals)
            x_range = x_max - x_min

            if x_range == 0:
                x_range = abs(x_min) if x_min != 0 else 1.0

            x = np.linspace(
                x_min - 0.2 * x_range,
                x_max + 0.2 * x_range,
                1000
            )

            # Gaussian priors on P, t0, rp, a
            if key in ["period", "t0", "rp", "a"] and prior_mu is not None and prior_sigma is not None:
                prior_index = ["period", "t0", "rp", "a"].index(key)
                mu = prior_mu[prior_index]
                sigma = prior_sigma[prior_index]

                y = gaussian_pdf(x, mu, sigma)

                ax.plot(
                    x,
                    y,
                    color="#C51DD1",
                    linewidth=2,
                    label="Prior"
                )

            # Uniform priors on q1, q2, inc, ecc, w
            elif key in uniform_bounds:
                lower, upper = uniform_bounds[key]
                y = uniform_pdf(x, lower, upper)

                ax.plot(
                    x,
                    y,
                    color="#C51DD1",
                    linewidth=2,
                    label="Prior"
                )

            # Optional Gaussian soft prior on b, if you save b_mu and b_sig
            elif key == "b" and b_mu is not None and b_sig is not None:
                y = gaussian_pdf(x, b_mu, b_sig)

                ax.plot(
                    x,
                    y,
                    color="#C51DD1",
                    linewidth=2,
                    label="Soft b prior"
                )

        ax.set_xlabel(labels[i], fontsize=11)

        if i % ncols == 0:
            ax.set_ylabel("Density", fontsize=11)

        ax.tick_params(axis="both", direction="in")
        ax.set_yticklabels([])

        if i == 0:
            ax.legend(fontsize=8, loc="best")

        ax.grid(False)

        # Nice x limits
        vals_range = np.nanmax(vals) - np.nanmin(vals)
        if vals_range > 0:
            ax.set_xlim(
                np.nanmin(vals) - 0.05 * vals_range,
                np.nanmax(vals) + 0.05 * vals_range
            )

    # Hide unused panels
    for j in range(n_params, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        f"{choice}: posterior distributions with priors",
        fontsize=14,
        fontweight="bold",
        y=1.01
    )

    fig.tight_layout()

    if filename is None:
        filename = f"{choice}_prior_posterior_histograms.png"

    savepath = os.path.join(outdir, filename)
    fig.savefig(savepath, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, savepath

def make_chain_trace_plot(result, outdir="diagnostics", filename=None, show=False):
    sampler = result["sampler"]
    burnin = result.get("burnin", 0)
    choice = result.get("choice", "planet")

    # FULL chain (do NOT discard burn-in)
    chain = sampler.get_chain(flat=False)

    labels = ["P", "t0", "Rp/Rs", "a/Rs", "q1", "q2", "inc", "ecc", "w"]

    os.makedirs(outdir, exist_ok=True)

    fig, axes = plt.subplots(len(labels), 1, figsize=(12, 16), sharex=True)

    nsteps = chain.shape[0]
    x = np.arange(nsteps)

    for j, label in enumerate(labels):

        # plot all walkers
        for i in range(chain.shape[1]):
            axes[j].plot(
                x,
                chain[:, i, j],
                color="k",
                alpha=0.25,
                lw=0.5
            )

        # shade burn-in region
        axes[j].axvspan(
            0,
            burnin,
            color="red",
            alpha=0.15,
            label="burn-in" if j == 0 else None
        )

        # burn-in cutoff line
        axes[j].axvline(
            burnin,
            color="red",
            linestyle="--",
            lw=1.5
        )

        axes[j].set_ylabel(label)

    axes[0].legend(loc="upper right")

    axes[-1].set_xlabel("MCMC step")
    fig.suptitle(f"{choice}: MCMC chain traces with burn-in", y=0.995)

    if filename is None:
        filename = f"{choice}_chain_traces_with_burnin.png"

    savepath = os.path.join(outdir, filename)

    fig.savefig(savepath, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, savepath

def print_autocorr_diagnostics(result):
    sampler = result["sampler"]
    choice = result.get("choice", "planet")

    labels = ["P", "t0", "Rp/Rs", "a/Rs", "q1", "q2", "inc", "ecc", "w"]

    print(f"\n--- Autocorrelation diagnostics for {choice} ---")

    try:
        tau = sampler.get_autocorr_time(tol=0)
        print("Autocorrelation times:")
        for label, value in zip(labels, tau):
            print(f"  {label}: tau = {value:.2f}, steps/tau = {sampler.iteration / value:.2f}")

        print(f"Max tau: {np.max(tau):.2f}")
        print(f"median tau: {np.median(tau):.2f}")
        print(f"Total steps: {sampler.iteration}")
        print(f"Required for 50*tau: {50 * np.max(tau):.0f}")
        print(f"Required for 30*tau: {30 * np.max(tau):.0f}")

    except Exception as e:
        print("Autocorr time not reliable yet:", e)


def make_autocorr_history_plot(result, outdir="diagnostics", filename=None, show=False):
    history = result.get("autocorr_history", {})
    choice = result.get("choice", "planet")

    if len(history) == 0:
        print(f"{choice}: no autocorrelation history saved")
        return None, None

    labels = ["P", "t0", "Rp/Rs", "a/Rs", "q1", "q2", "inc", "ecc", "w"]

    steps = np.array(sorted(history.keys()))
    taus = np.array([history[s] for s in steps])

    os.makedirs(outdir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    for j, label in enumerate(labels):
        ax.plot(steps, taus[:, j], label=label)

    ax.plot(steps, steps / 50, "k--", alpha=0.5, label="steps / 50")
    ax.set_xlabel("Step")
    ax.set_ylabel("Autocorrelation time")
    ax.set_title(f"{choice}: autocorrelation history")
    ax.legend(fontsize=8)

    if filename is None:
        filename = f"{choice}_autocorr_history.png"

    savepath = os.path.join(outdir, filename)
    fig.savefig(savepath, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, savepath

#corner plot function
def make_corner_plot(result, outdir="cornerplots", filename=None, show=False):
    """
    Make a corner plot showing fitted transit parameters plus derived b.

    Plots:
        P, t0, rp, a, q1, q2, b

    Does not plot:
        inc, ecc, w
    """
    samples = result["flat_samples"]
    choice = result.get("choice", "planet")

    os.makedirs(outdir, exist_ok=True)

    # derive b from posterior samples
    b_samples = np.array([
        impact_parameter(a, inc, ecc, w)
        for a, inc, ecc, w in zip(
            samples[:, 3],  # a/Rs
            samples[:, 6],  # inc
            samples[:, 7],  # ecc
            samples[:, 8],  # w
        )
    ])

    plot_samples = np.column_stack([
        samples[:, 0],  # period
        samples[:, 1],  # t0
        samples[:, 2],  # rp
        samples[:, 3],  # a/Rs
        samples[:, 4],  # q1
        samples[:, 5],  # q2
        b_samples,      # derived impact parameter
    ])

    labels = [
        r"$P$ (d)",
        r"$t_0$ (BTJD)",
        r"$R_p/R_s$",
        r"$a/R_s$",
        r"$q_1$",
        r"$q_2$",
        r"$b$",
    ]

    truths = None
    initial = result.get("initial")
    if initial is not None and len(initial) >= 9:
        b_truth = impact_parameter(initial[3], initial[6], initial[7], initial[8])
        truths = [
            initial[0],
            initial[1],
            initial[2],
            initial[3],
            initial[4],
            initial[5],
            b_truth,
        ]

    fig = corner.corner(
        plot_samples,
        labels=labels,
        show_titles=True,
        title_fmt=".8f",
        quantiles=[0.16, 0.5, 0.84],
        truths=truths,
        truths_color="#6F9EFA",
    )

    initial_positions = result.get("initial_positions")

    if initial_positions is not None:
        # derive b for each initial walker position
        b_initial = np.array([
            impact_parameter(a, inc, ecc, w)
            for a, inc, ecc, w in zip(
                initial_positions[:, 3],
                initial_positions[:, 6],
                initial_positions[:, 7],
                initial_positions[:, 8],
            )
        ])

        initial_plot_positions = np.column_stack([
            initial_positions[:, 0],  # period
            initial_positions[:, 1],  # t0
            initial_positions[:, 2],  # rp
            initial_positions[:, 3],  # a/Rs
            initial_positions[:, 4],  # q1
            initial_positions[:, 5],  # q2
            b_initial,                # b
        ])

        ndim_plot = initial_plot_positions.shape[1]
        axes = np.array(fig.axes).reshape((ndim_plot, ndim_plot))

        for row in range(ndim_plot):
            for col in range(row):
                ax = axes[row, col]
                ax.scatter(
                    initial_plot_positions[:, col],
                    initial_plot_positions[:, row],
                    s=18,
                    marker="x",
                    color="#23E0B5",
                    alpha=0.9,
                    linewidths=1.2,
                    label="Initial walkers" if (row == 1 and col == 0) else None,
                    zorder=10,
                )

    # Add label to one subplot only
    axes[1, 0].legend(fontsize=8, loc="best")
    if filename is None:
        filename = f"{choice}_corner_plot.png"

    savepath = os.path.join(outdir, filename)
    fig.savefig(savepath, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, savepath


#folded plot function
def make_folded_model_plot(result, lc_stitched, outdir="foldedmodelplots", filename=None,
                           phase_xlim=(-0.1, 0.1), show=False):
    """
    Make folded light curve + batman model plot for one fitted planet.

    Parameters
    ----------
    result : dict
        Output from fit_one_planet()
    lc_stitched : lightkurve.LightCurve
        The stitched light curve for this planet
    """
    samples = result["flat_samples"]
    choice = result.get("choice", "planet")

    per_median = np.median(samples[:, 0])
    t0_median  = np.median(samples[:, 1])
    rp_median  = np.median(samples[:, 2])
    a_median   = np.median(samples[:, 3])
    q1_median  = np.median(samples[:, 4])
    q2_median  = np.median(samples[:, 5])
    inc_median = np.median(samples[:, 6])
    ecc_median = np.median(samples[:, 7])
    w_median   = np.median(samples[:, 8])

    os.makedirs(outdir, exist_ok=True)

    # Initialize batman params
    params = batman.TransitParams()
    params.per = per_median
    params.t0 = t0_median
    params.rp = rp_median
    params.a = a_median
    params.inc = inc_median
    params.ecc = ecc_median
    params.w = w_median
    params.u = list(q_to_u(q1_median, q2_median))
    params.limb_dark = "quadratic"

    # Build phase grid
    phase = np.linspace(-0.5, 0.5, 2000)

    # Fold data and extract phase + flux
    lc_f = lc_stitched.fold(per_median, epoch_time=t0_median, normalize_phase=True)
    phase_data = np.asarray(lc_f.phase) if hasattr(lc_f, "phase") else np.asarray(lc_f.time)
    flux_data = np.asarray(lc_f.flux)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(10, 8),
        gridspec_kw={"height_ratios": [3, 1]}
    )

    ax_top.scatter(phase_data, flux_data, s=3, c="black", alpha=0.6, label="Folded data")

    # plot posterior-draw models
    n_draws = min(50, samples.shape[0])
    rng = np.random.default_rng(42)
    draw_indices = rng.choice(samples.shape[0], size=n_draws, replace=False)
    for idx in draw_indices:
        per_draw, t0_draw, rp_draw, a_draw, q1_draw, q2_draw, inc_draw, ecc_draw, w_draw = samples[idx]
        params_draw = batman.TransitParams()
        params_draw.per = per_draw
        params_draw.t0 = t0_draw
        params_draw.rp = rp_draw
        params_draw.a = a_draw
        params_draw.inc = inc_draw
        params_draw.ecc = ecc_draw
        params_draw.w = w_draw
        params_draw.u = list(q_to_u(q1_draw, q2_draw))
        params_draw.limb_dark = "quadratic"

        t_model_draw = t0_draw + phase * per_draw
        m_draw = batman.TransitModel(params_draw, t_model_draw)
        model_flux_draw = m_draw.light_curve(params_draw)
        ax_top.plot(phase, model_flux_draw, color="#C51DD1", alpha=0.12, lw=1)

    # plot median model
    t_model = t0_median + phase * per_median
    m = batman.TransitModel(params, t_model)
    model_flux = m.light_curve(params)
    ax_top.plot(phase, model_flux, lw=2, color="#C51DD1", label="MCMC median")
    ax_top.set_xlim(*phase_xlim)
    ax_top.set_ylabel("Normalized Flux")
    ax_top.legend(loc="upper right")

    # plot residuals of the median model
    t_model_data = t0_median + phase_data * per_median
    m_data = batman.TransitModel(params, t_model_data)
    model_flux_data = m_data.light_curve(params)
    residuals = flux_data - model_flux_data

    ax_bot.scatter(phase_data, residuals, s=3, c="black", alpha=0.6)
    ax_bot.axhline(0.0, color="#6F9EFA", lw=1, ls="--")
    ax_bot.set_xlabel("Phase")
    ax_bot.set_ylabel("Residuals")
    ax_bot.set_xlim(*phase_xlim)

    fig = fig

    if filename is None:
        filename = f"{choice}_folded_model.png"

    savepath = os.path.join(outdir, filename)
    fig.savefig(savepath, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, savepath

# helper to convert tuple back to lightcurve for plotting
def tuple_to_lightcurve(data_tuple):
    t_data, y_data, yerr = data_tuple
    return lk.LightCurve(time=t_data, flux=y_data, flux_err=yerr)

def get_tic_id(choice, archive_data):
    """
    Get tess_data key for a planet name, even if archive_data has duplicate rows.
    """
    tic_id = archive_data.loc[choice, "tic_id"]

    # Handle duplicate planet rows
    if isinstance(tic_id, pd.Series):
        tic_id = tic_id.iloc[0]

    # Match tess_data keys, e.g. "TIC_260708537"
    return f"TIC_{int(tic_id)}"

# function to set one planet up and run its MCMC
def fit_one_planet(choice, planet_priors, tess_data, archive_data,
                   nwalkers=40, max_steps=50000,
                   convergence_check_start=5000,
                   convergence_check_interval=500,
                   tau_mult=50, tau_rel_change=0.01):
    
    global t_global, y_global, yerr_global
    global prior_mu, prior_sigma
    global b_mu_global, b_sig_global

    # -------------------------
    # pull planet-specific data
    
     # choice is still the planet name / pl_name
    priors = planet_priors[choice]

    # -------------------------
    # get this planet's TIC ID from archive_data
    tic_id = get_tic_id(choice, archive_data)

    #pull light curve by TIC ID, not planet name
    tessdata = tess_data[tic_id]

    inc_mu, inc_sig = priors["inc"]
    ecc_mu, ecc_sig = priors["ecc"]
    w_mu, w_sig = priors["w"]
    b_mu, b_sig = priors["b"]

    b_mu_global = b_mu
    b_sig_global = b_sig

    per_mu, per_sig = priors["period"]
    t0_mu,  t0_sig  = priors["t0"]
    rp_mu,  rp_sig  = priors["rp"]
    a_mu,   a_sig   = priors["a"]

    initial = np.array([
    per_mu,
    t0_mu,
    rp_mu,
    a_mu,
    0.5,
    0.5,
    inc_mu,
    ecc_mu,
    w_mu
    ], dtype=float)

    # set globals used by likelihood/prior
    t_global = tessdata[0]
    y_global = tessdata[1]
    yerr_global = tessdata[2]

    prior_mu = np.array([per_mu, t0_mu, rp_mu, a_mu], dtype=float)
    prior_sigma = np.array([per_sig, t0_sig, rp_sig, a_sig], dtype=float)

    # validate inputs
    print("per_mu:", per_mu)
    print("t0_mu:", t0_mu)
    print("rp_mu:", rp_mu)
    print("a_mu:", a_mu)
    assert np.all(np.isfinite(prior_mu)), f"{choice}: non-finite prior_mu"
    assert np.all(np.isfinite(prior_sigma)), f"{choice}: non-finite prior_sigma"
    assert np.all(prior_sigma > 0), f"{choice}: non-positive prior_sigma"
    assert np.isfinite(inc_mu), f"{choice}: invalid inclination prior"
    assert np.isfinite(ecc_mu), f"{choice}: invalid eccentricity prior"
    assert np.isfinite(w_mu), f"{choice}: invalid omega prior"
    assert np.isfinite(b_mu), f"{choice}: invalid impact parameter prior"
    assert b_sig is not None and np.isfinite(b_sig) and b_sig > 0, f"{choice}: invalid impact parameter sigma"

    ndim = len(initial)

    # walker scatter around initial guess
    scales = np.array([
    max(per_sig, 1e-5),
    max(t0_sig, 1e-4),
    max(rp_sig, 1e-4),
    max(a_sig, 1e-3),
    0.1,
    0.1,
    max(inc_sig, 0.1),
    max(ecc_sig, 0.01),
    max(w_sig, 0.1)
    ], dtype=float)

    pos = initial + (scales * np.random.randn(nwalkers, ndim))

    # optional: reject bad initial walker positions
    good = np.array([np.isfinite(log_probability(p)) for p in pos])
    attempts = 0
    max_attempts = 1000

    while not np.all(good) and attempts < max_attempts:
        n_bad = np.sum(~good)
        print(f"{choice}: regenerating {n_bad} invalid walkers")
        pos[~good] = initial + scales * np.random.randn(n_bad, ndim)
        good = np.array([np.isfinite(log_probability(p)) for p in pos])
        attempts += 1

    if not np.all(good):
        raise RuntimeError(f"{choice}: could not initialize valid walkers")
    print(f"\n--- DEBUG {choice} ---")
    print("initial:", initial)
    print("prior_mu:", prior_mu)
    print("prior_sigma:", prior_sigma)
    print("inc_mu:", inc_mu)
    print("ecc_mu:", ecc_mu)
    print("w_mu:", w_mu)
    print("b_mu:", b_mu)
    print("t_global finite:", np.all(np.isfinite(t_global)))
    print("y_global finite:", np.all(np.isfinite(y_global)))
    print("yerr_global finite:", np.all(np.isfinite(yerr_global)))
    print("yerr_global min:", np.min(yerr_global))
    print("scales:", scales)
    print("pos shape:", pos.shape)

    for i in range(min(5, len(pos))):
        print(f"walker {i}:", pos[i], "log_prob =", log_probability(pos[i]))

    # -------------------------
    # run MCMC with autostop
 
    autocorr_history = {}
    old_tau = np.inf

    with Pool() as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers,
            ndim,
            log_probability,
            pool=pool
        )

        for _ in sampler.sample(pos, iterations=max_steps, progress=True):
            it = sampler.iteration

            if it % convergence_check_interval != 0:
                continue
            if it < convergence_check_start:
                continue

            try:
                tau = sampler.get_autocorr_time(tol=0)
            except Exception:
                continue

            autocorr_history[it] = tau.copy()

            chain_long_enough = np.all(it > tau_mult * tau)
            tau_stable = (
                np.all(np.isfinite(old_tau)) and
                np.all(np.abs(old_tau - tau) / tau < tau_rel_change)
            )

            old_tau = tau

            if chain_long_enough and tau_stable:
                print(f"{choice}: converged at step {it}")
                break

    # choose burn-in / thinning
    try:
        tau = sampler.get_autocorr_time(tol=0)
        burnin = int(2 * np.max(tau))
        thin = int(0.5 * np.min(tau))
    except Exception:
        tau = None
        burnin = sampler.iteration // 3
        thin = 1

    flat_samples = sampler.get_chain(discard=burnin, thin=thin, flat=True)

    return {
        "choice": choice,
        "sampler": sampler,
        "flat_samples": flat_samples,
        "burnin": burnin,
        "thin": thin,
        "tau": tau,
        "autocorr_history": autocorr_history,
        "initial": initial,
        "prior_mu": prior_mu.copy(),
        "prior_sigma": prior_sigma.copy(),
        "b_mu": b_mu,
        "b_sig": b_sig,
        "initial_positions": pos.copy()
        
    }

# -----------------------------------
# COMPUTATION 
# -----------------------------------

#RUN MCMC for each planet in the list
if __name__ == "__main__":
    try:
        multiprocessing.set_start_method("fork")
    except RuntimeError:
        pass
    os.environ["OMP_NUM_THREADS"] = "1"
    
    # list of planets you want to fit
    planet_list = archive_data.index.drop_duplicates().tolist()
    # planet_list = [ "GJ_367_b"]

    # setting up for saving results, not just plots 
    results_dir = "mstar_alldatapresent/results/sqexp2/all_tightpriorP"
    corner_dir = os.path.join(results_dir, "cornerplots")
    folded_dir = os.path.join(results_dir, "foldedmodelplots")
    summary_dir = os.path.join(results_dir, "summaries")
    posterior_dir = os.path.join(results_dir, "posteriors")
    hist_dir = os.path.join(results_dir, "prior_posterior_histograms")
    diagnostics_dir = os.path.join(results_dir, "diagnostics")
       
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(corner_dir, exist_ok=True)
    os.makedirs(folded_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    os.makedirs(posterior_dir, exist_ok=True)
    os.makedirs(hist_dir, exist_ok=True)
    os.makedirs(diagnostics_dir, exist_ok=True)
    
    # store all outputs here
    fit_results = {}
    failed_planets = {}
    summary_rows = []

    for choice in planet_list:
        print(f"\n--- Running {choice} ---")

        try:
            result = fit_one_planet(
                choice=choice,
                planet_priors=planet_priors,
                tess_data=tess_data,
                archive_data=archive_data
            )

            fit_results[choice] = result

            summary = summarise_fit(result)
            summary["planet"] = choice
            summary["fit_status"] = "Success"
            summary["plot_status"] = "Not attempted"
            summary["plot_error"] = ""

        except Exception as e:
            failed_planets[choice] = str(e)

            fail_row = {
                "planet": choice,
                "fit_status": "Failed",
                "plot_status": "Not attempted",
                "plot_error": "",
                "error": str(e)
            }
            summary_rows.append(fail_row)

            pd.DataFrame(summary_rows).to_csv(
                os.path.join(results_dir, "fit_summary.csv"),
                index=False
            )

            pd.DataFrame([
                {"planet": planet, "error": err}
                for planet, err in failed_planets.items()
            ]).to_csv(
                os.path.join(results_dir, "failed_planets.csv"),
                index=False
            )

            print(f"{choice}: FIT FAILED -> {e}")
            continue

        try:
            tic_id = get_tic_id(choice, archive_data)
            lc_stitched = tuple_to_lightcurve(tess_data[tic_id])

            make_corner_plot(
                result,
                outdir=corner_dir,
                filename=f"{choice}_corner_plot.png",
                show=False
            )
            make_folded_model_plot(
                result,
                lc_stitched,
                outdir=folded_dir,
                filename=f"{choice}_folded_model.png",
                show=False
            )
            make_log_prob_plot(
                result,
                outdir=diagnostics_dir,
                filename=f"{choice}_log_prob_traces.png",
                show=False
            )

            make_chain_trace_plot(
                result,
                outdir=diagnostics_dir,
                filename=f"{choice}_chain_traces.png",
                show=False
            )

            make_autocorr_history_plot(
                result,
                outdir=diagnostics_dir,
                filename=f"{choice}_autocorr_history.png",
                show=False
            )
            make_prior_posterior_hist_plot(
                result,
                outdir=hist_dir,
                filename=f"{choice}_prior_posterior_histograms.png",
                show=False
            )
            print_autocorr_diagnostics(result)
            
            summary["plot_status"] = "Success"
            summary["plot_error"] = ""

        except Exception as e:
            summary["plot_status"] = "Failed"
            summary["plot_error"] = str(e)
            print(f"{choice}: plotting FAILED -> {e}")

        pd.DataFrame([summary]).to_csv(
            os.path.join(summary_dir, f"{choice}_summary.csv"),
            index=False
        )

        samples = result["flat_samples"]
        samples_df = pd.DataFrame(
            samples,
            columns=["period", "t0", "rp", "a", "q1", "q2", "inc", "ecc", "w"]
        )
        samples_df.to_csv(
            os.path.join(posterior_dir, f"{choice}_samples.csv"),
            index=False
        )

        # Save full sampler chain and result as pickle
        with open(os.path.join(posterior_dir, f"{choice}_result.pkl"), "wb") as f:
            pickle.dump(result, f)

        summary_rows.append(summary)
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(results_dir, "fit_summary.csv"),
            index=False
        )
print("\n--- All fits completed ---")