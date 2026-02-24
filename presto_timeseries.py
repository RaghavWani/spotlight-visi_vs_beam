######################################################################
# Burst ToA offset estimation between SPOTLIGHT and Visibility beams
# Optional GWB comparison
# Publication-ready plotting using SciencePlots - Used in Technical report
#
# Updated: 24 Feb 2026; Raghav Wani
######################################################################

import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from astropy.time import Time
import scienceplots
import os, warnings

plt.style.use(['science', 'no-latex'])

def Znormalize_ts(ts): # Z-normalization
    ts = np.asarray(ts)
    if np.std(ts) == 0:
        return ts
    return (ts - np.mean(ts)) / np.std(ts)

def Rnormalize_ts(ts): # range normalization
    return (ts - min(ts)) / (max(ts) - min(ts))

def find_time_lag(ts1, ts2, dt):
    n = min(len(ts1), len(ts2))
    ts1 = Znormalize_ts(ts1[:n])
    ts2 = Znormalize_ts(ts2[:n])

    corr = np.correlate(ts1, ts2, mode="full")
    lags = np.arange(-n + 1, n) * dt
    lag = lags[np.argmax(np.abs(corr))]
    return lag, corr, lags

def load_timeseries(file_path):
    if file_path is None:
        return None
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found.")
    return np.fromfile(file_path, dtype=np.float32)


def plot_full_timeseries(t1, ts1, t2, ts2, t3, ts3, src, band, directory):
    # t1 = spotlight (longer)
    # t2 = visibility (shorter)

    visi_len = t2[-1] - t2[0]
    
    # Full timeseries plot with both data overlaid
    fig, ax = plt.subplots(figsize=(10, 6)) 
    ts1_norm = Znormalize_ts(ts1)
    ts2_norm = Znormalize_ts(ts2)
    ts3_norm = Znormalize_ts(ts3) if ts3 is not None else None
    
    ax.plot(t3, ts3_norm, color="#16721F", lw=0.6, label="GWB's PC beam", rasterized=True) if ts3_norm is not None else print("Skipping GWB..")
    ax.plot(t1, ts1_norm, color='#D55E00', lw=0.6, 
            label="SPOTLIGHT's PC beam", rasterized=True)  
    ax.plot(t2, ts2_norm, color='#0072B2', lw=0.6, 
            label="Visibility PC beam", rasterized=True)   
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Normalized Intensity (a.u.)", fontsize=12)
    ax.set_title(f"Dedispersed timeseries from PC beam data\n{src}, Band {band}", fontsize=18)
    ax.legend(frameon=True, fontsize=10, loc='best', framealpha=0.9)
    ax.grid(True, which='major', linestyle='-', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', which='major', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{directory}/full_ts_both.png', dpi=300)
    plt.show()
    
    # Cropped version of full timeseries plot with both data overlaid
    fig, ax = plt.subplots(figsize=(10, 6))
    ts1_norm = Znormalize_ts(ts1)
    ts2_norm = Znormalize_ts(ts2)
    
    ax.plot(t3, ts3_norm, color="#16721F", lw=0.6, label="GWB's PC beam", rasterized=True) if ts3_norm is not None else print("Skipping GWB..")
    ax.plot(t1, ts1_norm, color='#D55E00', lw=0.6, 
            label="SPOTLIGHT's PC beam", rasterized=True)
    ax.plot(t2, ts2_norm, color='#0072B2', lw=0.6, 
            label="Visibility PC beam", rasterized=True)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Normalized Intensity (a.u.)", fontsize=12)
    ax.set_title(f"Dedispersed timeseries from PC beam data\n{src}, Band {band}", fontsize=18)
    ax.legend(frameon=True, fontsize=10, loc='best', framealpha=0.9)
    ax.grid(True, which='major', linestyle='-', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', which='major', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlim(t2[0]- 0.5*visi_len, t2[-1] + 0.5*visi_len)
    fig.tight_layout()
    fig.savefig(f'{directory}/full_ts_both_cropped.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_cropped_overlap(t1, ts1, t2, ts2, t3, ts3, src, band, directory, crop_start = None, crop_end = None):
    """
    Plot overlapping time window comparison between SPOTLIGHT, Visibility and GWB (if provided) data.
    
    """
    # t1 = spotlight
    # t2 = visibility
    # t3 = gwb
    
    # Determine cropping limits
    if crop_start is not None and crop_end is not None:
        start = crop_start
        end = crop_end
    elif crop_start is not None:
        start = crop_start
        end = min(t1[-1], t2[-1])
    elif crop_end is not None:
        start = max(t1[0], t2[0])
        end = crop_end
    else:
        # No manual limits - find true overlapping time window
        start = max(t1[0], t2[0])
        end = min(t1[-1], t2[-1])

    # Validate cropping limits
    if start >= end:
        raise ValueError(f"Invalid cropping limits: start ({start}) >= end ({end})")
    
    data_start = max(t3[0], t2[0]) if t3 is not None else max(t1[0], t2[0])
    data_end = min(t3[-1], t2[-1]) if t3 is not None else min(t1[-1], t2[-1])
    
    if crop_start is not None and (crop_start < data_start or crop_start > data_end):
        warnings.warn(f"crop_start={crop_start} is outside data range [{data_start}, {data_end}]. "
                      "Clipping to data range.")
        start = max(crop_start, data_start)
    
    if crop_end is not None and (crop_end < data_start or crop_end > data_end):
        warnings.warn(f"crop_end={crop_end} is outside data range [{data_start}, {data_end}]. "
                      "Clipping to data range.")
        end = min(crop_end, data_end)

    # Apply masks for cropping
    mask1 = (t1 >= start) & (t1 <= end)
    mask2 = (t2 >= start) & (t2 <= end)
    mask3 = (t3 >= start) & (t3 <= end) if t3 is not None else None
    
    t1c, ts1c = t1[mask1], ts1[mask1]
    t2c, ts2c = t2[mask2], ts2[mask2]
    if ts3 is not None:
        t3c, ts3c = t3[mask3], ts3[mask3]
    
    # Check if masks are not empty
    if len(t1c) == 0 or len(t2c) == 0:
        raise ValueError("No overlapping data after applying cropping limits.")

    if ts3 is not None:    
        fig, ax = plt.subplots(3, 1, sharex=True, figsize=(8, 5))
        axis = False
    else:
        fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
        axis = True
    
    # Top panel: SPOTLIGHT data
    ax[0].plot(t1c, ts1c, lw=0.6, color='#D55E00', label="SPOTLIGHT PC beam", rasterized=True)
    ax[0].set_ylabel("Intensity (a.u.)", fontsize=12)
    ax[0].set_title(f"{src}, Band {band}", fontsize=15)
    ax[0].ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax[0].tick_params(axis='both', which='major', labelsize=8)
    ax[0].legend(frameon=True, fontsize=10, loc='best', framealpha=0.9)
    ax[0].grid(True, which='major', linestyle='-', alpha=0.3, linewidth=0.5)
    ax[0].set_axisbelow(True)
    ax[0].spines['top'].set_visible(False)
    ax[0].spines['right'].set_visible(False)
    
    # Bottom panel: Visibility data
    ax[1].plot(t2c, ts2c, lw=0.6, color='#0072B2', label="Visibility PC beam", rasterized=True)
    ax[1].set_ylabel("Intensity (a.u.)", fontsize=12)
    if axis is not False: 
        ax[1].set_xlabel("Time (s)", fontsize=12) 
    ax[1].ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax[1].tick_params(axis='both', which='major', labelsize=8)
    ax[1].legend(frameon=True, fontsize=10, loc='best', framealpha=0.9)
    ax[1].grid(True, which='major', linestyle='-', alpha=0.3, linewidth=0.5)
    ax[1].set_axisbelow(True)
    ax[1].spines['top'].set_visible(False)
    ax[1].spines['right'].set_visible(False)
    
    if ts3 is not None:
        ax[2].plot(t3c, ts3c, lw=0.6, color='#16721F', label="GWB PC beam", rasterized=True)
        ax[2].set_ylabel("Intensity (a.u.)", fontsize=12)
        ax[2].set_xlabel("Time (s)", fontsize=12)
        ax[2].ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
        ax[2].tick_params(axis='both', which='major', labelsize=8)
        ax[2].legend(frameon=True, fontsize=10, loc='best', framealpha=0.9)
        ax[2].grid(True, which='major', linestyle='-', alpha=0.3, linewidth=0.5)
        ax[2].set_axisbelow(True)
        ax[2].spines['top'].set_visible(False)
        ax[2].spines['right'].set_visible(False)
    
    fig.suptitle("Burst ToA Offset Comparison", fontsize=18, y=0.98)
    fig.tight_layout()
    fig.subplots_adjust( hspace=0.15)
    plt.xlim(t1c[0], t1c[-1])
    fig.savefig(f'{directory}/subplot.png', dpi=300)
    plt.show()
    return ts1c, ts2c

def plot_correlation(ts1, ts2, dt, directory, crop_start=None, crop_end=None):
    """
    Plot cross-correlation between SPOTLIGHT and Visibility timeseries.
    
    """    
    lag, corr, lags = find_time_lag(ts1, ts2, dt)
    time_samples = lag/dt
    
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    RESET = "\033[0m"
    
    msg1 = f"Estimated time lag: {lag*1000:.4f} ms"
    msg2 = f"Equivalent to {abs(time_samples)} timesamples"
    line = "─" * len(msg2)
    diff = " " * abs(len(msg2)-len(msg1))
    print(f"\n{CYAN}┌{line}┐")
    print(f"│{YELLOW}{msg1}{CYAN}{diff}│")
    print(f"│{YELLOW}{msg2}{CYAN}│")
    print(f"└{line}┘{RESET}")    

    # Apply cropping if limits provided
    if crop_start is not None or crop_end is not None:
        start_lag = crop_start if crop_start is not None else np.min(lags)
        end_lag = crop_end if crop_end is not None else np.max(lags)
        
        crop_mask = (lags >= start_lag) & (lags <= end_lag)
        lags_plot = lags[crop_mask]
        corr_plot = corr[crop_mask]
    else:
        lags_plot = lags
        corr_plot = corr

    # Determine title based on lag direction
    if lag >= 0:
        title_text = "Visibility lags SPOTLIGHT"
    else:
        title_text = "Visibility leads SPOTLIGHT"

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lags_plot, corr_plot, lw=0.6, color='#333333', rasterized=True)
    ax.axvline(lag, linestyle="--", color="#C05E14", lw=0.8, 
               label=f"$\\tau$ = {lag*1000:.4f} ms")
    ax.set_xlabel("Lag (s)", fontsize=10)
    ax.set_ylabel("Cross-correlation", fontsize=10)
    ax.set_title(f"{title_text} by {abs(np.round(time_samples,3))} sample(s)", fontsize=11)
    
    ax.legend(frameon=True, fontsize=8, loc='best', framealpha=0.9)
    ax.grid(True, which='major', linestyle='-', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.suptitle("Correlation between SPOTLIGHT and Visibility", fontsize=15, y=0.98)
    ax.tick_params(axis='both', which='major', labelsize=8)
    ax.ticklabel_format(style='sci', axis='both', scilimits=(0, 0))
    fig.tight_layout()
    fig.savefig(f'{directory}/correlation.png', dpi=300, bbox_inches='tight')    
    plt.show()

def main():

    parser = argparse.ArgumentParser(
        description="Burst ToA offset between SPOTLIGHT and Visibility beams"
    )

    parser.add_argument("--spotlight_pc", type=Path, required=True)
    parser.add_argument("--visi_pc", type=Path, required=True)
    parser.add_argument("--gwb_pc", type=Path, default=None)
    parser.add_argument("--spotlight_mjd", type=float, required=True)
    parser.add_argument("--visi_unix", type=float, required=True)
    parser.add_argument("--gwb_mjd", type=float, default=None)
    parser.add_argument("--src_name", type=str, required=True)
    parser.add_argument("--band", type=int, required=True)
    parser.add_argument("--dt", type=float, default=1.31072e-3)
    parser.add_argument("--gwb_dt", type=float, default=0.16384e-3)
    parser.add_argument("--crop_start", type=float)
    parser.add_argument("--crop_end", type=float)

    args = parser.parse_args()
    directory = os.path.dirname(args.spotlight_pc)

    # Load data
    spotlight_ts = load_timeseries(args.spotlight_pc)
    visi_ts = load_timeseries(args.visi_pc)
    gwb_ts = load_timeseries(args.gwb_pc) if args.gwb_pc else None
    
    # Time conversion
    spotlight_t0 = Time(args.spotlight_mjd, format='mjd').unix
    # spotlight_t0 = args.spotlight_mjd
    visi_mjd = Time(args.visi_unix, format='unix').mjd
    visi_t0 = Time(visi_mjd, format='mjd').unix
    # visi_t0 = visi_mjd
    gwb_t0 = Time(args.gwb_mjd, format='mjd').unix if args.gwb_pc else None
    
    
    t_spot = spotlight_t0 + np.arange(len(spotlight_ts)) * args.dt
    t_visi = visi_t0 + np.arange(len(visi_ts)) * args.dt
    t_gwb = gwb_t0 + np.arange(len(gwb_ts)) * args.gwb_dt if args.gwb_pc else None
    t_visi -= t_spot[0]
    if args.gwb_pc:
         t_gwb -= t_spot[0]
    else: None
    t_spot -= t_spot[0]
    
    
    msg_long = f"""
    Source name: {args.src_name}
    Band: {args.band}
    Spotlight ts data shape: {spotlight_ts.shape}
    Visibility ts data shape: {visi_ts.shape}
    GWB ts data shape: {gwb_ts.shape if args.gwb_pc else None}
    SPOTLIGHT start MJD: {args.spotlight_mjd}
    Visibility start MJD: {visi_mjd}
    GWB start MJD: {args.gwb_mjd if args.gwb_pc else None}
    Start time offset (Spotlight - GWB): {(spotlight_t0 - gwb_t0) if args.gwb_pc else None}
    Start time offset (Spotlight - Visibility): {spotlight_t0 - visi_t0} seconds
    Assuming SPOTLIGHT and Visibility sampling time is {args.dt} sec, while for GWB is {args.gwb_dt} sec"""
    
    WHITE = "\033[97m"
    CYAN = "\033[96m"
    RESET = "\033[0m"
    line = "─" *101
    print(f"\n{CYAN}┌{line}┐")
    print(f"│{WHITE}{msg_long}{CYAN}│")
    print(f"└{line}┘{RESET}")
    
    
    # ------------------ PLOTS ------------------
    plot_full_timeseries(t_spot, spotlight_ts,
                         t_visi, visi_ts,
                         t_gwb, gwb_ts,
                         args.src_name, args.band, directory)
    ts1c, ts2c = plot_cropped_overlap(t_spot, spotlight_ts, t_visi, visi_ts, t_gwb, gwb_ts,
                                      args.src_name, args.band, directory, args.crop_start, args.crop_end)
    plot_correlation(ts1c, ts2c, args.dt, directory)

if __name__ == "__main__":
    main()