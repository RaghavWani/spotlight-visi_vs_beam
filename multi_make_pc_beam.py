###########################################################
# Python script to make PC beam from dumped visibility data.
# It runs two python codes:
# 	make_pc_beam.py --> converts Raw visi data to dat file
#	dat_to_beam.py --> converts dat file to filterbank file
#
# Usage:
#       python multi_make_pc_beam.py /path/to/RawVisi
# eg: python multi_make_pc_beam.py /lustre_scratch/spotlight/data/POLCAL_20250911_021107/RawVisi
#
# Last Update: 20th Sept 2025; Raghav Wani
###########################################################

import os
import sys
import subprocess

# -------------------------
# Utility function
# -------------------------
def parse_svfits_par(path):
    """Return (ant, band, freq_start, freq_end) from svfits_par.txt"""
    ant = None
    burst_freq = None

    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("ANTMASK"):
                # Example: ANTMASK         1073741823! all 30 antennas
                ant = int(line.split()[1].split("!")[0])
            elif line.startswith("BURST_FREQ"):
                # Example: BURST_FREQ      749975585.9375! ...
                burst_freq = float(line.split()[1].split("!")[0])

    if ant is None:
        raise ValueError(f"ANTMASK not found in {path}")
    if burst_freq is None:
        raise ValueError(f"BURST_FREQ not found in {path}")

    # Decide band from burst_freq
    f_mhz = burst_freq / 1e6
    if abs(f_mhz - 300) < 50:
        band = 3
        freq_start, freq_end = 500e6, 300e6
    elif abs(f_mhz - 750) < 100:
        band = 4
        freq_start, freq_end = 550e6, 750e6
    elif abs(f_mhz - 1450) < 100:
        band = 5
        freq_start, freq_end = 1460e6, 1260e6
    else:
        raise ValueError(f"Unknown burst freq {burst_freq} Hz in {path}")

    return ant, band, freq_start, freq_end


# -------------------------
# Main pipeline
# -------------------------
if len(sys.argv) < 2:
    print("Usage: run_pipeline.py BASE_DIR")
    sys.exit(1)

BASE_DIR = sys.argv[1]
input_fil = "/lustre_archive/spotlight/raghav/BM_dummy.fil"

for subdir in sorted(os.listdir(BASE_DIR)):
    full_subdir = os.path.join(BASE_DIR, subdir)
    if not os.path.isdir(full_subdir):
        continue

    svfits_par = os.path.join(full_subdir, "svfits_par.txt")
    if not os.path.isfile(svfits_par):
        print(f"❌ No svfits_par.txt in {subdir}, skipping")
        continue

    try:
        ant, band, freq_start, freq_end = parse_svfits_par(svfits_par)
    except Exception as e:
        print(f"❌ Error parsing {subdir}: {e}")
        continue

    # make_pc_beam.py
    output_file = os.path.join(full_subdir, "22ant.dat")
    if os.path.exists(output_file):
        print(f"⚠️  Skipping make_pc_beam for {subdir} (22ant.dat exists)")
    else:
        print(f"▶️  Running make_pc_beam.py ")
        cmd = [
            "python3", "make_pc_beam.py",
            "-f", os.path.join(full_subdir, "Visi-R*.raw"),
            "--freq-start", str(int(freq_start)),
            "--freq-end", str(int(freq_end)),
            "--channels", "4096",
            "--output", output_file,
            "--antmask", str(ant),
            "--no-bandpass",
            "--no-baseline",
        ]
        print("   ", " ".join(cmd))
        subprocess.run(" ".join(cmd), shell=True, check=False)

    # dat_to_beam.py
    print(f"▶️  Running dat_to_beam.py ")
    cmd = [
        "python3", "dat_to_beam.py",
        "-d", output_file,
        "-f", input_fil,
        "-o", full_subdir,
        "-b", str(band),
    ]
    print("   ", " ".join(cmd))
    subprocess.run(cmd, check=False)

print("✅ All subdirectories processed.")

