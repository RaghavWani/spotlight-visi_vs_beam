#!/bin/bash

BASE_DIR=$1

for subdir in "$BASE_DIR"/*/; do
    shopt -s nullglob
    fitsfiles=("$subdir"/*-image.fits)
    shopt -u nullglob

    if [ ${#fitsfiles[@]} -eq 0 ]; then
        echo "Skipping $(basename "$subdir") : Imaging pipeline failed to run as no *-image.fits file found"
        continue
    fi

    for fitsfile in "$subdir"/*-image.fits; do
        pngfile="${fitsfile%.fits}.png"

        if [[ -f "$pngfile" ]]; then
            echo "⚠️ Skipping $subdir : PNG already exists"
        else
            echo "▶️  Processing $subdir ..."
            python fits_plot.py "$fitsfile"
        fi
    done
done

echo "✅ FITS PLOTTING: All subdirectories processed."

