import argparse
from pathlib import Path
from plot_fil import plot_fil
import matplotlib.pyplot as plt

def main(base_dir: str):
    base_path = Path(base_dir)

    if not base_path.exists():
        print(f"❌ Error: {base_dir} does not exist.")
        return

    # Iterate over all subdirectories inside base_dir
    for subdir in base_path.iterdir():
        if subdir.is_dir():
            input_fil = subdir / "PC_beam_RFI_Mitigated.fil"
            output_png = subdir / "PC_beam_RFI_Mitigated.fil.png"
            input_ts = subdir

            if input_fil.exists():
                if output_png.exists():
                    print(f"⚠️  Skipping {subdir}, : {output_png.name} already exists.")
                else:
                    print(f"▶️  Processing {subdir} ...")
                    plot_fil(str(input_fil), str(input_ts), 1, 0)
                    plt.close()
            else:
                print(f"⚠️  Skipping {subdir}, no {input_fil.name} found.")

    print("✅ DYNAMIC SPECT PLOTTING: All subdirectories processed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process all subdirectories containing PC_beam_RFI_Mitigated.fil"
    )
    parser.add_argument("base_dir", help="Path to the base directory containing RawVisi subdirectories")
    args = parser.parse_args()

    main(args.base_dir)

