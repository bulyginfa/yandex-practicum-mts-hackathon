
from pathlib import Path
import zipfile


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "Shanghai-Telcome-Six-Months-DataSet.zip"


def inspect_archive():
    """Inspect the dataset archive without extracting files."""

    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {ZIP_PATH}")

    print("=" * 60)
    print("MTS TELECOM HACKATHON")
    print("Dataset inspection")
    print("=" * 60)

    print(f"\nArchive: {ZIP_PATH.name}")
    print(f"Archive size: {ZIP_PATH.stat().st_size / 1024**2:.2f} MB")

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        files = [
            file for file in archive.infolist()
            if not file.is_dir()
        ]

        print(f"\nTotal files: {len(files)}")
        print("\nArchive contents:")

        total_size = 0

        for i, file in enumerate(files, start=1):
            size_mb = file.file_size / 1024**2
            total_size += file.file_size

            print(f"{i:02d}. {file.filename} | {size_mb:.2f} MB")

        print(f"\nUncompressed size: {total_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    inspect_archive()
