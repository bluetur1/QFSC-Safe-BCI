"""
Standalone downloader for the two public human electrophysiological benchmarks:
1. PhysioNet EEGMAT (36 subjects, 19-ch EEG + 1-ch ECG @ 500 Hz)
2. BNCI2014-001 / BCI Competition IV Dataset 2a (9 subjects x 2 days, 22-ch EEG + 3-ch EOG @ 250 Hz)

Usage:
    python scripts/download_datasets.py
"""
import os
import urllib.request

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EEGMAT_DIR = os.path.join(PROJ, "data", "eegmat")
BNCI_DIR = os.path.join(PROJ, "data", "bnci2014_001")


def download_file(url: str, dst: str) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"Downloading {os.path.basename(dst)} ...")
    urllib.request.urlretrieve(url, dst)


def download_eegmat() -> None:
    base = "https://physionet.org/files/eegmat/1.0.0"
    os.makedirs(EEGMAT_DIR, exist_ok=True)
    for sid in range(36):
        for suffix in ("1", "2"):
            fname = f"Subject{sid:02d}_{suffix}.edf"
            download_file(f"{base}/{fname}", os.path.join(EEGMAT_DIR, fname))
    print(f"[OK] PhysioNet EEGMAT ready in {EEGMAT_DIR} (72 EDF files).")


def download_bnci2014_001() -> None:
    base = "http://bnci-horizon-2020.eu/database/data-sets/001-2014"
    os.makedirs(BNCI_DIR, exist_ok=True)
    for sid in range(1, 10):
        for sess in ("T", "E"):
            fname = f"A0{sid}{sess}.mat"
            download_file(f"{base}/{fname}", os.path.join(BNCI_DIR, fname))
    print(f"[OK] BNCI2014-001 ready in {BNCI_DIR} (18 MAT files).")


if __name__ == "__main__":
    download_eegmat()
    download_bnci2014_001()
    print("All public datasets downloaded successfully.")
