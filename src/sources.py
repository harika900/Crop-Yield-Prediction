"""Optional rebuild of the three raw extracts from a fixed G2F 2024 mirror."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
from io import BytesIO
import gzip
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
BASE = ("https://raw.githubusercontent.com/ldcesilva/GxE4GoodY/"
        "2fa148da3038b803ef353536ca77b8ae48db42f0/Data/Challenge2024/Training_data/")
SOURCES = {
    "trials": ("1_Training_Trait_Data_2014_2023.csv",
               "1fa80d33b702e645954778b1fb375ecd1d83478822e0b2583cab175debc8cb66",
               ["Env", "Year", "Date_Planted", "Date_Harvested", "Yield_Mg_ha"]),
    "soil": ("3_Training_Soil_Data_2015_2023.csv",
             "1ca108c012410b4d13acd45602d17004f3bccfb8908ccd78d7052b04a7f55050",
             ["Env", "Year", "Date Reported", "1:1 Soil pH", "Nitrate-N ppm N",
              "Mehlich P-III ppm P", "Potassium ppm K", "Organic Matter LOI %", "Texture"]),
    "weather": ("4_Training_Weather_Data_2014_2023_full_year.csv",
                "f9655f9db6df859cbd79b9be3ecead2c9229ad179b72a0292fd82d100e77865a",
                ["Env", "Date", "RH2M", "T2M_MAX", "T2M", "PRECTOTCORR"]),
}


def extract(name, raw_bytes):
    _, digest, cols = SOURCES[name]
    if sha256(raw_bytes).hexdigest() != digest:
        raise ValueError(f"Unexpected source checksum for {name}")
    data = pd.read_csv(BytesIO(raw_bytes), encoding="latin1", usecols=cols, dtype=str)
    csv = data[cols].to_csv(index=False, lineterminator="\n").encode("utf8")
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.csv.gz").write_bytes(gzip.compress(csv, mtime=0))


if __name__ == "__main__":
    for key, (filename, _, _) in SOURCES.items():
        print("Fetching", filename)
        with urlopen(BASE + filename, timeout=120) as response:
            extract(key, response.read())
