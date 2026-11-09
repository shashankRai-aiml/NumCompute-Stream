"""Build data/adelaide_weather_stream.csv from the original weatherAUS.csv.

Source: Australian Bureau of Meteorology daily observations, as packaged in
the Kaggle "Rain in Australia" (weatherAUS) dataset. Keeps every Adelaide day
with a known RainTomorrow label, in date order (so reading the file top to
bottom is a natural stream), and writes missing values ("NA") as empty cells.

Usage:
    python data/make_adelaide_stream.py path/to/weatherAUS.csv
"""

import csv
import sys
from pathlib import Path

COLUMNS = [
    "Date", "MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "Humidity9am",
    "Humidity3pm", "Pressure9am", "Pressure3pm", "Temp9am", "Temp3pm",
    "WindGustDir", "RainToday", "RainTomorrow",
]


def main(src):
    out = Path(__file__).with_name("adelaide_weather_stream.csv")
    with open(src, newline="", encoding="utf-8") as fin:
        rows = [r for r in csv.DictReader(fin)
                if r["Location"] == "Adelaide" and r["RainTomorrow"] not in ("", "NA")]
    rows.sort(key=lambda r: r["Date"])
    with open(out, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout, lineterminator="\n")
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow(["" if r[c] == "NA" else r[c] for c in COLUMNS])
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python data/make_adelaide_stream.py path/to/weatherAUS.csv")
    main(sys.argv[1])