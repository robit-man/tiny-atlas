#!/usr/bin/env python3
import argparse
from regions import build_region_index, save_region_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geojson-root", default="elevation_model/geojson")
    ap.add_argument("--out", default="elevation_model/regions_index.json")
    args = ap.parse_args()

    idx = build_region_index(args.geojson_root)
    save_region_index(idx, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
