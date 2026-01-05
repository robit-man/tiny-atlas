#!/usr/bin/env python3
"""Pack a baked latent atlas directory into a single SQLite DB.

This is a convenience step for distribution and random access.

Input bundle-dir layout (from bake_latent_atlas.py):
  bundle_latents/
    meta.json
    tiles_hgt/<tile_id>.npz          (HGT mode; tile_id like N50W123.hgt)
    tiles_zxy/z/x/y.npz              (Terrarium mode; tile_id like z/x/y)

This packer stores:
  - meta.json in a `meta` table under key 'meta.json'
  - each tile NPZ blob in a `tiles` table keyed by tile_id (NO .npz suffix)

Backwards compat:
  - accepts --out-db (original) or --out-sqlite (alias)
  - if --mode omitted, it is inferred from bundle-dir/meta.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
from pathlib import Path
from typing import Iterable, Tuple


def _read_meta(bundle_dir: Path) -> dict:
    p = bundle_dir / "meta.json"
    if not p.is_file():
        raise FileNotFoundError(f"meta.json not found in bundle-dir: {bundle_dir}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _infer_mode(meta: dict) -> str:
    mode = str(meta.get("mode", "")).strip().lower()
    if mode in ("hgt", "terrarium"):
        return mode
    # Some older meta might not have 'mode'
    # Heuristic: look for tiles_hgt/ or tiles_zxy/
    raise ValueError(f"Could not infer mode from meta.json (mode={meta.get('mode')!r}). Please pass --mode.")


def _iter_npz_paths(bundle_dir: Path, mode: str, pattern: str) -> Iterable[Tuple[str, Path]]:
    if mode == "hgt":
        tiles_dir = bundle_dir / "tiles_hgt"
        if not tiles_dir.is_dir():
            raise FileNotFoundError(f"Expected tiles_hgt/ in {bundle_dir}")
        for p in tiles_dir.glob(pattern):
            if not p.is_file():
                continue
            # tile_id should be like N50W123.hgt (strip .npz)
            tile_id = p.name
            if tile_id.endswith(".npz"):
                tile_id = tile_id[:-4]
            yield tile_id, p
    elif mode == "terrarium":
        tiles_dir = bundle_dir / "tiles_zxy"
        if not tiles_dir.is_dir():
            raise FileNotFoundError(f"Expected tiles_zxy/ in {bundle_dir}")
        # pattern applies to leaves; default '**/*.npz'
        for p in tiles_dir.rglob(pattern):
            if not p.is_file():
                continue
            rel = p.relative_to(tiles_dir).as_posix()
            if rel.endswith(".npz"):
                rel = rel[:-4]
            tile_id = rel  # z/x/y
            yield tile_id, p
    else:
        raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", required=True, help="Directory produced by bake_latent_atlas.py")
    ap.add_argument("--out-db", required=False, help="Output sqlite path (recommended .sqlite or .db)")
    ap.add_argument("--out-sqlite", required=False, help="Alias for --out-db")
    ap.add_argument("--glob", default="*.npz", help="Glob for tiles_hgt (default: *.npz). For terrarium use **/*.npz")
    ap.add_argument("--mode", choices=["hgt", "terrarium"], required=False, help="If omitted, inferred from meta.json")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite output DB if it exists")
    ap.add_argument("--commit-every", type=int, default=2500, help="Commit batch size (default 2500)")
    args = ap.parse_args()

    bundle_dir = Path(args.bundle_dir)
    out_db = args.out_db or args.out_sqlite
    if not out_db:
        raise SystemExit("pack_latent_sqlite.py: error: missing --out-db (or --out-sqlite alias)")
    out_db = Path(out_db)

    meta = _read_meta(bundle_dir)
    mode = args.mode or _infer_mode(meta)

    if mode == "terrarium" and args.glob == "*.npz":
        # In terrarium we want deep recursion by default
        pattern = "*.npz"
        # We'll still do rglob, so '*.npz' is fine; keep it.
    else:
        pattern = args.glob

    if out_db.exists():
        if not args.overwrite:
            raise SystemExit(f"Output DB already exists: {out_db} (use --overwrite to replace)")
        out_db.unlink()

    out_db.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(out_db))
    try:
        cur = con.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA temp_store=MEMORY;")
        cur.execute("PRAGMA mmap_size=268435456;")  # 256MB

        cur.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        cur.execute("CREATE TABLE IF NOT EXISTS tiles (tile_id TEXT PRIMARY KEY, blob BLOB NOT NULL);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_tiles_tile_id ON tiles(tile_id);")
        # Store meta.json + mode
        cur.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("meta.json", json.dumps(meta)))
        cur.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("mode", mode))
        con.commit()

        n = 0
        for tile_id, p in _iter_npz_paths(bundle_dir, mode, pattern):
            blob = p.read_bytes()
            cur.execute("INSERT OR REPLACE INTO tiles(tile_id, blob) VALUES(?, ?)", (tile_id, sqlite3.Binary(blob)))
            n += 1
            if (n % args.commit_every) == 0:
                con.commit()
                print(f"[pack] wrote {n:,} tiles...")

        con.commit()
        print(f"[pack] done: {n:,} tiles -> {out_db}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
