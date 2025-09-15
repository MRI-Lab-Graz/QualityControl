#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch-Plot für BIDS-Physio mit einheitlichem Ausgabeverzeichnis (rawdata/PHYSIO):
- Du gibst NUR den rawdata-Ordner an.
- Es werden alle Dateien unter sub-*/ses-1/func/*_physio.tsv.gz gefunden.
- Entpackte .tsv **und** erzeugte .png landen unter: rawdata/PHYSIO/<relativer/pfad/>
  (die Unterordner-Struktur wird gespiegelt).
- Samplingfrequenz ist FIX: fs=400 Hz (wie gewünscht).
- Fallunterscheidung für Spaltenanzahl je Datei:
    * Wenn die TSV **2 Spalten** hat: 1. Spalte = Resp, 2. Spalte = Pulse.
    * Wenn die TSV **>= 5 Spalten** hat: 4. Spalte (Index 3) = Resp, 5. Spalte (Index 4) = Pulse.
    * Andernfalls Fehler.

Beispiele:
  python plot_bids_physio_to_physio_dir_v2.py /path/to/rawdata
  python plot_bids_physio_to_physio_dir_v2.py /path/to/rawdata --max-seconds 120 --ds 4 --show
  python plot_bids_physio_to_physio_dir_v2.py /path/to/rawdata --force-extract
"""

#stay hydrated boyz!

import argparse
import gzip
import json
import os
import re
import sys
from glob import glob
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FS = 400.0  # fixe Samplingfrequenz in Hz


def sidecar_for(tsv_or_gz: str) -> str:
    return re.sub(r"\.tsv(\.gz)?$", ".json", tsv_or_gz)


def read_start_time(src_gz_path: str) -> float:
    """Liest StartTime aus der Sidecar-JSON neben der .tsv.gz, falls vorhanden. Sonst 0.0."""
    js = sidecar_for(src_gz_path)
    if os.path.exists(js):
        try:
            with open(js, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return float(meta.get("StartTime", 0.0) or 0.0)
        except Exception:
            return 0.0
    return 0.0


def ensure_dirs(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def physio_output_paths(raw_root: str, gz_path: str) -> Tuple[str, str]:
    """
    Spiegel den relativen Pfad unter rawdata/PHYSIO.
    Gibt (tsv_out_path, png_out_path) zurück.
    """
    rel = os.path.relpath(gz_path, raw_root)  # z.B. sub-01/ses-1/func/file_physio.tsv.gz
    physio_root = os.path.join(raw_root, "PHYSIO")
    tsv_rel = re.sub(r"\.tsv\.gz$", ".tsv", rel)
    png_rel = re.sub(r"_physio\.tsv\.gz$", "_physio_resp-pulse.png", rel)
    tsv_out = os.path.join(physio_root, tsv_rel)
    png_out = os.path.join(physio_root, png_rel)
    return tsv_out, png_out


def extract_tsv_to(src_gz_path: str, tsv_out_path: str, force: bool = False) -> str:
    """Entpackt src_gz_path nach tsv_out_path, falls nötig/erzwungen. Gibt tsv_out_path zurück."""
    ensure_dirs(tsv_out_path)
    if os.path.exists(tsv_out_path) and not force:
        return tsv_out_path
    with gzip.open(src_gz_path, "rb") as fin, open(tsv_out_path, "wb") as fout:
        fout.write(fin.read())
    return tsv_out_path


def pick_resp_pulse(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Wählt Resp und Pulse je nach Spaltenanzahl (2 Spalten vs. >=5 Spalten)."""
    ncols = df.shape[1]
    if ncols == 2:
        # Spalte 1 = resp, Spalte 2 = pulse
        resp = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
        pulse = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()
        info = "Schema: 2 Spalten (resp=1., pulse=2.)"
    elif ncols >= 5:
        # Spalte 4 & 5 -> Indizes 3 & 4
        resp = pd.to_numeric(df.iloc[:, 3], errors="coerce").to_numpy()
        pulse = pd.to_numeric(df.iloc[:, 4], errors="coerce").to_numpy()
        info = "Schema: >=5 Spalten (resp=4., pulse=5.)"
    else:
        raise ValueError(f"Unerwartete Spaltenanzahl: {ncols}. Erwartet 2 oder >=5 Spalten.")
    return resp, pulse


def read_physio(tsv_path: str, max_seconds: Optional[float], ds: int, start_time: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Liest Resp & Pulse je nach Schema, gibt (t, resp, pulse, schema_info) zurück, evtl. beschnitten und downsampled."""
    df = pd.read_csv(tsv_path, sep="\t", header=None, comment="#", engine="c")
    resp, pulse = pick_resp_pulse(df)

    n = min(len(resp), len(pulse))
    resp = resp[:n]
    pulse = pulse[:n]

    if max_seconds and max_seconds > 0:
        n_keep = int(max_seconds * FS)
        resp = resp[:n_keep]
        pulse = pulse[:n_keep]

    ds = max(1, int(ds))
    if ds > 1:
        resp = resp[::ds]
        pulse = pulse[::ds]
        fs_eff = FS / ds
        schema_info = f"(Downsample {ds}x; fs_eff={fs_eff:.3f} Hz)"
    else:
        fs_eff = FS
        schema_info = f"(fs={fs_eff:.3f} Hz)"

    t = np.arange(len(resp), dtype=float) / fs_eff + start_time
    return t, resp, pulse, schema_info


def plot_to_png(title: str, t: np.ndarray, resp: np.ndarray, pulse: np.ndarray, png_out: str, show: bool, subtitle: str):
    ensure_dirs(png_out)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, resp, linewidth=0.8)
    axes[0].set_ylabel("Resp (a.u.)")
    axes[0].set_title(f"{title}\n{subtitle}")

    axes[1].plot(t, pulse, linewidth=0.8)
    axes[1].set_ylabel("Pulse (a.u.)")
    axes[1].set_xlabel("Zeit (s)")

    plt.tight_layout()
    fig.savefig(png_out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def process_file(raw_root: str, gz_path: str, max_seconds: Optional[float], ds: int, show: bool, force_extract: bool) -> Optional[str]:
    try:
        tsv_out, png_out = physio_output_paths(raw_root, gz_path)
        # Entpacken
        extract_tsv_to(gz_path, tsv_out, force=force_extract)
        # StartTime aus Sidecar (neben .gz)
        start_time = read_start_time(gz_path)
        # Daten lesen & Plot
        t, resp, pulse, schema_info = read_physio(tsv_out, max_seconds=max_seconds, ds=ds, start_time=start_time)
        subtitle = f"{schema_info} | StartTime={start_time:+.3f}s | FS fix 400 Hz"
        plot_to_png(os.path.basename(gz_path), t, resp, pulse, png_out, show=show, subtitle=subtitle)
        print(f"[OK] {png_out}")
        return png_out
    except Exception as e:
        print(f"[FEHLER] {gz_path}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser(description="BIDS-Physio: Entpacken + Plot (Spalten 2er- oder 5er-Schema) nach rawdata/PHYSIO spiegeln")
    ap.add_argument("rawdata", help="Pfad zum BIDS rawdata/ Ordner")
    ap.add_argument("--pattern", default="sub-*/ses-1/func/*_physio.tsv.gz",
                    help="Glob-Muster relativ zu rawdata (Default: sub-*/ses-1/func/*_physio.tsv.gz)")
    ap.add_argument("--max-seconds", type=float, default=None, help="Nur die ersten N Sekunden plotten")
    ap.add_argument("--ds", type=int, default=1, help="Downsampling-Faktor (ganzzahlig), Default 1")
    ap.add_argument("--show", action="store_true", help="Plots zusätzlich anzeigen (neben dem Speichern)")
    ap.add_argument("--force-extract", action="store_true", help="TSV erneut aus GZ entpacken, auch wenn bereits vorhanden")
    args = ap.parse_args()

    raw = os.path.abspath(args.rawdata)
    if not os.path.isdir(raw):
        print(f"Kein Verzeichnis: {raw}", file=sys.stderr)
        sys.exit(1)

    pattern = os.path.join(raw, args.pattern)
    files = sorted(glob(pattern, recursive=True))

    if not files:
        print(f"Keine Dateien gefunden mit Muster: {pattern}")
        sys.exit(0)

    print(f"[INFO] Gefundene Dateien: {len(files)}")
    out_pngs = []
    for f in files:
        res = process_file(raw, f, max_seconds=args.max_seconds, ds=args.ds, show=args.show, force_extract=args.force_extract)
        if res:
            out_pngs.append(res)

    print(f"[FERTIG] Erfolgreich erstellt: {len(out_pngs)} PNGs")
    if out_pngs:
        print("\n".join(out_pngs))


if __name__ == "__main__":
    main()
