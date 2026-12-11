#!/usr/bin/env python3
"""
Standalone atlas lookup for an existing disconnectome map.
Uses the same reporting logic as run_disconnectome.sh/report.py.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from report import run_report

THRESH = 0.5


def main(disconnectome_path, atlas_name="jhu_wm"):
    root = os.path.dirname(os.path.abspath(__file__))
    base = disconnectome_path
    if base.endswith('.nii.gz'):
        base = base[:-7]
    elif base.endswith('.nii'):
        base = base[:-4]
    atlas_tag = atlas_name.lower()
    txt = f"{base}_{atlas_tag}_report.txt"
    csv = f"{base}_{atlas_tag}_report.csv"
    xlsx = f"{base}_{atlas_tag}_report.xlsx"
    run_report(disconnectome_path, txt, csv, xlsx, atlas_name, root)
    print(f"TXT:  {txt}")
    print(f"CSV:  {csv}")
    if os.path.exists(xlsx):
        print(f"XLSX: {xlsx}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("usage: atlas_lookup.py <disconnectome.nii.gz> [atlas_name]")
        print("atlas_name: juelich | jhu_wm | jhu_labels | aal | icbm_wmpm")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "jhu_wm")
