#!/usr/bin/env python3
"""
Optional: fetch reference atlases at setup time instead of relying on the
bundled copies. Juelich and AAL are fetched via nilearn (cached in
~/nilearn_data/). The JHU and ICBM WMPM atlases must be obtained from their
official distributors (ICBM / Johns Hopkins / FSL); this script checks for
them and prints guidance if they are missing.

This does NOT remove the bundled files; it lets you verify/refresh them.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

def check(fname):
    p = os.path.join(ROOT, fname)
    print(f"  {'FOUND' if os.path.exists(p) else 'MISSING'}  {fname}")
    return os.path.exists(p)

def main():
    print("Bundled atlases:")
    for f in ["JHU-ICBM-tracts-maxprob-thr25-2mm.nii.gz",
              "JHU-ICBM-labels-2mm.nii.gz",
              "ICBM_WMPM.nii",
              "normalized_average_transformed_new.nii.gz",
              "affine_image.nii.gz"]:
        check(f)

    print("\nFetching Juelich + AAL via nilearn (cached in ~/nilearn_data) ...")
    try:
        from nilearn import datasets
        ju = datasets.fetch_atlas_juelich('maxprob-thr25-2mm')
        aal = datasets.fetch_atlas_aal()
        print("  Juelich:", ju.maps)
        print("  AAL:    ", aal.maps)
    except Exception as e:
        print("  nilearn fetch failed:", e)
        print("  Run: pip install nilearn  and ensure network access.")

    print("\nIf any bundled atlas is missing, obtain it from the official")
    print("distributor (ICBM / Johns Hopkins / FSL) and place it next to this")
    print("script. See NOTICE.md for provenance and redistribution terms.")

if __name__ == "__main__":
    sys.exit(main())
