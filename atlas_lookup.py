#!/usr/bin/env python3
"""
Atlas lookup for disconnectome map.
Identifies affected regions using available nilearn atlases.
"""
import sys, numpy as np, nibabel as nib
from nilearn import datasets, image

THRESH = 0.5

def load_img(p):
    img = nib.load(p)
    return img.get_fdata(), img.affine

def mni_coords_from_vox(vox, affine):
    return nib.affines.apply_affine(affine, vox)

def check_atlas(atlas_img, atlas_labels, mask, n_vox, name):
    """Compute overlap between mask and atlas regions."""
    # resample if needed
    if atlas_img.shape != mask.shape:
        atlas_img = image.resample_to_img(atlas_img, nib.Nifti1Image(mask.astype(np.uint8), np.eye(4)), interpolation='nearest')
    atlas_data = atlas_img.get_fdata()
    
    overlap = {}
    for i, label in enumerate(atlas_labels):
        if i == 0: continue  # background
        roi_mask = (atlas_data == i)
        inter = int((mask & roi_mask).sum())
        if inter > 0:
            overlap[label] = inter
    
    if overlap:
        print(f"\n=== {name} ===")
        for label, cnt in sorted(overlap.items(), key=lambda x: -x[1]):
            pct = 100 * cnt / n_vox
            print(f"  {label}: {cnt} voxels ({pct:.1f}%)")
    else:
        print(f"\n=== {name}: no overlap ===")

def main(disconnectome_path):
    data, affine = load_img(disconnectome_path)
    mask = data > THRESH
    n_vox = int(mask.sum())
    print(f"Voxels > {THRESH}: {n_vox} / {data.size} ({100*n_vox/data.size:.2f}%)")
    
    if n_vox == 0:
        return

    vox_idx = np.array(np.where(mask)).T
    mni_centroid = mni_coords_from_vox(vox_idx.mean(axis=0), affine)
    print(f"Centroid (MNI mm): {mni_centroid.round(1)}")

    # Harvard-Oxford Cortical
    try:
        ho_cort = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
        check_atlas(ho_cort.maps, ho_cort.labels, mask, n_vox, "Harvard-Oxford Cortical")
    except Exception as e:
        print(f"HO Cortical failed: {e}")

    # Harvard-Oxford Subcortical
    try:
        ho_sub = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')
        check_atlas(ho_sub.maps, ho_sub.labels, mask, n_vox, "Harvard-Oxford Subcortical")
    except Exception as e:
        print(f"HO Subcortical failed: {e}")

    # Juelich Histological Atlas (cytoarchitectonic)
    try:
        ju = datasets.fetch_atlas_juelich('maxprob-thr25-2mm')
        check_atlas(ju.maps, ju.labels, mask, n_vox, "Juelich Histological")
    except Exception as e:
        print(f"Juelich failed: {e}")

    # AAL (Automated Anatomical Labeling)
    try:
        aal = datasets.fetch_atlas_aal()
        check_atlas(aal.maps, aal.labels, mask, n_vox, "AAL")
    except Exception as e:
        print(f"AAL failed: {e}")

    # Pauli subcortical
    try:
        pauli = datasets.fetch_atlas_pauli_2017()
        check_atlas(pauli.maps, pauli.labels, mask, n_vox, "Pauli Subcortical")
    except Exception as e:
        print(f"Pauli failed: {e}")

if __name__ == '__main__':
    p = sys.argv[1] if len(sys.argv) > 1 else '/home/hamza/Downloads/mni_lesions_mask_job2046920_disconnectome.nii.gz'
    main(p)
