#!/usr/bin/env python3
import sys, os, numpy as np, nibabel as nib, csv
from pathlib import Path

THRESH = 0.5

# FSL JHU ICBM-DTI-81 white-matter tractography atlas (maxprob-thr25, 20 labels)
# Label order matches the standard FSL/JHU tractography atlas image.
JHU_WM_LABELS = {
    1:  ("ATR-L",  "Anterior thalamic radiation L",  "Thalamus-frontal; executive/memory relay", "L"),
    2:  ("ATR-R",  "Anterior thalamic radiation R",  "Thalamus-frontal; executive/memory relay", "R"),
    3:  ("CST-L",  "Corticospinal tract L",          "Voluntary motor (limbs/trunk)", "L"),
    4:  ("CST-R",  "Corticospinal tract R",          "Voluntary motor (limbs/trunk)", "R"),
    5:  ("CGC-L",  "Cingulum (cingulate gyrus) L",   "Limbic; attention/emotion/pain regulation", "L"),
    6:  ("CGC-R",  "Cingulum (cingulate gyrus) R",   "Limbic; attention/emotion/pain regulation", "R"),
    7:  ("CGH-L",  "Cingulum (hippocampus) L",       "Limbic; memory/emotion", "L"),
    8:  ("CGH-R",  "Cingulum (hippocampus) R",       "Limbic; memory/emotion", "R"),
    9:  ("FMAJ",   "Forceps major",                  "Posterior callosal fibers; interhemispheric visual transfer", "B"),
    10: ("FMIN",   "Forceps minor",                  "Anterior callosal fibers; interhemispheric frontal transfer", "B"),
    11: ("IFO-L",  "Inferior fronto-occipital fasciculus L", "Fronto-occipital; semantic language/visual integration", "L"),
    12: ("IFO-R",  "Inferior fronto-occipital fasciculus R", "Fronto-occipital; semantic/visual integration", "R"),
    13: ("ILF-L",  "Inferior longitudinal fasciculus L", "Occipito-temporal; visual recognition/reading", "L"),
    14: ("ILF-R",  "Inferior longitudinal fasciculus R", "Occipito-temporal; visual recognition", "R"),
    15: ("SLF-L",  "Superior longitudinal fasciculus L", "Fronto-parietal; language/attention", "L"),
    16: ("SLF-R",  "Superior longitudinal fasciculus R", "Fronto-parietal; visuospatial attention", "R"),
    17: ("UNC-L",  "Uncinate fasciculus L",          "Fronto-temporal limbic; emotion/memory/semantic", "L"),
    18: ("UNC-R",  "Uncinate fasciculus R",          "Fronto-temporal limbic; emotion/memory/semantic", "R"),
    19: ("SLFT-L", "Superior longitudinal fasciculus (temporal part) L", "Temporo-parietal; language/auditory-motor integration", "L"),
    20: ("SLFT-R", "Superior longitudinal fasciculus (temporal part) R", "Temporo-parietal; attention/auditory integration", "R"),
}

# ICBM WMPM labels (50 labels with explicit L/R)
ICBM_WMPM_LABELS = {
    1: 'MCP',  2: 'PCT',
    3: 'GCC',  4: 'BCC',  5: 'SCC',
    6: 'FX',
    7: 'CST-L',  8: 'CST-R',
    9: 'ML-L',  10: 'ML-R',
    11: 'ICP-L',  12: 'ICP-R',
    13: 'SCP-L',  14: 'SCP-R',
    15: 'CP-L',  16: 'CP-R',
    17: 'ALIC-L',  18: 'ALIC-R',
    19: 'PLIC-L',  20: 'PLIC-R',
    21: 'RLIC-L',  22: 'RLIC-R',
    23: 'ACR-L',  24: 'ACR-R',
    25: 'SCR-L',  26: 'SCR-R',
    27: 'PCR-L',  28: 'PCR-R',
    29: 'PTR-L',  30: 'PTR-R',
    31: 'SS-L',  32: 'SS-R',
    33: 'EC-L',  34: 'EC-R',
    35: 'CGC-L',  36: 'CGC-R',
    37: 'CGH-L',  38: 'CGH-R',
    39: 'FX/ST-L',  40: 'FX/ST-R',
    41: 'SLF-L',  42: 'SLF-R',
    43: 'SFO-L',  44: 'SFO-R',
    45: 'IFO-L',  46: 'IFO-R',
    47: 'UNC-L',  48: 'UNC-R',
    49: 'TAP-L',  50: 'TAP-R',
}

WMPM_INFO = {
    'MCP': ('Middle cerebellar peduncle', 'Cerebello-cortical relay; coordination/timing'),
    'PCT': ('Pontine crossing tract (part of MCP)', 'Pontocerebellar crossing fibers; motor coordination'),
    'GCC': ('Genu of corpus callosum', 'Interhemispheric frontal transfer; executive/cognition'),
    'BCC': ('Body of corpus callosum', 'Interhemispheric motor/sensory transfer'),
    'SCC': ('Splenium of corpus callosum', 'Interhemispheric posterior transfer; vision/visuospatial'),
    'FX': ('Fornix (column/body)', 'Hippocampal memory circuit'),
    'CST': ('Corticospinal tract', 'Voluntary motor (limbs/trunk)'),
    'ML': ('Medial lemniscus', 'Somatosensory (touch/proprioception)'),
    'ICP': ('Inferior cerebellar peduncle', 'Cerebellar input; proprioception/vestibular'),
    'SCP': ('Superior cerebellar peduncle', 'Cerebellar output to thalamus/cortex; motor control'),
    'CP': ('Cerebral peduncle', 'Descending motor fibers (corticospinal/corticobulbar)'),
    'ALIC': ('Anterior limb of internal capsule', 'Thalamocortical/corticopontine; executive/motor planning'),
    'PLIC': ('Posterior limb of internal capsule', 'Corticospinal + sensory thalamic; motor/sensation'),
    'RLIC': ('Retrolenticular limb of internal capsule', 'Optic/auditory radiations; vision/hearing'),
    'ACR': ('Anterior corona radiata', 'Frontal thalamocortical; executive/attention'),
    'SCR': ('Superior corona radiata', 'Sensorimotor thalamocortical; motor/sensory integration'),
    'PCR': ('Posterior corona radiata', 'Posterior thalamocortical; sensory/visual integration'),
    'PTR': ('Posterior thalamic radiation (incl. optic radiation)', 'Visual/auditory thalamic projections; vision/hearing'),
    'SS': ('Sagittal stratum (incl. ILF/IFOF)', 'Visual recognition + semantic/language association'),
    'EC': ('External capsule', 'Association fibers; language/attention modulation'),
    'CGC': ('Cingulum (cingulate gyrus)', 'Limbic; attention/emotion/pain regulation'),
    'CGH': ('Cingulum (hippocampus)', 'Limbic; memory/emotion'),
    'FX/ST': ('Fornix (cres) / Stria terminalis', 'Hippocampal-amygdala output; memory/stress response'),
    'SLF': ('Superior longitudinal fasciculus', 'Fronto-parietal; language/visuospatial attention'),
    'SFO': ('Superior fronto-occipital fasciculus', 'Fronto-occipital; visuospatial/attention'),
    'IFO': ('Inferior fronto-occipital fasciculus', 'Fronto-occipital; semantic language/visual integration'),
    'UNC': ('Uncinate fasciculus', 'Fronto-temporal limbic; emotion/memory/semantic'),
    'TAP': ('Tapetum', 'Callosal temporal/occipital fibers; interhemispheric auditory/visual'),
}

# JHU ICBM white-matter labels (1mm) common names (48 labels)
JHU_LABEL_NAMES = {
    1: ("MCP", "Middle cerebellar peduncle", "Cerebello-cortical relay; coordination/timing", "B"),
    2: ("PCT", "Pontine crossing tract", "Pontocerebellar crossing fibers; motor coordination", "B"),
    3: ("GCC", "Genu of corpus callosum", "Interhemispheric frontal transfer; executive/cognition", "B"),
    4: ("BCC", "Body of corpus callosum", "Interhemispheric motor/sensory transfer", "B"),
    5: ("SCC", "Splenium of corpus callosum", "Interhemispheric posterior transfer; vision/visuospatial", "B"),
    6: ("FX", "Fornix (column and body)", "Hippocampal memory circuit", "B"),
    7: ("CST-R", "Corticospinal tract R", "Voluntary motor (limbs/trunk)", "R"),
    8: ("CST-L", "Corticospinal tract L", "Voluntary motor (limbs/trunk)", "L"),
    9: ("ML-R", "Medial lemniscus R", "Somatosensory (touch/proprioception)", "R"),
    10: ("ML-L", "Medial lemniscus L", "Somatosensory (touch/proprioception)", "L"),
    11: ("ICP-R", "Inferior cerebellar peduncle R", "Cerebellar input; proprioception/vestibular", "R"),
    12: ("ICP-L", "Inferior cerebellar peduncle L", "Cerebellar input; proprioception/vestibular", "L"),
    13: ("SCP-R", "Superior cerebellar peduncle R", "Cerebellar output; motor control", "R"),
    14: ("SCP-L", "Superior cerebellar peduncle L", "Cerebellar output; motor control", "L"),
    15: ("CP-R", "Cerebral peduncle R", "Descending motor fibers", "R"),
    16: ("CP-L", "Cerebral peduncle L", "Descending motor fibers", "L"),
    17: ("ALIC-R", "Anterior limb of internal capsule R", "Thalamocortical/corticopontine; executive/motor planning", "R"),
    18: ("ALIC-L", "Anterior limb of internal capsule L", "Thalamocortical/corticopontine; executive/motor planning", "L"),
    19: ("PLIC-R", "Posterior limb of internal capsule R", "Corticospinal + sensory thalamic; motor/sensation", "R"),
    20: ("PLIC-L", "Posterior limb of internal capsule L", "Corticospinal + sensory thalamic; motor/sensation", "L"),
    21: ("RLIC-R", "Retrolenticular limb of internal capsule R", "Optic/auditory radiations; vision/hearing", "R"),
    22: ("RLIC-L", "Retrolenticular limb of internal capsule L", "Optic/auditory radiations; vision/hearing", "L"),
    23: ("ACR-R", "Anterior corona radiata R", "Frontal thalamocortical; executive/attention", "R"),
    24: ("ACR-L", "Anterior corona radiata L", "Frontal thalamocortical; executive/attention", "L"),
    25: ("SCR-R", "Superior corona radiata R", "Sensorimotor thalamocortical; motor/sensory integration", "R"),
    26: ("SCR-L", "Superior corona radiata L", "Sensorimotor thalamocortical; motor/sensory integration", "L"),
    27: ("PCR-R", "Posterior corona radiata R", "Posterior thalamocortical; sensory/visual integration", "R"),
    28: ("PCR-L", "Posterior corona radiata L", "Posterior thalamocortical; sensory/visual integration", "L"),
    29: ("PTR-R", "Posterior thalamic radiation R", "Visual/auditory thalamic projections; vision/hearing", "R"),
    30: ("PTR-L", "Posterior thalamic radiation L", "Visual/auditory thalamic projections; vision/hearing", "L"),
    31: ("SS-R", "Sagittal stratum R", "Visual recognition + semantic/language association", "R"),
    32: ("SS-L", "Sagittal stratum L", "Visual recognition + semantic/language association", "L"),
    33: ("EC-R", "External capsule R", "Association fibers; language/attention modulation", "R"),
    34: ("EC-L", "External capsule L", "Association fibers; language/attention modulation", "L"),
    35: ("CGC-R", "Cingulum (cingulate gyrus) R", "Limbic; attention/emotion/pain regulation", "R"),
    36: ("CGC-L", "Cingulum (cingulate gyrus) L", "Limbic; attention/emotion/pain regulation", "L"),
    37: ("CGH-R", "Cingulum (hippocampus) R", "Limbic; memory/emotion", "R"),
    38: ("CGH-L", "Cingulum (hippocampus) L", "Limbic; memory/emotion", "L"),
    39: ("FXST-R", "Fornix (cres) / stria terminalis R", "Hippocampal-amygdala output; memory/stress response", "R"),
    40: ("FXST-L", "Fornix (cres) / stria terminalis L", "Hippocampal-amygdala output; memory/stress response", "L"),
    41: ("SLF-R", "Superior longitudinal fasciculus R", "Fronto-parietal; visuospatial attention", "R"),
    42: ("SLF-L", "Superior longitudinal fasciculus L", "Fronto-parietal; language/attention", "L"),
    43: ("SFO-R", "Superior fronto-occipital fasciculus R", "Fronto-occipital; visuospatial/attention", "R"),
    44: ("SFO-L", "Superior fronto-occipital fasciculus L", "Fronto-occipital; visuospatial/attention", "L"),
    45: ("UNC-R", "Uncinate fasciculus R", "Fronto-temporal limbic; emotion/memory/semantic", "R"),
    46: ("UNC-L", "Uncinate fasciculus L", "Fronto-temporal limbic; emotion/memory/semantic", "L"),
    47: ("TAP-R", "Tapetum R", "Callosal temporal/occipital fibers; interhemispheric transfer", "R"),
    48: ("TAP-L", "Tapetum L", "Callosal temporal/occipital fibers; interhemispheric transfer", "L"),
}

def lookup_wmpm_info(label):
    base = label.replace('-L', '').replace('-R', '')
    return WMPM_INFO.get(base, ('', ''))


def guess_function(name):
    n = name.lower()
    checks = [
        ('precentral', 'Primary motor; voluntary movement'),
        ('postcentral', 'Primary somatosensory; touch/proprioception'),
        ('frontal', 'Executive/cognitive/motor planning'),
        ('parietal', 'Sensory integration/spatial attention'),
        ('occipital', 'Visual processing'),
        ('temporal', 'Auditory/language/memory'),
        ('hippoc', 'Memory encoding/retrieval'),
        ('amygdal', 'Emotion/fear/salience'),
        ('thalam', 'Sensory-motor relay; arousal'),
        ('caudate', 'Motor/cognitive control; reward'),
        ('putamen', 'Motor control; habit learning'),
        ('pallidum', 'Motor output modulation'),
        ('insula', 'Interoception/salience/pain'),
        ('cingul', 'Attention/emotion regulation'),
        ('cerebel', 'Coordination/timing/motor learning'),
        ('vermis', 'Truncal coordination/balance'),
        ('brainstem', 'Arousal/cranial nerve/autonomic functions'),
        ('midbrain', 'Eye movement/arousal/motor relay'),
        ('pons', 'Motor relay/cranial nerve function'),
        ('medulla', 'Autonomic/cranial nerve function'),
        ('corpus callosum', 'Interhemispheric transfer'),
        ('optic', 'Visual pathway'),
    ]
    for k, v in checks:
        if k in n:
            return v
    if 'wm ' in n or 'white matter' in n:
        return 'White matter; axonal conduction/connectivity'
    if 'gm ' in n or 'cortex' in n:
        return 'Cortical processing (region-specific)'
    return ''


def get_laterality(mni_coords):
    if len(mni_coords) == 0:
        return 'B'
    x_vals = mni_coords[:, 0]
    if np.all(x_vals < -2):
        return 'L'
    elif np.all(x_vals > 2):
        return 'R'
    return 'B'


def _resample_to(img, ref_img):
    if img.shape[:3] == ref_img.shape[:3] and np.allclose(img.affine, ref_img.affine):
        return img
    try:
        from nilearn import image
        return image.resample_to_img(img, ref_img, interpolation='nearest')
    except Exception:
        # Fallback: nearest-neighbor resample using affine transforms only.
        ref_data = np.zeros(ref_img.shape[:3], dtype=img.get_fdata().dtype)
        src = img.get_fdata()
        src_aff = img.affine
        ref_aff = ref_img.affine
        inv_src = np.linalg.inv(src_aff)
        # compute voxel coordinates in ref and map to src
        i, j, k = np.meshgrid(np.arange(ref_data.shape[0]), np.arange(ref_data.shape[1]), np.arange(ref_data.shape[2]), indexing='ij')
        ones = np.ones(i.size)
        vox = np.vstack([i.ravel(), j.ravel(), k.ravel(), ones])
        xyz = ref_aff @ vox
        src_vox = inv_src @ xyz
        si = np.rint(src_vox[0]).astype(int)
        sj = np.rint(src_vox[1]).astype(int)
        sk = np.rint(src_vox[2]).astype(int)
        valid = (si >= 0) & (si < src.shape[0]) & (sj >= 0) & (sj < src.shape[1]) & (sk >= 0) & (sk < src.shape[2])
        ref_flat = ref_data.ravel()
        ref_flat[valid] = src[si[valid], sj[valid], sk[valid]]
        return nib.Nifti1Image(ref_flat.reshape(ref_data.shape), ref_aff)


def _add_row(rows, short, full_name, func, lat, inter_mask, mask, data, affine):
    inter = int(inter_mask.sum())
    if inter == 0:
        return
    tract_total = int(inter_mask.shape and 0)  # placeholder, set by caller
    # caller passes tract_total separately; use mask for overlap stats
    return inter


def _row_from_masks(label, name, func, lat, inter_mask, tract_mask, data, affine, n_vox):
    inter = int(inter_mask.sum())
    if inter == 0:
        return None
    tract_total = int(tract_mask.sum())
    prop = 100 * inter / tract_total if tract_total else 0.0
    pct = 100 * inter / n_vox
    probs = data[inter_mask]
    overlap_vox = np.array(np.where(inter_mask)).T
    overlap_mni = nib.affines.apply_affine(affine, overlap_vox)
    lat2 = lat or get_laterality(overlap_mni)
    return (label, name, func, lat2, inter, tract_total, round(prop, 2), round(pct, 2),
            round(float(probs.mean()), 4), round(float(np.median(probs)), 4), round(float(probs.max()), 4))


def run_report(disco_path, txt_path, csv_path, xlsx_path, atlas_name, atlas_dir):
    atlas_dir = Path(atlas_dir)
    disco_img = nib.load(disco_path)
    data = disco_img.get_fdata()
    affine = disco_img.affine
    mask = data > THRESH
    n_vox = int(mask.sum())

    vox_idx = np.array(np.where(mask)).T
    mni_centroid = nib.affines.apply_affine(affine, vox_idx.mean(axis=0)) if n_vox > 0 else np.array([0., 0., 0.])

    rows = []
    note = ''

    if atlas_name.lower() == "juelich":
        try:
            from nilearn import datasets
            ju = datasets.fetch_atlas_juelich('maxprob-thr25-2mm')
            ju_img = _resample_to(ju.maps, disco_img)
            ju_data = ju_img.get_fdata()
            for i, label in enumerate(ju.labels):
                if i == 0:
                    continue
                roi_mask = (ju_data == i)
                inter_mask = mask & roi_mask
                row = _row_from_masks(str(label), str(label), guess_function(str(label)), '', inter_mask, roi_mask, data, affine, n_vox)
                if row:
                    rows.append(row)
        except Exception as e:
            print(f"Juelich failed: {e}", file=sys.stderr)

    elif atlas_name.lower() == "jhu_wm":
        jhu_img = None
        for fname in ["JHU-ICBM-tracts-maxprob-thr25-2mm.nii.gz", "JHU-ICBM-tracts-maxprob-thr25-1mm.nii.gz"]:
            fpath = atlas_dir / fname
            if fpath.exists():
                jhu_img = nib.load(str(fpath))
                print(f"Loaded JHU WM atlas from {fpath}")
                break
        if jhu_img is not None:
            try:
                jhu_img = _resample_to(jhu_img, disco_img)
                jhu_data = jhu_img.get_fdata()
                for label_id, info in JHU_WM_LABELS.items():
                    short, full_name, func, lat = info
                    roi_mask = (jhu_data == label_id)
                    inter_mask = mask & roi_mask
                    row = _row_from_masks(short, full_name, func, lat, inter_mask, roi_mask, data, affine, n_vox)
                    if row:
                        rows.append(row)
            except Exception as e:
                print(f"JHU WM atlas failed: {e}", file=sys.stderr)
                jhu_img = None
        if jhu_img is None:
            note = 'Coordinate-based fallback (atlas file not found) — approximate only.'
            print(f"WARNING: {note}", file=sys.stderr)
            tract_coords = {
                ('CST-L', 'Corticospinal tract L', 'Voluntary motor (limbs/trunk)', 'L'): {'x': (-40, -5), 'y': (-40, 20), 'z': (-20, 70)},
                ('CST-R', 'Corticospinal tract R', 'Voluntary motor (limbs/trunk)', 'R'): {'x': (5, 40), 'y': (-40, 20), 'z': (-20, 70)},
                ('GCC', 'Genu of corpus callosum', 'Interhemispheric frontal transfer; executive/cognition', 'B'): {'x': (-20, 20), 'y': (10, 40), 'z': (-10, 30)},
                ('BCC', 'Body of corpus callosum', 'Interhemispheric motor/sensory transfer', 'B'): {'x': (-30, 30), 'y': (-30, 10), 'z': (10, 35)},
                ('SCC', 'Splenium of corpus callosum', 'Interhemispheric posterior transfer; vision/visuospatial', 'B'): {'x': (-25, 25), 'y': (-60, -25), 'z': (0, 30)},
                ('SLF-L', 'Superior longitudinal fasciculus L', 'Fronto-parietal; language/attention', 'L'): {'x': (-50, -20), 'y': (-50, 30), 'z': (10, 55)},
                ('SLF-R', 'Superior longitudinal fasciculus R', 'Fronto-parietal; visuospatial attention', 'R'): {'x': (20, 50), 'y': (-50, 30), 'z': (10, 55)},
                ('IFO-L', 'Inferior fronto-occipital fasciculus L', 'Fronto-occipital; semantic language/visual integration', 'L'): {'x': (-45, -15), 'y': (-20, 50), 'z': (-20, 15)},
                ('IFO-R', 'Inferior fronto-occipital fasciculus R', 'Fronto-occipital; semantic/visual integration', 'R'): {'x': (15, 45), 'y': (-20, 50), 'z': (-20, 15)},
                ('UNC-L', 'Uncinate fasciculus L', 'Fronto-temporal limbic; emotion/memory/semantic', 'L'): {'x': (-35, -15), 'y': (-10, 30), 'z': (-30, -5)},
                ('UNC-R', 'Uncinate fasciculus R', 'Fronto-temporal limbic; emotion/memory/semantic', 'R'): {'x': (15, 35), 'y': (-10, 30), 'z': (-30, -5)},
            }
            coords = np.array(np.meshgrid(
                np.arange(data.shape[0]), np.arange(data.shape[1]), np.arange(data.shape[2]), indexing='ij'
            )).reshape(3, -1).T
            mni_coords = nib.affines.apply_affine(affine, coords)
            mask_flat = mask.flatten()
            for (short, full_name, func, lat), bounds in tract_coords.items():
                in_tract = (
                    (mni_coords[:, 0] >= bounds['x'][0]) & (mni_coords[:, 0] <= bounds['x'][1]) &
                    (mni_coords[:, 1] >= bounds['y'][0]) & (mni_coords[:, 1] <= bounds['y'][1]) &
                    (mni_coords[:, 2] >= bounds['z'][0]) & (mni_coords[:, 2] <= bounds['z'][1])
                )
                in_tract_3d = in_tract.reshape(data.shape)
                inter_mask = in_tract_3d & mask
                row = _row_from_masks(short, full_name, func, lat, inter_mask, in_tract_3d, data, affine, n_vox)
                if row:
                    rows.append(row)

    elif atlas_name.lower() == "jhu_labels":
        labels_path = atlas_dir / "JHU-ICBM-labels-2mm.nii.gz"
        if labels_path.exists():
            try:
                lab_img = _resample_to(nib.load(str(labels_path)), disco_img)
                lab_data = lab_img.get_fdata()
                for label_id in sorted(set(int(x) for x in np.unique(lab_data))):
                    if label_id <= 0:
                        continue
                    roi_mask = (lab_data == label_id)
                    inter_mask = mask & roi_mask
                    info = JHU_LABEL_NAMES.get(label_id)
                    if info:
                        short, full_name, func, lat = info
                    else:
                        short, full_name, func, lat = f"JHU-{label_id}", f"JHU ICBM label {label_id}", '', ''
                    row = _row_from_masks(short, full_name, func, lat, inter_mask, roi_mask, data, affine, n_vox)
                    if row:
                        rows.append(row)
            except Exception as e:
                print(f"JHU Labels failed: {e}", file=sys.stderr)
        else:
            print(f"JHU Labels atlas file not found at {labels_path}", file=sys.stderr)

    elif atlas_name.lower() in ("aal", "aal3"):
        # Uses nilearn's AAL atlas (AAL/AAL2 ROI set provided by nilearn). Not the full AAL3 catalog.
        try:
            from nilearn import datasets
            aal = datasets.fetch_atlas_aal()
            aal_img = _resample_to(nib.load(aal.maps), disco_img)
            aal_data = aal_img.get_fdata()
            labels = list(aal.labels)
            indices = list(getattr(aal, 'indices', range(1, len(labels) + 1)))
            for idx, label in zip(indices, labels):
                roi_mask = (aal_data == int(idx))
                inter_mask = mask & roi_mask
                full_name = str(label)
                row = _row_from_masks(full_name, full_name, guess_function(full_name), '', inter_mask, roi_mask, data, affine, n_vox)
                if row:
                    rows.append(row)
            note = 'Atlas source: nilearn fetch_atlas_aal (AAL).'
        except Exception as e:
            print(f"AAL atlas failed: {e}", file=sys.stderr)

    elif atlas_name.lower() == "icbm_wmpm":
        wmpm_path = atlas_dir / "ICBM_WMPM.nii"
        if not wmpm_path.exists():
            wmpm_path = atlas_dir / "ICBM_WMPM.nii.gz"
        if wmpm_path.exists():
            try:
                wmpm_img = _resample_to(nib.load(str(wmpm_path)), disco_img)
                wmpm_data = wmpm_img.get_fdata()
                for label_id, label_name in ICBM_WMPM_LABELS.items():
                    roi_mask = (wmpm_data == label_id)
                    inter_mask = mask & roi_mask
                    full_name, func = lookup_wmpm_info(label_name)
                    if label_name.endswith('-L'):
                        lat = 'L'
                    elif label_name.endswith('-R'):
                        lat = 'R'
                    else:
                        lat = 'B'
                    row = _row_from_masks(label_name, full_name, func, lat, inter_mask, roi_mask, data, affine, n_vox)
                    if row:
                        rows.append(row)
            except Exception as e:
                print(f"ICBM WMPM failed: {e}", file=sys.stderr)
        else:
            print(f"ICBM WMPM atlas file not found at {wmpm_path}", file=sys.stderr)

    rows.sort(key=lambda x: (-float(x[8]), -float(x[10]), -int(x[4])))

    with open(txt_path, 'w') as f:
        f.write(f"{atlas_name.upper()} Atlas — Disconnectome Overlap (threshold >{THRESH})\n")
        f.write(f"Input lesion: {os.path.basename(disco_path).replace('_disconnectome.nii.gz', '')}\n")
        f.write(f"Total disconnectome voxels: {n_vox}\n")
        f.write(f"Centroid (MNI mm): [{mni_centroid[0]:.2f}, {mni_centroid[1]:.2f}, {mni_centroid[2]:.2f}]\n")
        if note:
            f.write(f"Note: {note}\n")
        f.write(f"\n{'Region':<12} {'Name':<46} {'Function (short)':<52} {'Lat':>3} {'OvVox':>7} {'TractVox':>9} {'PropDis%':>9} {'%Disco':>8} {'MeanP':>8} {'MedP':>8} {'MaxP':>8}\n")
        f.write("-" * 185 + "\n")
        for label, name, func, lat, cnt, tract_total, prop, pct, mp, medp, mxp in rows:
            f.write(f"{label:<12} {name:<46} {func:<52} {lat:>3} {cnt:>7} {tract_total:>9} {float(prop):>9.2f} {pct:>7.2f} {mp:>8.4f} {medp:>8.4f} {mxp:>8.4f}\n")

    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Region', 'Name', 'Function_Short', 'Laterality', 'Overlap_Voxels', 'Tract_Total_Voxels',
                    'Proportion_Disconnected_Percent', 'Percent_of_Disconnectome',
                    'Mean_Probability', 'Median_Probability', 'Max_Probability'])
        for row in rows:
            w.writerow(list(row))

    try:
        import openpyxl
        from openpyxl.styles import Font
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = f"{atlas_name.upper()}_Overlap"[:31]
        headers = ['Region', 'Name', 'Function_Short', 'Laterality', 'Overlap_Voxels', 'Tract_Total_Voxels',
                   'Proportion_Disconnected_Percent', 'Percent_of_Disconnectome',
                   'Mean_Probability', 'Median_Probability', 'Max_Probability']
        ws.append(headers)
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for row in rows:
            ws.append(list(row))
        for col in ws.columns:
            max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 70)
        wb.save(xlsx_path)
        print("XLSX saved")
    except ImportError:
        print("openpyxl not installed; skipping XLSX")

    print(f"Report: {len(rows)} regions with overlap")
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 7:
        print("usage: report.py <disconnectome.nii.gz> <out.txt> <out.csv> <out.xlsx> <atlas_name> <atlas_dir>")
        sys.exit(1)
    sys.exit(run_report(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]))
