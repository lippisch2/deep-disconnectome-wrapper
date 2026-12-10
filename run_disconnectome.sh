#!/usr/bin/env bash
set -euo pipefail

# =====================================================================
# deep-disconnectome TUI runner
# Self-contained: activates venv, runs U-Net, saves outputs + atlas report
# =====================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${SCRIPT_DIR}/.venv"
RUN_PY="${SCRIPT_DIR}/run_one.py"

# Colors
RED='\033[0;31m'; GRN='\033[0;32m'; YEL='\033[1;33m'; BLU='\033[0;34m'; NC='\033[0m'

die() { echo -e "${RED}ERROR:${NC} $*" >&2; exit 1; }
info() { echo -e "${BLU}[INFO]${NC} $*"; }
ok() { echo -e "${GRN}[OK]${NC} $*"; }
warn() { echo -e "${YEL}[WARN]${NC} $*"; }

# ---- checks ----
[[ -d "$VENV" ]] || die "Venv not found at $VENV. Run setup first."
[[ -f "$RUN_PY" ]] || die "Missing run_one.py"
[[ -f "${SCRIPT_DIR}/trained_model.pt" ]] || die "Missing trained_model.pt"

# ---- TUI: get input file ----
pick_lesion() {
    local default_dir="${HOME}/Downloads"
    local lesion=""

    while true; do
        clear
        echo -e "${BLU}╔══════════════════════════════════════════════════════════╗${NC}"
        echo -e "${BLU}║        deep-disconnectome — Lesion Input TUI             ║${NC}"
        echo -e "${BLU}╚══════════════════════════════════════════════════════════╝${NC}"
        echo
        echo "Enter path to binary lesion mask (.nii or .nii.gz)"
        echo "  • Must be in MNI space (any resolution; will be resampled)"
        echo "  • Voxels >0 treated as lesion"
        echo
        read -rp "Path [${default_dir}]: " lesion
        lesion="${lesion:-$default_dir}"
        lesion="${lesion/#\~/$HOME}"

        if [[ -f "$lesion" ]]; then
            if [[ "$lesion" =~ \.nii(\.gz)?$ ]]; then
                echo
                ok "Selected: $lesion"
                read -rp "Confirm? [Y/n] " yn
                [[ "${yn:-y}" =~ ^[Yy]$ ]] && { LESION="$lesion"; return 0; }
            else
                warn "File must be .nii or .nii.gz"
                sleep 1
            fi
        else
            warn "File not found: $lesion"
            sleep 1
        fi
    done
}

# ---- TUI: pick atlas ----
pick_atlas() {
    clear
    echo -e "${BLU}╔══════════════════════════════════════════════════════════╗${NC}"
    echo -e "${BLU}║        Select Atlas for Report                           ║${NC}"
    echo -e "${BLU}╚══════════════════════════════════════════════════════════╝${NC}"
    echo
    echo "1) Juelich Histological Atlas (cytoarchitectonic, GM+WM, 100+ regions)"
    echo "2) JHU ICBM-DTI-81 WM Tractography (21 tracts, maxprob-thr25-2mm)  ← RECOMMENDED"
    echo "3) JHU-ICBM Labels (cerebellar/brainstem, 48 regions, from file)"
    echo "4) AAL3 (Automated Anatomical Labeling v3, 166 regions, VolBrain-style)"
    echo "5) ICBM WM Probabilistic Map (WMPM, 50 labels L/R, 1mm native)     ← GOLD STANDARD"
    echo
    read -rp "Choice [1/2/3/4/5] [2]: " choice
    choice="${choice:-2}"
    case "$choice" in
        1) ATLAS="juelich"; ATLAS_NAME="Juelich" ;;
        2) ATLAS="jhu_wm"; ATLAS_NAME="JHU_WM" ;;
        3) ATLAS="jhu_labels"; ATLAS_NAME="JHU_Labels" ;;
        4) ATLAS="aal3"; ATLAS_NAME="AAL3" ;;
        5) ATLAS="icbm_wmpm"; ATLAS_NAME="ICBM_WMPM" ;;
        *) warn "Invalid choice, defaulting to JHU_WM"; ATLAS="jhu_wm"; ATLAS_NAME="JHU_WM" ;;
    esac
    ok "Atlas: $ATLAS_NAME"
}

# ---- main ----
pick_lesion
pick_atlas

OUT_DIR="$(dirname "$LESION")"
BASE="$(basename "$LESION" .nii.gz)"
BASE="${BASE%.nii}"
OUT_NII="${OUT_DIR}/${BASE}_disconnectome.nii.gz"
OUT_TXT="${OUT_DIR}/${BASE}_${ATLAS_NAME,,}_report.txt"
OUT_CSV="${OUT_DIR}/${BASE}_${ATLAS_NAME,,}_report.csv"
OUT_XLSX="${OUT_DIR}/${BASE}_${ATLAS_NAME,,}_report.xlsx"

info "Input:  $LESION"
info "Output: $OUT_NII"
info "Atlas:  $ATLAS_NAME"
echo

# ---- run U-Net ----
info "Running U-Net inference..."
source "$VENV/bin/activate"
python "$RUN_PY" "$LESION" "$OUT_NII" 2>&1 | tail -10
ok "Disconnectome saved: $OUT_NII"

# ---- run atlas lookup ----
info "Generating ${ATLAS_NAME} atlas report (with laterality & probability)..."

cat > /tmp/atlas_report.py << 'PYEOF'
#!/usr/bin/env python3
import sys, os, numpy as np, nibabel as nib, csv, tempfile
from pathlib import Path

THRESH = 0.5
disco_path = sys.argv[1]
txt_path = sys.argv[2]
csv_path = sys.argv[3]
xlsx_path = sys.argv[4]
atlas_name = sys.argv[5]

# Load disconnectome
disco_img = nib.load(disco_path)
data = disco_img.get_fdata()
affine = disco_img.affine
mask = data > THRESH
n_vox = int(mask.sum())

# Centroid
vox_idx = np.array(np.where(mask)).T
mni_centroid = nib.affines.apply_affine(affine, vox_idx.mean(axis=0)) if n_vox > 0 else np.array([0.,0.,0.])

# Standard JHU WM labels (for jhu_wm atlas)
JHU_WM_LABELS = {
    1: ('MCP', 'Middle cerebellar peduncle', 'Cerebello-cortical relay; coordination/timing'),
    2: ('PCT', 'Pontine crossing tract', 'Pontocerebellar crossing fibers; motor coordination'),
    3: ('GCC', 'Genu of corpus callosum', 'Interhemispheric frontal transfer; executive/cognition'),
    4: ('BCC', 'Body of corpus callosum', 'Interhemispheric motor/sensory transfer'),
    5: ('SCC', 'Splenium of corpus callosum', 'Interhemispheric posterior transfer; vision/visuospatial'),
    6: ('FX', 'Fornix / Stria terminalis', 'Hippocampal-amygdala output; memory/stress response'),
    7: ('CST', 'Corticospinal tract', 'Voluntary motor (limbs/trunk)'),
    8: ('CBT', 'Corticobulbar tract', 'Voluntary motor (face/head/neck)'),
    9: ('CGC', 'Cingulum (cingulate gyrus)', 'Limbic; attention/emotion/pain regulation'),
    10: ('CGH', 'Cingulum (hippocampal part)', 'Limbic; memory/emotion'),
    11: ('SLF', 'Superior longitudinal fasciculus', 'Fronto-parietal; language/visuospatial attention'),
    12: ('SFO', 'Superior fronto-occipital fasciculus', 'Fronto-occipital; visuospatial/attention'),
    13: ('IFO', 'Inferior fronto-occipital fasciculus', 'Fronto-occipital; semantic language/visual integration'),
    14: ('UNC', 'Uncinate fasciculus', 'Fronto-temporal limbic; emotion/memory/semantic'),
    15: ('TAP', 'Tapetum', 'Callosal temporal/occipital fibers; interhemispheric auditory/visual'),
    16: ('ALIC', 'Anterior limb of internal capsule', 'Thalamocortical/corticopontine; executive/motor planning'),
    17: ('PLIC', 'Posterior limb of internal capsule', 'Corticospinal + sensory thalamic; motor/sensation'),
    18: ('RLIC', 'Retrolenticular limb of internal capsule', 'Optic/auditory radiations; vision/hearing'),
    19: ('ACR', 'Anterior corona radiata', 'Frontal thalamocortical; executive/attention'),
    20: ('SCR', 'Superior corona radiata', 'Sensorimotor thalamocortical; motor/sensory integration'),
    21: ('PCR', 'Posterior corona radiata', 'Posterior thalamocortical; sensory/visual integration'),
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
    'SLF': ('Superior longitudinal fasciculus', 'Fronto-parietal; language (L), visuospatial attention (R)'),
    'SFO': ('Superior fronto-occipital fasciculus', 'Fronto-occipital; visuospatial/attention'),
    'IFO': ('Inferior fronto-occipital fasciculus', 'Fronto-occipital; semantic language/visual integration'),
    'UNC': ('Uncinate fasciculus', 'Fronto-temporal limbic; emotion/memory/semantic'),
    'TAP': ('Tapetum', 'Callosal temporal/occipital fibers; interhemispheric auditory/visual'),
}

def lookup_wmpm_info(label):
    base = label.replace('-L','').replace('-R','')
    return WMPM_INFO.get(base, ('', ''))

def lookup_jhu_wm_info(label_name):
    # label_name like 'Corticospinal tract (CST)'
    for short, full, func in JHU_WM_LABELS.values():
        if f'({short})' in label_name or label_name.startswith(full) or short == label_name:
            return short, full, func
    # fallback by keywords
    m = {
        'MCP': ('MCP','Middle cerebellar peduncle','Cerebello-cortical relay; coordination/timing'),
        'PCT': ('PCT','Pontine crossing tract','Pontocerebellar crossing fibers; motor coordination'),
        'GCC': ('GCC','Genu of corpus callosum','Interhemispheric frontal transfer; executive/cognition'),
        'BCC': ('BCC','Body of corpus callosum','Interhemispheric motor/sensory transfer'),
        'SCC': ('SCC','Splenium of corpus callosum','Interhemispheric posterior transfer; vision/visuospatial'),
        'CST': ('CST','Corticospinal tract','Voluntary motor (limbs/trunk)'),
        'CBT': ('CBT','Corticobulbar tract','Voluntary motor (face/head/neck)'),
        'CGC': ('CGC','Cingulum (cingulate gyrus)','Limbic; attention/emotion/pain regulation'),
        'HCC': ('CGH','Cingulum (hippocampal part)','Limbic; memory/emotion'),
        'SLF': ('SLF','Superior longitudinal fasciculus','Fronto-parietal; language/visuospatial attention'),
        'SFO': ('SFO','Superior fronto-occipital fasciculus','Fronto-occipital; visuospatial/attention'),
        'IFO': ('IFO','Inferior fronto-occipital fasciculus','Fronto-occipital; semantic language/visual integration'),
        'UNC': ('UNC','Uncinate fasciculus','Fronto-temporal limbic; emotion/memory/semantic'),
        'TAP': ('TAP','Tapetum','Callosal temporal/occipital fibers; interhemispheric auditory/visual'),
        'ALIC': ('ALIC','Anterior limb of internal capsule','Thalamocortical/corticopontine; executive/motor planning'),
        'PLIC': ('PLIC','Posterior limb of internal capsule','Corticospinal + sensory thalamic; motor/sensation'),
        'RLIC': ('RLIC','Retrolenticular limb of internal capsule','Optic/auditory radiations; vision/hearing'),
        'ACR': ('ACR','Anterior corona radiata','Frontal thalamocortical; executive/attention'),
        'SCR': ('SCR','Superior corona radiata','Sensorimotor thalamocortical; motor/sensory integration'),
        'PCR': ('PCR','Posterior corona radiata','Posterior thalamocortical; sensory/visual integration'),
        'FX': ('FX','Fornix / Stria terminalis','Hippocampal-amygdala output; memory/stress response'),
    }
    for k,v in m.items():
        if k in label_name:
            return v
    return (label_name, label_name, '')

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
    for k,v in checks:
        if k in n:
            return v
    if 'wm ' in n or 'white matter' in n:
        return 'White matter; axonal conduction/connectivity'
    if 'gm ' in n or 'cortex' in n:
        return 'Cortical processing (region-specific)'
    return ''

def get_laterality(mni_coords):
    x_vals = mni_coords[:, 0]
    if np.all(x_vals < -2):
        return 'L'
    elif np.all(x_vals > 2):
        return 'R'
    else:
        return 'B'

rows = []

if atlas_name.lower() == "juelich":
    try:
        from nilearn import datasets, image
        ju = datasets.fetch_atlas_juelich('maxprob-thr25-2mm')
        ju_img = ju.maps
        ju_labels = ju.labels
        if ju_img.shape != data.shape:
            ju_img = image.resample_to_img(ju_img, disco_img, interpolation='nearest')
        ju_data = ju_img.get_fdata()
        
        for i, label in enumerate(ju_labels):
            if i == 0: continue
            roi_mask = (ju_data == i)
            inter_mask = mask & roi_mask
            inter = int(inter_mask.sum())
            if inter == 0: continue
            
            pct = 100 * inter / n_vox
            tract_total = int(roi_mask.sum())
            prop = 100 * inter / tract_total if tract_total else 0
            probs = data[inter_mask]
            lat = get_laterality(nib.affines.apply_affine(affine, np.array(np.where(inter_mask)).T))
            full_name = str(label)
            func = guess_function(full_name)
            rows.append((full_name, full_name, func, lat, inter, tract_total, round(prop, 2), round(pct, 2), round(float(probs.mean()), 4), 
                        round(float(np.median(probs)), 4), round(float(probs.max()), 4)))
    except Exception as e:
        print(f"Juelich failed: {e}", file=sys.stderr)

elif atlas_name.lower() == "jhu_wm":
    # Try to load JHU WM tractography atlas file
    jhu_img = None
    for fname in ["JHU-ICBM-tracts-maxprob-thr25-2mm.nii.gz", "JHU-white-matter-tractography-1mm.nii.gz", 
                  "JHU-white-matter-tractography-2mm.nii.gz", "JHU-ICBM-tracts-maxprob-thr25-1mm.nii.gz"]:
        fpath = Path("/home/hamza/deep-disconnectome") / fname
        if not fpath.exists():
            fpath = Path("/home/hamza/SlicerDeepDisconnectome/DeepDisconnectome/Resources") / fname
        if fpath.exists():
            try:
                jhu_img = nib.load(str(fpath))
                print(f"Loaded JHU WM atlas from {fpath}")
                break
            except:
                pass
    
    if jhu_img is not None:
        try:
            from nilearn import image
            if jhu_img.shape != data.shape:
                jhu_img = image.resample_to_img(jhu_img, disco_img, interpolation='nearest')
            jhu_data = jhu_img.get_fdata()
            
            for label_id, info in JHU_WM_LABELS.items():
                short, full_name, func = info
                roi_mask = (jhu_data == label_id)
                inter_mask = mask & roi_mask
                inter = int(inter_mask.sum())
                if inter == 0: continue
                
                pct = 100 * inter / n_vox
                tract_total = int(roi_mask.sum())
                prop = 100 * inter / tract_total if tract_total else 0
                probs = data[inter_mask]
                lat = get_laterality(nib.affines.apply_affine(affine, np.array(np.where(inter_mask)).T))
                rows.append((short, full_name, func, lat, inter, tract_total, round(prop, 2), round(pct, 2), round(float(probs.mean()), 4),
                            round(float(np.median(probs)), 4), round(float(probs.max()), 4)))
        except Exception as e:
            print(f"JHU file-based failed: {e}", file=sys.stderr)
            jhu_img = None
    
    # Fallback: coordinate-based mapping
    if jhu_img is None:
        print("Using coordinate-based JHU WM mapping (atlas file not found)")
        tract_coords = {
            'Corticospinal tract (CST)': {'x': (-20, 20), 'y': (-40, 20), 'z': (-20, 60)},
            'Corpus callosum - Genu (GCC)': {'x': (-20, 20), 'y': (60, 100), 'z': (-10, 20)},
            'Corpus callosum - Body (BCC)': {'x': (-30, 30), 'y': (-10, 40), 'z': (10, 30)},
            'Corpus callosum - Splenium (SCC)': {'x': (-30, 30), 'y': (-80, -40), 'z': (10, 30)},
            'Superior longitudinal fasciculus (SLF)': {'x': (-60, -20), 'y': (-40, 40), 'z': (20, 60)},
            'Inferior fronto-occipital fasciculus (IFO)': {'x': (-50, -10), 'y': (-10, 60), 'z': (-20, 20)},
            'Uncinate fasciculus (UNC)': {'x': (-40, -10), 'y': (0, 50), 'z': (-30, -10)},
            'Cingulum - cingulate part (CGC)': {'x': (-20, 20), 'y': (-30, 40), 'z': (10, 40)},
            'Cingulum - hippocampal part (HCC)': {'x': (-30, -10), 'y': (-40, -10), 'z': (-10, 20)},
            'Fornix (FX)': {'x': (-10, 10), 'y': (-30, 10), 'z': (0, 20)},
            'Anterior corona radiata (ACR)': {'x': (-30, -10), 'y': (20, 60), 'z': (10, 40)},
            'Superior corona radiata (SCR)': {'x': (-30, -10), 'y': (-30, 20), 'z': (40, 70)},
            'Posterior corona radiata (PCR)': {'x': (-30, -10), 'y': (-60, -30), 'z': (20, 50)},
            'Anterior limb of internal capsule (ALIC)': {'x': (-25, -5), 'y': (0, 30), 'z': (-10, 20)},
            'Posterior limb of internal capsule (PLIC)': {'x': (-25, -5), 'y': (-20, 10), 'z': (0, 20)},
            'Retrolenticular part of internal capsule (RLIC)': {'x': (-30, -10), 'y': (-30, -10), 'z': (-5, 15)},
            'Superior fronto-occipital fasciculus (SFO)': {'x': (-40, -10), 'y': (20, 60), 'z': (10, 40)},
            'Tapetum (TAP)': {'x': (-40, -20), 'y': (-60, -30), 'z': (-5, 15)},
            'Corticobulbar tract (CBT)': {'x': (-20, 20), 'y': (-40, -10), 'z': (-30, -10)},
            'Middle cerebellar peduncle (MCP)': {'x': (-30, -10), 'y': (-60, -40), 'z': (-40, -20)},
            'Pontine crossing tract (PCT)': {'x': (-10, 10), 'y': (-40, -20), 'z': (-40, -20)},
        }
        
        coords = np.array(np.meshgrid(
            np.arange(data.shape[0]), np.arange(data.shape[1]), np.arange(data.shape[2]), indexing='ij'
        )).reshape(3, -1).T
        mni_coords = nib.affines.apply_affine(affine, coords)
        mask_flat = mask.flatten()
        disco_flat = data.flatten()
        
        for label_name, bounds in tract_coords.items():
            in_tract = (
                (mni_coords[:, 0] >= bounds['x'][0]) & (mni_coords[:, 0] <= bounds['x'][1]) &
                (mni_coords[:, 1] >= bounds['y'][0]) & (mni_coords[:, 1] <= bounds['y'][1]) &
                (mni_coords[:, 2] >= bounds['z'][0]) & (mni_coords[:, 2] <= bounds['z'][1])
            )
            inter_mask = in_tract & mask_flat
            inter = int(inter_mask.sum())
            if inter == 0: continue
            
            pct = 100 * inter / n_vox
            tract_total = int(in_tract.sum())
            prop = 100 * inter / tract_total if tract_total else 0
            probs = disco_flat[inter_mask]
            tract_mni = mni_coords[inter_mask]
            short, full_name, func = lookup_jhu_wm_info(label_name)
            rows.append((short, full_name, func, get_laterality(tract_mni), inter, tract_total, round(prop, 2), round(pct, 2),
                        round(float(probs.mean()), 4), round(float(np.median(probs)), 4), round(float(probs.max()), 4)))

elif atlas_name.lower() == "jhu_labels":
    # JHU-ICBM labels atlas (cerebellar/brainstem)
    labels_path = Path("/home/hamza/deep-disconnectome/JHU-ICBM-labels-2mm.nii.gz")
    if not labels_path.exists():
        labels_path = Path("/home/hamza/SlicerDeepDisconnectome/DeepDisconnectome/Resources/JHU-ICBM-labels-2mm.nii.gz")
    
    if labels_path.exists():
        try:
            from nilearn import image
            lab_img = nib.load(str(labels_path))
            if lab_img.shape != data.shape:
                lab_img = image.resample_to_img(lab_img, disco_img, interpolation='nearest')
            lab_data = lab_img.get_fdata()
            
            unique_labels = sorted(set(int(x) for x in lab_data.flatten() if x > 0))
            for label_id in unique_labels:
                roi_mask = (lab_data == label_id)
                inter_mask = mask & roi_mask
                inter = int(inter_mask.sum())
                if inter == 0: continue
                
                pct = 100 * inter / n_vox
                tract_total = int(roi_mask.sum())
                prop = 100 * inter / tract_total if tract_total else 0
                probs = data[inter_mask]
                lat = get_laterality(nib.affines.apply_affine(affine, np.array(np.where(inter_mask)).T))
                rows.append((f"JHU-{label_id}", f"JHU ICBM label {label_id}", '', lat,
                            inter, tract_total, round(prop, 2), round(pct, 2), round(float(probs.mean()), 4),
                            round(float(np.median(probs)), 4), round(float(probs.max()), 4)))
        except Exception as e:
            print(f"JHU Labels failed: {e}", file=sys.stderr)
    else:
        print(f"JHU Labels atlas file not found at {labels_path}", file=sys.stderr)

elif atlas_name.lower() == "aal3":
    # AAL3 atlas (VolBrain style)
    try:
        from nilearn import datasets, image
        aal = datasets.fetch_atlas_aal()
        aal_img = nib.load(aal.maps)
        aal_labels = aal.labels
        
        if aal_img.shape != data.shape:
            aal_img = image.resample_to_img(aal_img, disco_img, interpolation='nearest')
        aal_data = aal_img.get_fdata()
        
        for i, label in enumerate(aal_labels):
            if i == 0: continue  # background
            roi_mask = (aal_data == i)
            inter_mask = mask & roi_mask
            inter = int(inter_mask.sum())
            if inter == 0: continue
            
            pct = 100 * inter / n_vox
            tract_total = int(roi_mask.sum())
            prop = 100 * inter / tract_total if tract_total else 0
            probs = data[inter_mask]
            lat = get_laterality(nib.affines.apply_affine(affine, np.array(np.where(inter_mask)).T))
            full_name = str(label)
            func = guess_function(full_name)
            rows.append((full_name, full_name, func, lat, inter, tract_total, round(prop, 2), round(pct, 2), round(float(probs.mean()), 4),
                        round(float(np.median(probs)), 4), round(float(probs.max()), 4)))
    except Exception as e:
        print(f"AAL3 failed: {e}", file=sys.stderr)

elif atlas_name.lower() == "icbm_wmpm":
    # ICBM WM Probabilistic Map (50 labels, explicit L/R, 1mm native)
    wmpm_path = Path("/home/hamza/deep-disconnectome/ICBM_WMPM.nii")
    if not wmpm_path.exists():
        wmpm_path = Path("/home/hamza/SlicerDeepDisconnectome/DeepDisconnectome/Resources/ICBM_WMPM.nii")
    
    if wmpm_path.exists():
        try:
            from nilearn import image
            wmpm_img = nib.load(str(wmpm_path))
            # Resample to disconnectome space using disco_img as reference
            wmpm_img = image.resample_to_img(wmpm_img, disco_img, interpolation='nearest')
            wmpm_data = wmpm_img.get_fdata()
            
            for label_id, label_name in ICBM_WMPM_LABELS.items():
                roi_mask = (wmpm_data == label_id)
                inter_mask = mask & roi_mask
                inter = int(inter_mask.sum())
                if inter == 0: continue
                
                pct = 100 * inter / n_vox
                tract_total = int(roi_mask.sum())
                prop = 100 * inter / tract_total if tract_total else 0
                probs = data[inter_mask]
                # Laterality is explicit in label name, but also compute from coordinates
                overlap_vox = np.array(np.where(inter_mask)).T
                overlap_mni = nib.affines.apply_affine(affine, overlap_vox)
                laterality = get_laterality(overlap_mni)
                
                full_name, func = lookup_wmpm_info(label_name)
                rows.append((label_name, full_name, func, laterality, inter, tract_total, round(prop, 2), round(pct, 2), 
                            round(float(probs.mean()), 4), round(float(np.median(probs)), 4), round(float(probs.max()), 4)))
        except Exception as e:
            print(f"ICBM WMPM failed: {e}", file=sys.stderr)
    else:
        print(f"ICBM WMPM atlas file not found at {wmpm_path}", file=sys.stderr)

# Normalize rows to 11-tuple:
# (label, name, function, lat, overlap_vox, tract_vox, prop_disconnected_pct, pct_of_disconnectome, mean_prob, median_prob, max_prob)
norm = []
for r in rows:
    if len(r) == 7:
        label, lat, cnt, pct, mp, medp, mxp = r
        norm.append((label, '', '', lat, cnt, '', '', pct, mp, medp, mxp))
    elif len(r) == 9:
        label, name, func, lat, cnt, pct, mp, medp, mxp = r
        norm.append((label, name, func, lat, cnt, '', '', pct, mp, medp, mxp))
    else:
        norm.append(r)
rows = norm
# Sort by probability of disconnection (mean desc), then max desc, then overlap desc
rows.sort(key=lambda x: (-float(x[8]), -float(x[10]), -int(x[4])))

# Write TXT
with open(txt_path, 'w') as f:
    f.write(f"{atlas_name.upper()} Atlas — Disconnectome Overlap (threshold >{THRESH})\n")
    f.write(f"Input lesion: {os.path.basename(disco_path).replace('_disconnectome.nii.gz', '')}\n")
    f.write(f"Total disconnectome voxels: {n_vox}\n")
    f.write(f"Centroid (MNI mm): [{mni_centroid[0]:.2f}, {mni_centroid[1]:.2f}, {mni_centroid[2]:.2f}]\n\n")
    f.write(f"{'Region':<12} {'Name':<46} {'Function (short)':<52} {'Lat':>3} {'OvVox':>7} {'TractVox':>9} {'PropDis%':>9} {'%Disco':>8} {'MeanP':>8} {'MedP':>8} {'MaxP':>8}\n")
    f.write("-"*185 + "\n")
    for label, name, func, lat, cnt, tract_total, prop, pct, mp, medp, mxp in rows:
        tt = '' if tract_total == '' else str(tract_total)
        pr = '' if prop == '' else f"{float(prop):.2f}"
        f.write(f"{label:<12} {name:<46} {func:<52} {lat:>3} {cnt:>7} {tt:>9} {pr:>9} {pct:>7.2f} {mp:>8.4f} {medp:>8.4f} {mxp:>8.4f}\n")

# Write CSV
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Region', 'Name', 'Function_Short', 'Laterality', 'Overlap_Voxels', 'Tract_Total_Voxels',
               'Proportion_Disconnected_Percent', 'Percent_of_Disconnectome',
               'Mean_Probability', 'Median_Probability', 'Max_Probability'])
    for label, name, func, lat, cnt, tract_total, prop, pct, mp, medp, mxp in rows:
        w.writerow([label, name, func, lat, cnt, tract_total, prop, pct, mp, medp, mxp])

# Write XLSX
try:
    import openpyxl
    from openpyxl.styles import Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"{atlas_name.upper()}_Overlap"
    headers = ['Region', 'Name', 'Function_Short', 'Laterality', 'Overlap_Voxels', 'Tract_Total_Voxels',
              'Proportion_Disconnected_Percent', 'Percent_of_Disconnectome',
              'Mean_Probability', 'Median_Probability', 'Max_Probability']
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for label, name, func, lat, cnt, tract_total, prop, pct, mp, medp, mxp in rows:
        ws.append([label, name, func, lat, cnt, tract_total, prop, pct, mp, medp, mxp])
    for col in ws.columns:
        max_len = max(len(str(cell.value)) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 70)
    wb.save(xlsx_path)
    print("XLSX saved")
except ImportError:
    print("openpyxl not installed; skipping XLSX")

print(f"Report: {len(rows)} regions with overlap")
PYEOF

python /tmp/atlas_report.py "$OUT_NII" "$OUT_TXT" "$OUT_CSV" "$OUT_XLSX" "$ATLAS_NAME"

ok "Atlas report saved:"
echo "  TXT:  $OUT_TXT"
echo "  CSV:  $OUT_CSV"
[[ -f "$OUT_XLSX" ]] && echo "  XLSX: $OUT_XLSX"

echo
echo -e "${GRN}Done.${NC} Open $OUT_NII in Mango/Slicer to visualize."
