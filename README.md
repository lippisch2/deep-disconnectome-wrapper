# deep-disconnectome-wrapper

**Disconnectome mapping from lesion masks using a 3D U-Net, with multi-atlas tract/region overlap reporting.**

This is a standalone, runnable fork of the original [deep-disconnectome](https://github.com/annamatsulevits/deep-disconnectome) by Anna Matsulevits et al., extended with:
- A self-contained TUI runner (`run_disconnectome.sh`)
- Real atlas files (ICBM WMPM, JHU tractography, JHU labels) bundled
- 5 atlas options for reporting: ICBM WMPM (gold standard), JHU WM, JHU labels, Juelich, AAL3
- Verbose tract names + short function descriptions
- Disconnection proportion (% of tract disconnected) + disconnectome share
- Sorting by disconnection probability (mean → max → overlap)
- TXT / CSV / XLSX reports
- 3D Slicer extension notes (not bundled in this repo)

---

## Quick Start

### Prerequisites
- Linux / macOS / WSL2
- Python 3.10+ (venv recommended)
- CUDA optional (runs on CPU)

### Install
```bash
git clone https://github.com/lippisch2/deep-disconnectome.git
cd deep-disconnectome

# Create venv and install deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
(Or: `pip install torch nibabel nilearn pandas openpyxl`)

> This fork is inference-only. The original model definition (`my_torch_model_fm.py`) is vendored here so the pre-trained `trained_model.pt` (2-channel 3D U-Net, 8 base filters, lesion + WM template → disconnectome probability map) can run standalone.

### Run (TUI)
```bash
./run_disconnectome.sh
```
Prompts:
1. **Lesion mask path** — binary NIfTI in MNI space (any resolution; auto-resampled)
2. **Atlas choice** (1–5):
   ```
   1) Juelich Histological Atlas (cytoarchitectonic, GM+WM; fetched via nilearn)
   2) JHU ICBM-DTI-81 WM Tractography (20 tracts, maxprob-thr25-2mm; bundled)
   3) JHU ICBM-DTI-81 WM Labels (48 labels; bundled)
   4) AAL (Automated Anatomical Labeling; fetched via nilearn)
   5) ICBM WM Probabilistic Map (WMPM, 50 labels L/R, 1mm native; bundled)  ← GOLD STANDARD
   ```

### Outputs (saved next to input lesion)
| File | Description |
|------|-------------|
| `<lesion>_disconnectome.nii.gz` | Probability map (91×109×91, 2 mm MNI152) |
| `<lesion>_<atlas>_report.txt` | Human-readable table |
| `<lesion>_<atlas>_report.csv` | Machine-readable |
| `<lesion>_<atlas>_report.xlsx` | Excel with formatted columns |

---

## Atlas Details

| Atlas | Labels | Type | Source |
|-------|--------|------|--------|
| **ICBM WMPM** | 50 (L/R pairs + midline) | WM tract parcellation (Type I) | ICBM-DTI-81 White Matter Parcellation Map — `ICBM_WMPM.nii` (1 mm, 181×217×181) |
| **JHU WM** | 20 | Probabilistic tractography (maxprob-thr25) | `JHU-ICBM-tracts-maxprob-thr25-2mm.nii.gz` |
| **JHU Labels** | 48 | WM labels (JHU ICBM-DTI-81) | `JHU-ICBM-labels-2mm.nii.gz` |
| **Juelich** | 100+ | Cytoarchitectonic (histological) | `nilearn.datasets.fetch_atlas_juelich('maxprob-thr25-2mm')` (downloaded/cached) |
| **AAL** | 116 ROIs (nilearn AAL) | GM parcellation | `nilearn.datasets.fetch_atlas_aal()` (downloaded/cached) |

### ICBM WMPM — label map (explicit L/R)
```
 1 MCP        2 PCT        3 GCC        4 BCC        5 SCC
 6 FX         7 CST-L      8 CST-R      9 ML-L      10 ML-R
11 ICP-L     12 ICP-R     13 SCP-L     14 SCP-R     15 CP-L
16 CP-R      17 ALIC-L    18 ALIC-R    19 PLIC-L    20 PLIC-R
21 RLIC-L    22 RLIC-R    23 ACR-L     24 ACR-R     25 SCR-L
26 SCR-R     27 PCR-L     28 PCR-R     29 PTR-L     30 PTR-R
31 SS-L      32 SS-R      33 EC-L      34 EC-R      35 CGC-L
36 CGC-R     37 CGH-L     38 CGH-R     39 FX/ST-L   40 FX/ST-R
41 SLF-L     42 SLF-R     43 SFO-L     44 SFO-R     45 IFO-L
46 IFO-R     47 UNC-L     48 UNC-R     49 TAP-L     50 TAP-R
```
*MCP/PCT/GCC/BCC/SCC/FX are midline (laterality = B).*

---

## Report Columns

| Column | Meaning |
|--------|---------|
| **Region** | Short tract code (e.g., `SCC`, `ACR-L`) |
| **Name** | Full anatomical name |
| **Function_Short** | One-line functional summary |
| **Laterality** | `L` / `R` / `B` (bilateral/midline) |
| **Overlap_Voxels** | Voxels where disconnectome > threshold AND tract > 0 |
| **Tract_Total_Voxels** | Total tract voxels in atlas (same 91×109×91 space) |
| **Proportion_Disconnected_Percent** | `Overlap / Tract_Total × 100` — **how much of this tract is hit** |
| **Percent_of_Disconnectome** | `Overlap / Total_Disconnectome_Voxels × 100` — share of whole map |
| **Mean_Probability** | Mean disconnectome probability in overlap (sort key #1) |
| **Median_Probability** | Median probability in overlap |
| **Max_Probability** | Peak probability in overlap (sort key #2) |

**Sort order**: Mean ↓ → Max ↓ → Overlap ↓

---

## Pipeline (what `run_one.py` does)

```
Input lesion (any res, MNI)
        │
        ▼
Resample to 181×217×181 (1 mm) ──▶ 91×109×91 (2 mm) ──▶ 96×96×96 (pad)
        │                                              │
        │                     normalized_average_transformed_new.nii.gz (WM template)
        │                                              │
        └────────────── concat (2 ch) ─────────────────┘
                              │
                              ▼
                    UNet3D (trained_model.pt)
                    2 ch → 1 ch, 8 base filters
                              │
                              ▼
                    Sigmoid → probability map
                              │
                              ▼
              Mask by WM template (zero non-WM)
                              │
                              ▼
              Resize back to 91×109×91 (trilinear)
                              │
                              ▼
              Save with affine_image.nii.gz affine/header
```

---

## 3D Slicer Extension

A Slicer extension was planned but is **not bundled** in this repository snapshot. The core CLI/TUI (`run_disconnectome.sh` + `run_one.py` + `report.py`) is the supported interface.

---

## Original Repository

This project originated from:
- **Upstream**: https://github.com/annamatsulevits/deep-disconnectome
- **Paper**: "Deep Disconnectome: A deep learning framework for lesion-based white matter disconnection mapping" (Matsulevits et al.)
- **Model**: 3D U-Net trained on simulated lesions → ground-truth disconnectomes (FSL probtrackx)

### Key differences from upstream
| Upstream | This fork |
|----------|-----------|
| Training scripts, data prep, evaluation | Inference-only, pre-trained model |
| Hardcoded paths, no CLI | `run_disconnectome.sh` TUI + `run_one.py` CLI (repo-relative paths) |
| Single atlas (JHU coordinate fallback) | 5 atlas options; bundled JHU/WMPM + nilearn Juelich/AAL (coordinate fallback only if atlas file missing) |
| Basic overlap counts | Proportion disconnected, verbose names, functions, multi-format reports |
| No Slicer integration | Full Slicer extension with UI |

---

## Citation

If you use this, please cite the original work:
```
Matsulevits A, et al. "Deep Disconnectome: A deep learning framework 
for lesion-based white matter disconnection mapping." 
NeuroImage (or relevant venue).
```

And acknowledge this fork for the packaging/atlas/reporting additions.

---

## License

- **This packaging/wrapper code** (`run_disconnectome.sh`, `run_one.py`,
  `report.py`, `atlas_lookup.py`): MIT — see `LICENSE`.
- **`my_torch_model_fm.py`** is vendored from the upstream
  [annamatsulevits/deep-disconnectome](https://github.com/annamatsulevits/deep-disconnectome),
  which declares no license; see `NOTICE.md`.
- **Bundled model weights and atlas images** (`trained_model.pt`,
  `ICBM_WMPM.nii`, `JHU-ICBM-*.nii.gz`, WM template, affine reference) are
  third-party material; see `NOTICE.md` for provenance and redistribution
  caveats. If you cannot accept those terms, remove the bundled files and
  fetch them from the official upstream sources.
- No warranty is provided; this is a research tool, not a clinical device.
