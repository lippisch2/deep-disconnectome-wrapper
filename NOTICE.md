# NOTICE / Third-Party Components

This repository bundles or depends on third-party material that is **not**
covered by the top-level MIT license (see `LICENSE`). By using this repository
you agree to the respective upstream terms.

## 1. Vendored upstream model code

- `my_torch_model_fm.py` is a copy of the model definition from the upstream
  project **annamatsulevits/deep-disconnectome**
  (https://github.com/annamatsulevits/deep-disconnectome), which describes
  itself as the code for "Deep Disconnectome: A deep learning framework for
  lesion-based white matter disconnection mapping".
- The upstream repository **does not declare a license** (no LICENSE file,
  `licenseInfo: null` at time of writing). It is redistributed here only to
  make the bundled pre-trained weights loadable; rights remain with the
  upstream author(s). If you intend to redistribute or commercially use this
  component, obtain permission from the upstream author first.

## 2. Pre-trained model weights

- `trained_model.pt` — trained 3D U-Net (2 input channels, 8 base filters)
  taken from/derived from the upstream project above. Same caveats as (1).

## 3. Bundled atlas / reference images

| File | Source / provenance | Notes |
|------|--------------------|-------|
| `JHU-ICBM-tracts-maxprob-thr25-2mm.nii.gz` | JHU ICBM-DTI-81 white-matter tractography atlas (max-prob thresholded at 25%), widely redistributed via FSL | Distributed by Johns Hopkins / FSL. Use subject to the JHU/FSL atlas terms; cite Mori et al. / Wakana et al. as applicable. |
| `JHU-ICBM-labels-2mm.nii.gz` | JHU ICBM-DTI-81 white-matter labels atlas | Same provenance/terms as above. |
| `ICBM_WMPM.nii` | ICBM-DTI-81 White Matter Parcellation Map (Mori et al.) | Distributed by the ICBM/Johns Hopkins. Check current terms before redistribution. |
| `normalized_average_transformed_new.nii.gz` | Normalized WM template reference used by the upstream model | Provenance inherited from upstream project. |
| `affine_image.nii.gz` | Output geometry/header reference used by the upstream model | Provenance inherited from upstream project. |

These atlases are redistributed here for research convenience. They are **not**
original works of this repository, and no warranty is given. If you are unsure
whether your use and redistribution is permitted, remove them and fetch them
from the official sources (see below) instead.

## 4. Fetching reference atlases at setup time (alternative)

The Juelich and AAL atlases are fetched automatically at run time via
`nilearn.datasets` (cached in `~/nilearn_data/`). For the bundled atlases,
request them from their official distributors (FSL / ICBM) and place them next
to `run_one.py`. This repository is primarily intended as a research
convenience; confirm redistribution rights before forking/copying wholesale.

## 5. Suggested citations

- Matsulevits et al., "Deep Disconnectome: A deep learning framework for
  lesion-based white matter disconnection mapping."
- Mori S. *et al.* / Wakana S. *et al.* — ICBM-DTI-81 / JHU white matter
  atlas series (as applicable to the atlas you use).

If you are the rights holder of any component in this repository and want it
removed or re-attributed, please open an issue.
