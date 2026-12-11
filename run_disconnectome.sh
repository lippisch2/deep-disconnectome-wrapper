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
    echo "1) Juelich Histological Atlas (cytoarchitectonic; fetched via nilearn)"
    echo "2) JHU ICBM-DTI-81 WM Tractography (20 tracts, maxprob-thr25-2mm, bundled)  ← RECOMMENDED"
    echo "3) JHU ICBM-DTI-81 WM Labels (48 labels, bundled)"
    echo "4) AAL (Automated Anatomical Labeling; fetched via nilearn)"
    echo "5) ICBM WM Probabilistic Map (WMPM, 50 labels L/R, 1mm native, bundled)   ← GOLD STANDARD"
    echo
    read -rp "Choice [1/2/3/4/5] [2]: " choice
    choice="${choice:-2}"
    case "$choice" in
        1) ATLAS="juelich"; ATLAS_NAME="Juelich" ;;
        2) ATLAS="jhu_wm"; ATLAS_NAME="JHU_WM" ;;
        3) ATLAS="jhu_labels"; ATLAS_NAME="JHU_Labels" ;;
        4) ATLAS="aal"; ATLAS_NAME="AAL" ;;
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
"$VENV/bin/python" "$RUN_PY" "$LESION" "$OUT_NII"
ok "Disconnectome saved: $OUT_NII"

# ---- run atlas lookup ----
info "Generating ${ATLAS_NAME} atlas report (with laterality & probability)..."

"$VENV/bin/python" "${SCRIPT_DIR}/report.py" "$OUT_NII" "$OUT_TXT" "$OUT_CSV" "$OUT_XLSX" "$ATLAS_NAME" "$SCRIPT_DIR"

ok "Atlas report saved:"
echo "  TXT:  $OUT_TXT"
echo "  CSV:  $OUT_CSV"
[[ -f "$OUT_XLSX" ]] && echo "  XLSX: $OUT_XLSX"

echo
echo -e "${GRN}Done.${NC} Open $OUT_NII in Mango/Slicer to visualize."
