#!/usr/bin/env python3
import os
import sys

import nibabel as nib
import numpy as np
import torch

from my_torch_model_fm import UNet3D

if len(sys.argv) < 3:
    print("usage: run_one.py <input_lesion.nii.gz> <output_disconnectome.nii.gz>")
    sys.exit(1)

inp, outp = sys.argv[1], sys.argv[2]
if not os.path.exists(inp):
    print(f"Input lesion not found: {inp}")
    sys.exit(2)

root = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# refs
aff = nib.load(os.path.join(root, "affine_image.nii.gz"))
wm_np = nib.load(os.path.join(root, "normalized_average_transformed_new.nii.gz")).get_fdata().astype(np.float32)
wm_t = torch.from_numpy(wm_np).unsqueeze(0)  # 1,96,96,96
mask_data = torch.from_numpy(wm_np).to(device).float()  # 96x96x96 WM probability mask

# load lesion
les = nib.load(inp).get_fdata().astype(np.float32)
print("input shape:", les.shape, "nonzero:", int((les != 0).sum()))

# resample to 91x109x91 (2mm MNI grid) then to 96x96x96 for model
les_t = torch.from_numpy(les).unsqueeze(0).unsqueeze(0)  # 1,1,H,W,D
# first to 91,109,91 (match affine_image grid / model output space)
les_91 = torch.nn.functional.interpolate(les_t, size=(91, 109, 91), mode="nearest")
# then to 96x96x96 for model input
les_96 = torch.nn.functional.interpolate(les_91, size=(96, 96, 96), mode="nearest")
les_96 = les_96.squeeze(0)  # 1,96,96,96
print("lesion 96 shape:", les_96.shape)

x = torch.cat([les_96, wm_t], dim=0).unsqueeze(0).to(device)  # 1,2,96,96,96
print("input tensor:", x.shape)

# model
model = UNet3D(in_channels=2, out_channels=1, num_filters=8).to(device)
ckpt = torch.load(os.path.join(root, "trained_model.pt"), map_location=device)
if isinstance(ckpt, dict) and "state_dict" in ckpt:
    ckpt = ckpt["state_dict"]
model.load_state_dict(ckpt)
model.eval()

with torch.no_grad():
    y = model(x)  # 1,1,96,96,96
    y = y * mask_data.unsqueeze(0).unsqueeze(0)
    y = y.squeeze().cpu().numpy()

print("pred shape:", y.shape, "range:", float(y.min()), float(y.max()))

# back to 91x109x91
y_t = torch.from_numpy(y).unsqueeze(0).unsqueeze(0)
y_91 = torch.nn.functional.interpolate(y_t, size=(91, 109, 91), mode="trilinear", align_corners=False)
y_91 = y_91.squeeze().numpy().astype(np.float32)

out_img = nib.Nifti1Image(y_91, affine=aff.affine, header=aff.header)
nib.save(out_img, outp)
print("saved:", outp)
print("output shape:", y_91.shape, "range:", float(y_91.min()), float(y_91.max()))
