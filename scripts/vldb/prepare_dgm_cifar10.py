"""Build the three real-vs-generated CIFAR-10 datasets of the PVLDB paper (StyleGAN2, iDDPM and WGAN-GP).

The image sets are those released with dgm-eval (Stein et al., NeurIPS 2023; download links in the README of
https://github.com/layer6ai-labs/dgm-eval): CIFAR10.zip (the real images, of which the 50,000 training images are
used) and CIFAR10-StyleGAN2-ada.zip, CIFAR10-iDDPM-DDIM.zip and CIFAR10-WGAN-GP.zip (100,000 generated images each),
all placed in RAW_DIR. Each image gets the 2048-d pool3 feature of the Inception-v3 network that FID uses
(pytorch-fid, on a CUDA GPU). The script writes one float32 matrix per image set to FEAT_DIR and then builds one
qalsh4c dataset per generator in DATASET_ROOT/cifar10-<generator>, with A = the real training images and B = the
images of that generator (A.bin, B.bin, metadata.json). common.sh points DIR[cifar10-*] to ~/datasets/qalsh4c.

usage: prepare_dgm_cifar10.py RAW_DIR FEAT_DIR DATASET_ROOT
"""
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch
from PIL import Image
from pytorch_fid.inception import InceptionV3

RAW, FEAT, ROOT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FEAT, exist_ok=True)
DEV = "cuda"
BATCH = 250
B_SIZE = 100_000

SETS = {
    # name: (zip file, member filter)
    "real-train": ("CIFAR10.zip", lambda n: n.startswith("CIFAR10/train/")),
    "stylegan2": ("CIFAR10-StyleGAN2-ada.zip", lambda n: True),
    "iddpm": ("CIFAR10-iDDPM-DDIM.zip", lambda n: True),
    "wgangp": ("CIFAR10-WGAN-GP.zip", lambda n: True),
}
DATASETS = {
    "cifar10-stylegan2": "stylegan2",
    "cifar10-iddpm": "iddpm",
    "cifar10-wgangp": "wgangp",
}

model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(DEV)


def embed(zip_name, keep):
    z = zipfile.ZipFile(os.path.join(RAW, zip_name))
    names = sorted(n for n in z.namelist() if n.lower().endswith(".png") and keep(n))
    out = np.empty((len(names), 2048), dtype=np.float32)
    for s in range(0, len(names), BATCH):
        imgs = []
        for n in names[s:s + BATCH]:
            im = Image.open(io.BytesIO(z.read(n))).convert("RGB")
            imgs.append(torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()))
        x = torch.stack(imgs).permute(0, 3, 1, 2).float().div_(255.0).to(DEV)
        with torch.no_grad():
            f = model(x)[0].squeeze(-1).squeeze(-1)
        out[s:s + len(imgs)] = f.cpu().numpy()
    return names, out


for name, (zf, keep) in SETS.items():
    path = os.path.join(FEAT, f"{name}.npy")
    if os.path.exists(path):
        continue
    t0 = time.time()
    names, feats = embed(zf, keep)
    np.save(path, feats)
    with open(os.path.join(FEAT, f"{name}.names.txt"), "w") as fh:
        fh.write("\n".join(names) + "\n")
    print(f"{name}: {feats.shape} in {time.time() - t0:.0f}s, mean {feats.mean():.4f}", flush=True)

real = np.load(os.path.join(FEAT, "real-train.npy"))
assert real.shape == (50_000, 2048), real.shape
for ds, gen in DATASETS.items():
    b = np.load(os.path.join(FEAT, f"{gen}.npy"))[:B_SIZE]
    d = os.path.join(ROOT, ds)
    os.makedirs(d, exist_ok=True)
    real.astype(np.float32).tofile(os.path.join(d, "A.bin"))
    b.astype(np.float32).tofile(os.path.join(d, "B.bin"))
    meta = {
        "num_dimensions": 2048,
        "num_points": {"a": int(real.shape[0]), "b": int(b.shape[0])},
        "chamfer_distances": {"l1": {"ab": None, "ba": None}, "l2": {"ab": None, "ba": None}},
    }
    with open(os.path.join(d, "metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=4)
    print(f"{ds}: A {real.shape} B {b.shape}", flush=True)
print("ALLDONE", flush=True)
