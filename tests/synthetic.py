"""A made-up FreeSurfer subject (no human data): two smooth half-ellipsoid "hemispheres", each with one groove as the
central sulcus, precentral in front of it and postcentral behind. Used by the tests, and handy for trying the app:

    python tests/synthetic.py /tmp/handy-demo
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

C_RAS = np.array([3.0, -7.0, 11.0])          # scanner = tkr + C_RAS, so mixing up the two spaces fails the tests
SEMI = np.array([31.0, 78.0, 56.0])          # ellipsoid semi-axes, mm
CENTRE = {"lh": np.array([-34.0, 0.0, 0.0]), "rh": np.array([34.0, 0.0, 0.0])}
THICK, GYRUS, DEEP, WIDTH = 2.5, 14.0, 12.0, 2.5   # cortex, gyrus width, sulcus depth and half-width, mm
XFM = np.array([[1.05, 0, 0, 1.0], [0, 1.04, 0.05, -2.0], [0, -0.05, 1.12, 3.0]])


def icosphere(n):
    t = (1 + 5 ** .5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(n):
        e = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        a, b, c = (inv.reshape(3, -1) + len(v))
        v = np.r_[v, v[u].mean(1)]
        f = np.r_[np.c_[f[:, 0], a, c], np.c_[f[:, 1], b, a], np.c_[f[:, 2], c, b], np.c_[a, b, c]]
    return v / np.linalg.norm(v, axis=1, keepdims=True), f


def radius(d):
    """Distance from the hemisphere centre to the pial surface along unit vectors d, and the sulcal depth there."""
    r = 1 / np.maximum(np.linalg.norm(d / SEMI, axis=-1), 1e-6)
    y, up = d[..., 1] * r, d[..., 2] * r
    depth = DEEP * np.exp(-0.5 * (y / WIDTH) ** 2) * np.clip((up - 5) / 15, 0, 1)
    return r - depth, depth


def make_subject(folder, subdivisions=6):
    folder = Path(folder)
    for d in ("mri/transforms", "surf", "label"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    sphere, faces = icosphere(subdivisions)
    for h in ("lh", "rh"):
        r, depth = radius(sphere)
        pial, white = CENTRE[h] + sphere * r[:, None], CENTRE[h] + sphere * (r - THICK)[:, None]
        nib.freesurfer.write_geometry(str(folder / "surf" / f"{h}.pial"), pial, faces)
        nib.freesurfer.write_geometry(str(folder / "surf" / f"{h}.white"), white, faces)
        nib.freesurfer.write_morph_data(str(folder / "surf" / f"{h}.sulc"), depth)
        y, up = pial[:, 1], pial[:, 2]
        lab = np.zeros(len(pial), int)
        lab[(up > 5) & (y >= 0) & (y < GYRUS)] = 1
        lab[(up > 5) & (y < 0) & (y > -GYRUS)] = 2
        ctab = np.array([[25, 5, 25, 0], [60, 20, 220, 0], [220, 20, 20, 0]])
        nib.freesurfer.write_annot(str(folder / "label" / f"{h}.aparc.annot"), lab, ctab,
                                   ["unknown", "precentral", "postcentral"], fill_ctab=True)

    # conformed 256^3 volume, 1 mm, white matter = 110 like FreeSurfer's T1.mgz
    v2tkr = np.array([[-1, 0, 0, 128], [0, 0, 1, -128], [0, -1, 0, 128], [0, 0, 0, 1]], float)
    vol = np.zeros((256,) * 3, np.uint8)
    i = np.stack(np.meshgrid(*[np.arange(256, dtype=np.float32)] * 3, indexing="ij"), -1)
    tkr = i @ v2tkr[:3, :3].T.astype(np.float32) + v2tkr[:3, 3].astype(np.float32)
    for c in CENTRE.values():
        q = tkr - c.astype(np.float32); dist = np.linalg.norm(q, axis=-1)
        r, _ = radius(q / np.maximum(dist, 1e-3)[..., None])
        vol[dist <= r] = 70; vol[dist <= r - THICK] = 110
    affine = v2tkr.copy(); affine[:3, 3] += C_RAS
    nib.save(nib.MGHImage(vol, affine), str(folder / "mri" / "T1.mgz"))
    rows = "\n".join(" ".join(f"{x:.6f}" for x in r) for r in XFM)
    (folder / "mri/transforms/talairach.xfm").write_text(
        f"MNI Transform File\n% synthetic\n\nTransform_Type = Linear;\nLinear_Transform =\n{rows};\n")
    return folder


if __name__ == "__main__":
    print(make_subject(Path(sys.argv[1]) / "synthetic"))
