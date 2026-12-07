"""Handy: computation core (no GUI).

Input is one FreeSurfer recon-all subject folder:
  mri/T1.mgz, mri/transforms/talairach.xfm            slices (required)
  surf/?h.pial, surf/?h.white, surf/?h.sulc           pial contour overlay, pial band
  label/?h.aparc.annot                                pial band (precentral label)

Geometry: the image is the subject's own T1.mgz; talairach.xfm + Brett mni2tal
only choose the native plane that maps to Talairach z = c. In-plane sampling is rigid (0.5 native mm), so marks are
stored in native tkr RAS, the same space as lh.pial.

Output folder layout:
  slices/<sub>/z48.png ... meta.json contours.json, slices/subjects.json
  annotations.json (+ .bak), annotations_summary.csv
  pial_knob/<sub>.npz, pial_knob/knob_pial.csv, pial_knob/<sub>_pial_knob.png
  cache/{lh,rh}_envelope.npz
"""
import csv, json, math, os, shutil
from pathlib import Path
import numpy as np

__version__ = "1.0.0"

BRETT_UP = np.array([[0.9900, 0, 0], [0, 0.9688, 0.0460], [0, -0.0485, 0.9189]])
X0, X1, Y0, Y1, RES = -88.0, 88.0, -118.0, 84.0, 0.5   # native in-plane mm, origin above Talairach (0,0)
WINDOW = (0.0, 140.0)                                   # T1.mgz is intensity-normalised (white matter = 110)
DEFAULT_Z = [48.0, 49.0, 50.0, 51.0, 52.0]

SURF_DEPTH, FP_DIL, LOCAL, TOUCH = 3.0, 1.5, 30.0, 5.0  # mm
SPAN_Q = 0.05
ENV_R = 7.5
COL = {"L": np.array([0.96, 0.60, 0.10]), "R": np.array([0.88, 0.25, 0.98])}
HEMIS = (("L", "lh"), ("R", "rh"))


# ---------------------------------------------------------------- subject folders
def check_subject(d):
    """What a FreeSurfer subject folder offers. Returns dict(ok, can_slice, can_contour, can_band, missing=[...])."""
    d = Path(d)
    need_slice = ["mri/T1.mgz", "mri/transforms/talairach.xfm"]
    need_contour = ["surf/lh.pial", "surf/rh.pial"]
    need_band = need_contour + ["surf/lh.white", "surf/rh.white", "label/lh.aparc.annot", "label/rh.aparc.annot"]
    miss = lambda L: [f for f in L if not (d / f).is_file()]
    ms, mc, mb = miss(need_slice), miss(need_contour), miss(need_band)
    return dict(ok=not ms, can_slice=not ms, can_contour=not mc, can_band=not mb,
                missing=sorted(set(ms + mb)))


def find_subjects(path):
    """A subject folder itself, or every subject folder directly inside it (a SUBJECTS_DIR)."""
    p = Path(path).expanduser().resolve()
    if (p / "mri" / "T1.mgz").is_file():
        return [p]
    if not p.is_dir():
        return []
    return sorted(c for c in p.iterdir() if c.is_dir() and (c / "mri" / "T1.mgz").is_file())


def output_dir(subj_dir):
    """<subject>/hand_knob if writable, else ~/Documents/Handy/<subject>."""
    subj_dir = Path(subj_dir)
    out = subj_dir / "hand_knob"
    try:
        out.mkdir(exist_ok=True)
        t = out / ".write_test"; t.write_text("ok"); t.unlink()
        return out
    except OSError:
        out = Path.home() / "Documents" / "Handy" / subj_dir.name
        out.mkdir(parents=True, exist_ok=True)
        return out


# ---------------------------------------------------------------- slices
def read_xfm(path):
    lines = open(path).read().split("Linear_Transform")[1].split("=")[1].replace(";", " ").split()
    m = np.eye(4); m[:3, :] = np.array([float(v) for v in lines[:12]]).reshape(3, 4)
    return m


def tal_from_scanner(xfm):
    b = np.eye(4); b[:3, :3] = BRETT_UP
    return b @ xfm


def make_slices(sub, subj_dir, out_dir, zs):
    """Native-space axial slices at Talairach z levels -> <out_dir>/z*.png + meta.json."""
    import nibabel as nib
    from scipy.ndimage import map_coordinates
    from PIL import Image
    subj_dir, out_dir = Path(subj_dir), Path(out_dir)
    zs = sorted({float(z) for z in zs})
    img = nib.load(str(subj_dir / "mri" / "T1.mgz"))
    data = np.asarray(img.dataobj, dtype=np.float32)
    vox2ras = img.affine
    vox2tkr = img.header.get_vox2ras_tkr()
    s2t = tal_from_scanner(read_xfm(subj_dir / "mri" / "transforms" / "talairach.xfm"))
    t2s = np.linalg.inv(s2t)
    s2tkr = vox2tkr @ np.linalg.inv(vox2ras)
    L = t2s[:3, :3]
    n = s2t[2, :3] / np.linalg.norm(s2t[2, :3])
    u = L[:, 0] - (L[:, 0] @ n) * n; u /= np.linalg.norm(u)
    v = np.cross(n, u)
    spacing = 1.0 / np.linalg.norm(s2t[2, :3])

    nx = int(round((X1 - X0) / RES)) + 1
    ny = int(round((Y1 - Y0) / RES)) + 1
    cols, rows = np.meshgrid(np.arange(nx), np.arange(ny))
    s2vox = np.linalg.inv(vox2ras)
    lo, hi = WINDOW
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("z*.png"):
        old.unlink()
    files, pix2s = {}, {}
    for z in zs:
        p0 = (t2s @ [0, 0, z, 1])[:3]
        A = np.zeros((4, 3)); A[:3, 0] = RES * u; A[:3, 1] = -RES * v
        A[:3, 2] = p0 + X0 * u + Y1 * v; A[3, 2] = 1
        pix2s[z] = A
        pts = A @ np.stack([cols.ravel(), rows.ravel(), np.ones(cols.size)])
        vox = (s2vox @ pts)[:3]
        sl = map_coordinates(data, vox, order=3, mode="constant", cval=0).reshape(ny, nx)
        u8 = np.clip((sl - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        f = f"z{z:g}.png"; Image.fromarray(u8).save(out_dir / f); files[f"{z:g}"] = f

    meta = dict(subject=sub, z=zs, files=files, width=nx, height=ny, res_mm=RES,
                pix2scanner={f"{z:g}": pix2s[z].round(6).tolist() for z in zs},
                scanner2tkr=s2tkr.round(6).tolist(), scanner2tal=s2t.round(6).tolist(),
                native_mm_per_tal_z=round(float(spacing), 4),
                source="FreeSurfer recon mri/T1.mgz, native mm; plane chosen by talairach.xfm + Brett mni2tal",
                subject_dir=str(subj_dir), window=[float(lo), float(hi)])
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
    lst = out_dir.parent / "subjects.json"
    prev = json.load(open(lst)) if lst.exists() else []
    json.dump(sorted(set(prev) | {sub}), open(lst, "w"), indent=1)
    return meta


def _cut(p, f, A, s2t, k2s, res):
    """Pial / slice-plane intersection segments in pixel coordinates."""
    o, a0, a1 = A[:3, 2], A[:3, 0], A[:3, 1]
    n = np.cross(a0, a1); n /= np.linalg.norm(n); n *= np.sign(n @ s2t[2, :3])
    sc = (k2s @ np.c_[p, np.ones(len(p))].T)[:3].T - o
    h = sc @ n; uv = np.c_[sc @ a0, sc @ a1] / res ** 2
    hf = h[f]; pos = hf > 0; k = pos.any(1) & ~pos.all(1); ff, hf, pos = f[k], hf[k], pos[k]
    segs = []
    for e0, e1 in ((0, 1), (1, 2), (2, 0)):
        cross = pos[:, e0] != pos[:, e1]
        t = hf[:, e0] / (hf[:, e0] - hf[:, e1] + 1e-12)
        segs.append(np.where(cross[:, None], uv[ff[:, e0]] + t[:, None] * (uv[ff[:, e1]] - uv[ff[:, e0]]), np.nan))
    S = np.stack(segs, 1)
    ok = ~np.isnan(S[..., 0]); pts = S[ok].reshape(-1, 2, 2)
    return np.round(pts.reshape(-1), 1).tolist()


def make_contours(subj_dir, out_dir):
    import nibabel as nib
    subj_dir, out_dir = Path(subj_dir), Path(out_dir)
    m = json.load(open(out_dir / "meta.json"))
    k2s = np.linalg.inv(np.array(m["scanner2tkr"])); s2t = np.array(m["scanner2tal"])
    surf = {}
    for H, h in HEMIS:
        f = subj_dir / "surf" / f"{h}.pial"
        if f.is_file():
            surf[H] = nib.freesurfer.read_geometry(str(f))
    out = {z: {H: _cut(v, fc, np.array(A), s2t, k2s, m["res_mm"]) for H, (v, fc) in surf.items()}
           for z, A in m["pix2scanner"].items()}
    json.dump(out, open(out_dir / "contours.json", "w"), separators=(",", ":"))
    return out


# ---------------------------------------------------------------- gyrus overlay (own aparc precentral / postcentral)
GYR_RGB = {1: (235, 70, 55), 2: (60, 120, 235)}    # precentral red, postcentral blue
CS_RGB = (255, 225, 0)                            # central sulcus yellow
GYRI_VERSION = 1


def gyri_file(z):
    return f"g{float(z):g}.png"


def make_gyri(subj_dir, out_dir):
    """Per slice, an RGBA overlay g<z>.png: precentral / postcentral ribbon from the subject's own aparc (pixels within
    half the local thickness of the midthickness surface) and the central sulcus = in-plane boundary between the two,
    kept within 4 mm of both banks and inside the brain."""
    import nibabel as nib
    from PIL import Image
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    subj_dir, out_dir = Path(subj_dir), Path(out_dir)
    m = json.load(open(out_dir / "meta.json")); s2k = np.array(m["scanner2tkr"]); W, Hh = m["width"], m["height"]
    P, L, T = [], [], []
    for hi, (_, h) in enumerate(HEMIS):
        pv, _ = nib.freesurfer.read_geometry(str(subj_dir / "surf" / f"{h}.pial"))
        wv, _ = nib.freesurfer.read_geometry(str(subj_dir / "surf" / f"{h}.white"))
        a, _, names = nib.freesurfer.read_annot(str(subj_dir / "label" / f"{h}.aparc.annot"))
        names = [x.decode() if isinstance(x, bytes) else x for x in names]
        code = np.zeros(len(a), np.int16)
        code[a == names.index("precentral")] = 1; code[a == names.index("postcentral")] = 2
        P.append((pv + wv) / 2); L.append(code + 10 * hi); T.append(np.linalg.norm(pv - wv, axis=1))
    P, L, T = np.vstack(P), np.concatenate(L), np.concatenate(T); tree = cKDTree(P)
    c, r = np.meshgrid(np.arange(W), np.arange(Hh)); g3 = np.stack([c.ravel(), r.ravel(), np.ones(c.size)])
    files = {}
    for z, A in m["pix2scanner"].items():
        tk = (s2k @ (np.array(A) @ g3))[:3].T
        d, i = tree.query(tk, distance_upper_bound=6.0); ok = np.isfinite(d); ii = np.where(ok, i, 0)
        g = np.where(ok & (d <= np.maximum(0.5 * T[ii] + 0.35, 0.8)), L[ii], -1).reshape(Hh, W)
        t1 = np.asarray(Image.open(out_dir / m["files"][z]).convert("L"), float) / 255 * (WINDOW[1] - WINDOW[0]) + WINDOW[0]
        brain = ndi.binary_fill_holes(ndi.binary_closing(g >= 0, structure=np.ones((3, 3)), iterations=3))
        cs = np.zeros_like(brain)
        for off in (0, 10):
            pre, post = g == 1 + off, g == 2 + off
            if not pre.any() or not post.any(): continue
            dP, dQ = ndi.distance_transform_edt(~pre), ndi.distance_transform_edt(~post)
            side = dP < dQ
            edge = (side != np.roll(side, 1, 0)) | (side != np.roll(side, 1, 1))
            cs |= edge & (dP <= 4 / m["res_mm"]) & (dQ <= 4 / m["res_mm"]) & ((t1 < 100) | pre | post) & brain
        lab, n = ndi.label(cs, structure=np.ones((3, 3)))
        if n:
            sz = ndi.sum(cs, lab, range(1, n + 1)); cs = np.isin(lab, 1 + np.where(sz >= 6)[0])
        rgba = np.zeros((Hh, W, 4), np.uint8)
        for k, col in GYR_RGB.items():
            msk = (g == k) | (g == k + 10); rgba[msk, :3] = col; rgba[msk, 3] = 120
        rgba[cs, :3] = CS_RGB; rgba[cs, 3] = 255
        f = gyri_file(z); Image.fromarray(rgba, "RGBA").save(out_dir / f); files[z] = f
    json.dump(dict(version=GYRI_VERSION, files=files), open(out_dir / "gyri.json", "w"))
    return files


def gyri_ok(out_dir, meta):
    f = Path(out_dir) / "gyri.json"
    if not f.exists(): return False
    try:
        j = json.load(open(f))
    except Exception:
        return False
    return j.get("version") == GYRI_VERSION and set(j.get("files", {})) == set(meta["pix2scanner"]) and \
        all((Path(out_dir) / v).exists() for v in j["files"].values())


# ---------------------------------------------------------------- annotation summary
def _apply(m, p):
    q = list(p) + [1.0]
    return [sum(m[i][j] * q[j] for j in range(len(m[i]))) for i in range(3)]


def shape_summary(sub, z, sh, meta):
    pix = sh.get("pix") or []
    n = len(pix)
    area = length = None
    if sh["type"] == "outline" and n >= 3:
        a = cx = cy = 0.0
        for (x0, y0), (x1, y1) in zip(pix, pix[1:] + pix[:1]):
            c = x0 * y1 - x1 * y0; a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
        a /= 2.0
        cen = [cx / (6 * a), cy / (6 * a)] if abs(a) > 1e-9 else [sum(p[i] for p in pix) / n for i in (0, 1)]
        area = abs(a) * meta["res_mm"] ** 2
    else:
        cen = [sum(p[i] for p in pix) / max(n, 1) for i in (0, 1)]
        if sh["type"] == "trace" and n >= 2:
            length = sum(math.dist(p, q) for p, q in zip(pix, pix[1:])) * meta["res_mm"]
    A = meta["pix2scanner"].get(f"{z:g}")
    if A is None:
        return None
    scan = _apply(A, cen)
    tkr = _apply(meta["scanner2tkr"], scan); tal = _apply(meta["scanner2tal"], scan)
    r = lambda v: round(v, 2)
    return dict(subject=sub, z_tal=z, type=sh["type"], hemi=sh.get("hemi"), n_points=n,
                tkr_x=r(tkr[0]), tkr_y=r(tkr[1]), tkr_z=r(tkr[2]),
                scanner_x=r(scan[0]), scanner_y=r(scan[1]), scanner_z=r(scan[2]),
                tal_x=r(tal[0]), tal_y=r(tal[1]),
                area_mm2=None if area is None else round(area, 1),
                length_mm=None if length is None else round(length, 1), id=sh.get("id"))


SUMMARY_COLS = ["subject", "z_tal", "type", "hemi", "n_points", "tkr_x", "tkr_y", "tkr_z",
                "scanner_x", "scanner_y", "scanner_z", "tal_x", "tal_y", "area_mm2", "length_mm", "id"]


def save_annotations(out_dir, sub, ann_s, meta):
    """Write <out>/annotations.json (format: {"version":1,"subjects":{sub:{...}}}), .bak and the summary CSV."""
    out_dir = Path(out_dir)
    f = out_dir / "annotations.json"
    doc = json.load(open(f)) if f.exists() else {"version": 1, "subjects": {}}
    doc.setdefault("subjects", {})[sub] = ann_s
    if f.exists():
        shutil.copyfile(f, str(f) + ".bak")
    tmp = out_dir / "annotations.json.tmp"
    json.dump(doc, open(tmp, "w"), indent=1); os.replace(tmp, f)
    rows = []
    if meta:
        for z, shapes in sorted(ann_s.get("slices", {}).items(), key=lambda kv: float(kv[0])):
            rows += [r for r in (shape_summary(sub, float(z), sh, meta) for sh in shapes) if r]
    with open(out_dir / "annotations_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_COLS); w.writeheader(); w.writerows(rows)


def load_annotations(out_dir, sub):
    f = Path(out_dir) / "annotations.json"
    if not f.exists():
        return None
    return json.load(open(f)).get("subjects", {}).get(sub)


# ---------------------------------------------------------------- surfaces + envelope
def vertex_area(p, f):
    ta = 0.5 * np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
    va = np.zeros(len(p)); [np.add.at(va, f[:, i], ta / 3) for i in range(3)]
    return va


def envelope_of(pv, f, R, cache):
    """Outer envelope of a pial surface: ball-closing of radius R mm, smoothed, marching cubes.
    Returns envelope vertices/faces and, per pial vertex, depth below it and nearest envelope vertex."""
    from scipy.spatial import cKDTree
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache)
        if len(z["hd"]) == len(pv):
            return z["hv"], z["hf"], z["hd"], z["hi"]
    from scipy import ndimage
    from skimage import measure
    pv = pv.astype(np.float64); vox = .5; lo = pv.min(0) - R - 5
    shape = np.ceil((pv.max(0) + R + 5 - lo) / vox).astype(int) + 1
    wts = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [.5, .5, 0], [0, .5, .5], [.5, 0, .5],
                    [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    idx = np.floor((np.einsum("kj,fjd->fkd", wts, pv[f]).reshape(-1, 3) - lo) / vox).astype(int)
    vol = np.zeros(shape, bool); vol[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    solid = ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_dilation(vol, iterations=3)), iterations=3)
    closed = ndimage.distance_transform_edt(ndimage.distance_transform_edt(~solid, sampling=vox) <= R, sampling=vox) > R
    hv, hf, _, _ = measure.marching_cubes(ndimage.gaussian_filter(closed.astype(float), 1.0), .5, spacing=(vox,) * 3)
    hv = hv + lo + .5 * vox; hd, hi = cKDTree(hv).query(pv)
    cache.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cache, hv=hv, hf=hf, hd=hd, hi=hi)
    return hv, hf, hd, hi


def prepare_hemi(pial, faces, sulc, area, annot_path, env_cache):
    """Surface dict used by footprint/band."""
    import nibabel as nib
    from scipy.sparse import coo_matrix
    d = dict(pial=np.asarray(pial), faces=np.asarray(faces), sulc=np.asarray(sulc), area=np.asarray(area))
    d["hv"], _, d["depth"], d["hi"] = envelope_of(d["pial"], d["faces"], ENV_R, env_cache)
    lab, _, names = nib.freesurfer.read_annot(str(annot_path))
    names = [x.decode() if isinstance(x, bytes) else x for x in names]
    d["surf"] = d["depth"] <= SURF_DEPTH
    d["pre"] = d["surf"] & (lab == names.index("precentral"))
    d["post"] = d["surf"] & (lab == names.index("postcentral"))
    d["lab_pre"], d["lab_post"] = lab == names.index("precentral"), lab == names.index("postcentral")
    f = d["faces"]; i, j = np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]]; n = len(d["pial"])
    d["adj"] = coo_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n)).tocsr()
    return d


def surfaces_from_fs(subj_dir, cache_dir, progress=lambda msg: None):
    import nibabel as nib
    subj_dir = Path(subj_dir); out = {}
    for H, h in HEMIS:
        progress(f"reading {h} surfaces")
        p, f = nib.freesurfer.read_geometry(str(subj_dir / "surf" / f"{h}.pial"))
        w, _ = nib.freesurfer.read_geometry(str(subj_dir / "surf" / f"{h}.white"))
        sf = subj_dir / "surf" / f"{h}.sulc"
        sulc = nib.freesurfer.read_morph_data(str(sf)) if sf.is_file() else np.zeros(len(p))
        area = vertex_area((p + w) / 2, f)                       # midthickness
        cache = Path(cache_dir) / f"{h}_envelope.npz"
        progress(f"{h} envelope" + ("" if cache.exists() else " (first time, ~1 min)"))
        out[H] = prepare_hemi(p, f, sulc, area, subj_dir / "label" / f"{h}.aparc.annot", cache)
    return out


# ---------------------------------------------------------------- knob footprint + band
def _in_poly(pts, poly):
    """Even-odd point-in-polygon for many points (matplotlib Path.contains_points equivalent)."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    xi, yi = poly[:, 0][None], poly[:, 1][None]
    xj, yj = np.roll(poly[:, 0], 1)[None], np.roll(poly[:, 1], 1)[None]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
    return c.sum(1) % 2 == 1


def outline_samples(meta, zk, pix):
    pix = np.asarray(pix, float); lo, hi = np.floor(pix.min(0)), np.ceil(pix.max(0))
    c, r = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)); g = np.c_[c.ravel(), r.ravel()]
    g = g[_in_poly(g, pix)]
    if not len(g): g = pix
    A = np.array(meta["pix2scanner"][f"{float(zk):g}"]); s2k = np.array(meta["scanner2tkr"])
    sc = A @ np.c_[g, np.ones(len(g))].T
    return (s2k @ np.r_[sc[:3], np.ones((1, sc.shape[1]))])[:3].T


def footprint(d, pts):
    from scipy.spatial import cKDTree
    _, hit = cKDTree(d["hv"]).query(pts)
    near = cKDTree(d["hv"][np.unique(hit)]).query(d["hv"], distance_upper_bound=FP_DIL)[0] < np.inf
    return d["surf"] & near[d["hi"]]


def band(d, fp):
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    p = d["pial"]; empty = np.zeros(len(p), bool)
    if not fp.any(): return empty, np.nan
    c = p[fp].mean(0); loc = d["pre"] & (np.linalg.norm(p - c, axis=1) <= LOCAL)
    if loc.sum() < 10: return empty, np.nan
    ax = np.linalg.svd(p[loc] - p[loc].mean(0), full_matrices=False)[2][0]
    t = (p - c) @ ax; tf, w = t[fp], d["area"][fp]; o = np.argsort(tf); cw = np.cumsum(w[o]) / w.sum()
    t0, t1 = tf[o][np.searchsorted(cw, SPAN_Q)], tf[o][min(np.searchsorted(cw, 1 - SPAN_Q), len(o) - 1)]
    v = np.where(loc & (t >= t0) & (t <= t1))[0]
    if not len(v): return empty, t1 - t0
    _, lab = connected_components(d["adj"][v][:, v], directed=False)
    keep = np.unique(lab[cKDTree(p[fp]).query(p[v])[0] <= TOUCH])
    if not len(keep): keep = [lab[np.argmin(np.linalg.norm(p[v] - c, axis=1))]]
    m = empty.copy(); m[v[np.isin(lab, keep)]] = True
    return m, t1 - t0


def knob(ann_s, meta, surf):
    fp = {H: np.zeros(len(surf[H]["pial"]), bool) for H in "LR"}; info = {H: {"n": 0, "z": set()} for H in "LR"}
    for zk, shapes in (ann_s or {}).get("slices", {}).items():
        if f"{float(zk):g}" not in meta["pix2scanner"]:
            continue
        for sh in shapes:
            if sh["type"] != "outline" or len(sh["pix"]) < 3: continue
            H = sh["hemi"]; fp[H] |= footprint(surf[H], outline_samples(meta, zk, sh["pix"]))
            info[H]["n"] += 1; info[H]["z"].add(float(zk))
    out = {}
    for H in "LR":
        b, span = band(surf[H], fp[H]); out[H] = dict(fp=fp[H], band=b, span=span, **info[H])
    return out


def knob_rows(sub, surf, kn):
    rows = []
    for H in "LR":
        d, k = surf[H], kn[H]; ar = d["area"]; fa, ba = float(ar[k["fp"]].sum()), float(ar[k["band"]].sum())
        c = d["pial"][k["band"]].mean(0) if k["band"].any() else [np.nan] * 3
        ok = np.isfinite(k["span"])
        rows.append(dict(subject=sub, hemi=H, n_outlines=k["n"], z_tal=" ".join(f"{z:g}" for z in sorted(k["z"])),
                         footprint_mm2=round(fa, 1),
                         footprint_precentral_pct=round(100 * ar[k["fp"] & d["pre"]].sum() / fa) if fa else "",
                         footprint_postcentral_pct=round(100 * ar[k["fp"] & d["post"]].sum() / fa) if fa else "",
                         band_mm2=round(ba, 1), span_mm=round(float(k["span"]), 1) if ok else "",
                         mean_width_mm=round(float(ba / k["span"]), 1) if ok and ba and k["span"] > 0 else "",
                         tkr_x=round(float(c[0]), 1), tkr_y=round(float(c[1]), 1), tkr_z=round(float(c[2]), 1)))
    return rows


# ---------------------------------------------------------------- rendering (camera at +x)
def render_win(p, f, rgb, win=None, px=800, labels=None):
    from scipy.ndimage import binary_fill_holes, distance_transform_edt
    sg = 1; p = np.asarray(p, np.float64); rgb = np.asarray(rgb, np.float32)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]); nv = np.zeros_like(p)
    [np.add.at(nv, f[:, i], fn) for i in range(3)]; nv /= np.linalg.norm(nv, axis=1, keepdims=True) + 1e-9
    if win is None: win = (p[:, 1].min() - 3, p[:, 1].max() + 3, p[:, 2].min() - 3, p[:, 2].max() + 3)
    y0, y1, z0, z1 = win; sc = px / (y1 - y0); w, h = int(px), int(round((z1 - z0) * sc))
    ff = f[fn[:, 0] * sg > 0]; Y, Z = p[ff][..., 1], p[ff][..., 2]
    ff = ff[(Y.max(1) >= y0 - 2) & (Y.min(1) <= y1 + 2) & (Z.max(1) >= z0 - 2) & (Z.min(1) <= z1 + 2)]
    P2 = p[ff][..., 1:] * sc; nsub = np.clip(np.ceil(np.linalg.norm(P2 - P2[:, [1, 2, 0]], axis=2).max(1) * 1.5), 1, 64).astype(int)
    L0 = np.asarray(labels, np.int32) if labels is not None else np.zeros(len(p), np.int32)
    zb = np.full(h * w, -np.inf); col = np.ones((h * w, 3), np.float32); nor = np.zeros((h * w, 3), np.float32); lab = np.full(h * w, -1, np.int32)
    for nb in np.unique(nsub):
        tt = ff[nsub == nb]; bary = np.array([(i, j, nb - i - j) for i in range(nb + 1) for j in range(nb + 1 - i)], np.float32) / nb; dom = bary.argmax(1)
        CH = max(64, int(3e6 / len(bary)))
        for s0 in range(0, len(tt), CH):
            t = tt[s0:s0 + CH]; Q, C, N = (sum(a[t[:, i]][None] * bary[:, i, None, None] for i in range(3)).reshape(-1, 3) for a in (p, rgb, nv))
            Lb = L0[t][:, dom].T.reshape(-1)
            ix = ((Q[:, 1] - y0) * sc).astype(np.int64); iz = (h - 1 - (Q[:, 2] - z0) * sc).astype(np.int64); ok = (ix >= 0) & (ix < w) & (iz >= 0) & (iz < h)
            idx = iz[ok] * w + ix[ok]; dep = sg * Q[ok, 0]; np.maximum.at(zb, idx, dep); hit = dep >= zb[idx] - 1e-6
            col[idx[hit]] = C[ok][hit]; nor[idx[hit]] = N[ok][hit]; lab[idx[hit]] = Lb[ok][hit]
    hole = ~np.isfinite(zb).reshape(h, w); inside = binary_fill_holes(~hole); ind = distance_transform_edt(hole & inside, return_distances=False, return_indices=True)
    col = col.reshape(h, w, 3)[ind[0], ind[1]]; nor = nor.reshape(h, w, 3)[ind[0], ind[1]]; lab = lab.reshape(h, w)[ind[0], ind[1]]; nor /= np.linalg.norm(nor, axis=2, keepdims=True) + 1e-9
    Ld = np.array([sg * .8, .12, .58]); Ld /= np.linalg.norm(Ld); img = np.clip(col * (.42 + .72 * np.clip(nor @ Ld, 0, 1)[..., None]), 0, 1)
    img[~inside] = 1; lab[~inside] = -1
    return img, (y0, y1, z0, z1), lab


def basis(d, up):
    e1 = np.asarray(d, float); e1 /= np.linalg.norm(e1)
    e3 = np.asarray(up, float) - (np.asarray(up, float) @ e1) * e1; e3 /= np.linalg.norm(e3)
    return np.stack([e1, np.cross(e3, e1), e3])


DORSAL = basis([0, 0, 1], [0, 1, 0])          # from above, anterior up, subject right on the right


def base_rgb(sulc):
    sulc = np.asarray(sulc, float)
    lo, hi = np.percentile(sulc, [2, 98]) if sulc.std() > 0 else (0, 1)
    q = np.clip(sulc, lo, hi); g = (q - lo) / (hi - lo + 1e-9)
    return np.repeat((0.86 - 0.30 * g)[:, None], 3, 1)


def colour(d, k, H):
    rgb = base_rgb(d["sulc"]); rgb[k["band"]] = 0.1 * rgb[k["band"]] + 0.9 * COL[H]; return rgb


def _outline(img, lab, codes, width=1):
    from scipy.ndimage import binary_erosion, binary_dilation
    img = img.copy()
    for code in codes:
        m = lab == code
        if m.any():
            e = m & ~binary_erosion(m)
            if width > 1: e = binary_dilation(e, iterations=width - 1)
            img[e] = 0.1
    return img


def top_view(surf, kn, px=640):
    P = np.r_[surf["L"]["pial"], surf["R"]["pial"]]
    F = np.r_[surf["L"]["faces"], surf["R"]["faces"] + len(surf["L"]["pial"])]
    rgb = np.r_[colour(surf["L"], kn["L"], "L"), colour(surf["R"], kn["R"], "R")]
    lab = np.r_[(kn["L"]["fp"] & surf["L"]["pre"]).astype(np.int32), 2 * (kn["R"]["fp"] & surf["R"]["pre"]).astype(np.int32)]
    img, _, l = render_win(P @ DORSAL.T, F, rgb, px=px, labels=lab)
    return _outline(img, l, (1, 2))


def closeup(d, k, H, half=20.0, px=520):
    p, f = d["pial"], d["faces"]; m = k["band"] if k["band"].any() else k["fp"]
    c = p[m].mean(0); hv = d["hv"][d["hi"][m]]
    nrm = np.linalg.svd(hv - hv.mean(0), full_matrices=False)[2][2]
    if nrm @ (c - p.mean(0)) < 0: nrm = -nrm
    R = basis(nrm, [0, 1.0, 0]); qc = R @ c
    win = (qc[1] - half, qc[1] + half, qc[2] - half, qc[2] + half)
    img, _, l = render_win(p @ R.T, f, colour(d, k, H), win=win, px=px, labels=(k["fp"] & d["pre"]).astype(np.int32))
    return _outline(img, l, (1,), width=2)


def _font(size):
    from PIL import ImageFont
    for name in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def knob_figure(sub, surf, kn, path):
    """Top view (both hemis, band filled, precentral part of footprint outlined) + left/right close-ups."""
    from PIL import Image, ImageDraw
    to8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    top = to8(top_view(surf, kn, px=560))
    panels = []
    for H in "LR":
        k = kn[H]; side = "left" if H == "L" else "right"
        if k["band"].any() or k["fp"].any():
            im = to8(closeup(surf[H], k, H, px=460))
            title = f"{H} · {surf[H]['area'][k['band']].sum():.0f} mm²"
        else:
            im = Image.new("RGB", (460, 460), "white"); title = f"{H} · –"
        panels.append((im, title, H))
    pad, head = 18, 40
    W = pad + top.width + sum(p[0].width + pad for p in panels) + pad
    Hh = head + max([top.height] + [p[0].height for p in panels]) + pad
    fig = Image.new("RGB", (W, Hh), "white"); g = ImageDraw.Draw(fig); ft = _font(18); fs = _font(14)
    x = pad; fig.paste(top, (x, head)); g.text((x, 10), sub, fill=(30, 30, 30), font=ft)
    x += top.width + pad
    for im, title, H in panels:
        fig.paste(im, (x, head)); c = tuple(int(v * 200) for v in COL[H])
        g.text((x, 10), title, fill=c, font=ft)
        if not title.endswith("–"): g.text((x + im.width // 2 - 5, head + 4), "A", fill=(70, 70, 70), font=fs)
        x += im.width + pad
    fig.save(path)
    return path


# ---------------------------------------------------------------- static lateral views + live knob projection
LAT_PX = 1200
LAT_VERSION = 3
CAM = {"L": basis([-1, 0, 0], [0, 0, 1]),      # from the left: anterior on the image left
       "R": basis([1, 0, 0], [0, 0, 1])}       # from the right: anterior on the image right


def lateral_view(d, H, cache):
    """Lateral render of one hemisphere: sulc shading, precentral red / postcentral blue (tinted, dark border).
    Returns dict(img uint8 HxWx4 (transparent outside), vmap = pial vertex index per pixel (-1 outside), win, R)."""
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache)
        if int(z["version"]) == LAT_VERSION and int(z["nv"]) == len(d["pial"]):
            return dict(img=z["img"], vmap=z["vmap"], win=z["win"], R=z["R"], crop=z["crop"])
    R = CAM[H]; n = len(d["pial"])
    reg = np.zeros(n, np.int32); reg[d["lab_pre"]] = 1; reg[d["lab_post"]] = 2
    rgb = base_rgb(d["sulc"])
    for k, col in GYR_RGB.items():
        rgb[reg == k] = 0.45 * rgb[reg == k] + 0.55 * np.array(col) / 255
    img, win, vmap = render_win(d["pial"] @ R.T, d["faces"], rgb, px=LAT_PX, labels=np.arange(n, dtype=np.int32))
    rl = np.where(vmap >= 0, reg[np.clip(vmap, 0, None)], -1)
    img = _outline(img, rl, (1, 2))
    img8 = np.dstack([(np.clip(img, 0, 1) * 255).astype(np.uint8), np.where(vmap >= 0, 255, 0).astype(np.uint8)])
    win = np.array(win, float)
    ys, xs = np.nonzero(rl > 0)                                  # close-up window: the pre/postcentral strip + margin
    if len(xs):
        mg = 0.08 * max(np.ptp(xs), np.ptp(ys))
        crop = np.array([max(xs.min() - mg, 0), max(ys.min() - mg, 0), min(xs.max() + mg, rl.shape[1]), min(ys.max() + mg, rl.shape[0])])
    else:
        crop = np.array([0, 0, rl.shape[1], rl.shape[0]], float)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, img=img8, vmap=vmap.astype(np.int32), win=win, R=R, crop=crop, nv=n, version=LAT_VERSION)
    return dict(img=img8, vmap=vmap.astype(np.int32), win=win, R=R, crop=crop)


def footprints(ann_s, meta, surf):
    """Inside-out projection of every outline onto the pial surface (same footprint() as the band). {H: vertex mask}."""
    fp = {H: np.zeros(len(surf[H]["pial"]), bool) for H in surf}
    for zk, shapes in (ann_s or {}).get("slices", {}).items():
        if f"{float(zk):g}" not in meta["pix2scanner"]:
            continue
        for sh in shapes:
            H = sh.get("hemi")
            if sh.get("type") != "outline" or len(sh.get("pix", [])) < 3 or H not in surf: continue
            fp[H] |= footprint(surf[H], outline_samples(meta, zk, sh["pix"]))
    return fp


def knob_overlay(view, mask, H):
    """RGBA overlay of a vertex mask on a lateral view (side colour, dark border)."""
    from scipy.ndimage import binary_erosion
    vm = view["vmap"]; on = (vm >= 0) & mask[np.clip(vm, 0, None)]
    rgba = np.zeros(vm.shape + (4,), np.uint8)
    rgba[on, :3] = (COL[H] * 255).astype(np.uint8); rgba[on, 3] = 235
    edge = on & ~binary_erosion(on); rgba[edge, :3] = 20; rgba[edge, 3] = 255
    return rgba


def run_band(sub, subj_dir, out_dir, ann_s, progress=lambda msg: None):
    """Compute footprint + precentral band for one subject and write npz, csv, png. Returns rows and file paths."""
    out_dir = Path(out_dir)
    meta = json.load(open(out_dir / "slices" / sub / "meta.json"))
    surf = surfaces_from_fs(subj_dir, out_dir / "cache", progress)
    progress("projecting outlines to the pial surface")
    kn = knob(ann_s, meta, surf)
    q = out_dir / "pial_knob"; q.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(q / f"{sub}.npz", **{f"{k}_{H}": kn[H][k] for H in "LR" for k in ("band", "fp")},
                        **{f"fp_precentral_{H}": kn[H]["fp"] & surf[H]["pre"] for H in "LR"},
                        surf_depth_mm=SURF_DEPTH, fp_dilation_mm=FP_DIL)
    rows = knob_rows(sub, surf, kn)
    with open(q / "knob_pial.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    progress("rendering figure")
    png = knob_figure(sub, surf, kn, q / f"{sub}_pial_knob.png")
    return dict(rows=rows, png=str(png), csv=str(q / "knob_pial.csv"), npz=str(q / f"{sub}.npz"))
