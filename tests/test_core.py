import csv, json, shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

import hk_core as hk
import synthetic
from conftest import outline


@pytest.fixture(scope="module")
def made(recon, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    meta = hk.make_slices("s", recon, out / "slices" / "s", [48, 50, 52])
    return out, meta


def pix_to(meta, z, cr):
    s = np.array(meta["pix2scanner"][f"{z:g}"]) @ np.c_[cr, np.ones(len(cr))].T
    return (np.array(meta["scanner2tkr"]) @ s)[:3].T, (np.array(meta["scanner2tal"]) @ s)[:3].T


def test_find_and_check(recon, tmp_path):
    assert hk.find_subjects(recon) == [recon.resolve()] == hk.find_subjects(recon.parent)
    assert hk.find_subjects(tmp_path) == []
    assert hk.check_subject(recon)["can_band"] and not hk.check_subject(tmp_path)["can_slice"]


def test_slice_is_a_talairach_plane_with_rigid_pixels(made):
    _, m = made
    cr = np.array([[0, 0], [100, 0], [0, 100], [300, 350]], float)
    for z in m["z"]:
        tkr, tal = pix_to(m, z, cr)
        assert np.allclose(tal[:, 2], z, atol=1e-3)
        assert np.allclose(np.linalg.norm(tkr[1:3] - tkr[0], axis=1), 100 * m["res_mm"], atol=1e-3)


def test_scanner_to_tkr_offset(made):
    assert np.allclose(np.array(made[1]["scanner2tkr"])[:3, 3], -synthetic.C_RAS, atol=1e-4)


def test_slice_shows_the_right_anatomy(made):
    out, m = made
    img = np.asarray(Image.open(out / "slices/s" / m["files"]["50"]), float) / 255 * 140
    r, c = np.mgrid[0:m["height"]:5, 0:m["width"]:5]
    tkr, _ = pix_to(m, 50, np.c_[c.ravel(), r.ravel()]); v = img[r.ravel(), c.ravel()]
    margin = np.full(len(tkr), -np.inf)                                # mm inside the white surface of either side
    for cen in synthetic.CENTRE.values():
        q = tkr - cen; d = np.linalg.norm(q, axis=1)
        margin = np.maximum(margin, synthetic.radius(q / d[:, None])[0] - synthetic.THICK - d)
    assert (margin > 3).sum() > 100                                     # atol: cubic interpolation rings a little at edges
    assert np.allclose(v[margin > 3], 110, atol=5) and np.allclose(v[margin < -synthetic.THICK - 3], 0, atol=3)


def test_contours_lie_on_the_pial_surface(recon, made):
    out, m = made
    seg = np.array(hk.make_contours(recon, out / "slices/s")["50"]["L"]).reshape(-1, 2)
    assert len(seg) > 100
    q = pix_to(m, 50, seg)[0] - synthetic.CENTRE["lh"]; d = np.linalg.norm(q, axis=1)
    assert np.abs(d - synthetic.radius(q / d[:, None])[0]).max() < 0.5


def test_gyri_overlay(recon, made):
    out, m = made
    hk.make_gyri(recon, out / "slices/s"); assert hk.gyri_ok(out / "slices/s", m)
    a = np.asarray(Image.open(out / "slices/s/g50.png")); r, c = np.nonzero((a[..., :3] == hk.GYR_RGB[1]).all(-1) & (a[..., 3] > 0))
    assert len(r) and pix_to(m, 50, np.c_[c, r])[0][:, 1].mean() > 0   # precentral is the front bank
    assert ((a[..., :3] == hk.CS_RGB).all(-1) & (a[..., 3] == 255)).any()


def test_summary_and_backup(made, tmp_path):
    _, m = made
    centre = pix_to(m, 50, np.array([[100.0, 150.0]]))[0][0]
    sh = outline(m, 50, centre)
    for note in ("first", "second"):
        hk.save_annotations(tmp_path, "s", dict(done=True, note=note, slices={"50": [sh]}), m)
    assert hk.load_annotations(tmp_path, "s")["note"] == "second"
    assert json.load(open(tmp_path / "annotations.json.bak"))["subjects"]["s"]["note"] == "first"
    row, = csv.DictReader(open(tmp_path / "annotations_summary.csv"))
    assert float(row["area_mm2"]) == pytest.approx(100, abs=0.1)
    assert [float(row[f"tkr_{a}"]) for a in "xyz"] == pytest.approx(centre, abs=0.02)


def test_band(recon, made):
    out, m = made
    s = np.array([-40.0, 7.0, 0.0])                                    # left, middle of the precentral strip
    tal0 = np.array(m["scanner2tal"]) @ np.linalg.inv(np.array(m["scanner2tkr"]))
    s[2] = (50 - tal0[2, 3] - tal0[2, :2] @ s[:2]) / tal0[2, 2]
    r = hk.run_band("s", recon, out, {"slices": {"50": [outline(m, 50, s, half=4)]}})
    L, R = r["rows"]
    assert L["n_outlines"] == 1 and L["band_mm2"] > 50 and L["span_mm"] > 0 and L["footprint_precentral_pct"] > 80
    assert R["n_outlines"] == 0 and R["band_mm2"] == 0 and R["span_mm"] == ""
    npz = np.load(r["npz"]); lab, _, names = nib.freesurfer.read_annot(str(recon / "label/lh.aparc.annot"))
    assert (lab[npz["band_L"]] == names.index(b"precentral")).all() and not npz["band_R"].any()
    assert Image.open(r["png"]).width > 1000


def test_inspect(recon, tmp_path):
    ok = {r["file"]: r for r in hk.inspect_subject(recon)}
    assert len(ok) == 10 and all(r["state"] == "ok" for r in ok.values())
    assert "precentral" in ok["label/lh.aparc.annot"]["detail"] and "256×256×256" in ok["mri/T1.mgz"]["detail"]

    s = tmp_path / "s"; shutil.copytree(recon, s, ignore=shutil.ignore_patterns("hand_knob"))
    (s / "surf/lh.sulc").unlink(); (s / "surf/rh.white").unlink()
    nib.freesurfer.write_annot(str(s / "label/lh.aparc.annot"), np.zeros(10, int), np.array([[25, 5, 25, 0]]), ["unknown"], fill_ctab=True)
    (s / "mri/transforms/talairach.xfm").write_text("Linear_Transform =\n1 0 0 0\n0 1 0 0\n0 0 1 0;\n")
    r = {x["file"]: x for x in hk.inspect_subject(s)}
    assert r["surf/lh.sulc"]["state"] == "optional" and r["surf/rh.white"]["state"] == "missing"
    assert r["label/lh.aparc.annot"]["state"] == "bad" and "same recon" in r["label/lh.aparc.annot"]["detail"]
    assert r["mri/transforms/talairach.xfm"]["state"] == "bad" and r["label/rh.aparc.annot"]["state"] == "ok"


def test_export(recon, made, tmp_path):
    out, m = made
    tal0 = np.array(m["scanner2tal"]) @ np.linalg.inv(np.array(m["scanner2tkr"])); s = np.array([-40.0, 7.0, 0.0])
    s[2] = (50 - tal0[2, 3] - tal0[2, :2] @ s[:2]) / tal0[2, 2]
    good = dict(done=True, note="ünï", slices={"50": [outline(m, 50, s, half=4)]})
    item = lambda name, **k: dict(dict(name=name, path=str(recon), out=str(out), ann=good, can_band=True, missing=[], meta=lambda: m), **k)

    def broken(): raise OSError("disk gone")
    before = {p: p.stat().st_mtime_ns for p in (out / "pial_knob").glob("*")} if (out / "pial_knob").exists() else {}
    r = hk.export_subjects([item("bad", meta=broken), item("s"), item("nolabels", can_band=False, missing=["surf/lh.white"])], tmp_path)
    root = Path(r["folder"]); rd = lambda f: list(csv.DictReader(open(root / f, encoding="utf-8")))
    st = {x["subject"]: x for x in rd("subjects.csv")}
    assert st["bad"]["status"].startswith("failed") and "disk gone" in st["bad"]["status"]
    assert st["s"]["status"] == "ok" and st["s"]["note"] == "ünï" and st["s"]["check"] == "no R outline" and float(st["s"]["band_L_mm2"]) > 50
    assert st["nolabels"]["status"].startswith("marks only")
    assert [x["subject"] for x in rd("marks.csv")] == ["s", "nolabels"] and [x["hemi"] for x in rd("bands.csv")] == ["L", "R"]
    assert before == {p: p.stat().st_mtime_ns for p in before}          # the subject's own results are untouched

    ref = hk.run_band("s", recon, out, good); band_L = np.load(ref["npz"])["band_L"]
    v = nib.freesurfer.read_label(str(root / "labels/s/lh.knob_band.label"))
    assert np.array_equal(np.sort(v), np.flatnonzero(band_L)) and not (root / "labels/s/rh.knob_band.label").exists()
    assert [str(x) for x in ref["rows"][0].values()] == list(rd("bands.csv")[0].values())

    img = nib.load(root / "masks/s_knob_band.nii.gz"); vol = np.asarray(img.dataobj); t1 = nib.load(recon / "mri/T1.mgz")
    assert np.allclose(img.affine, t1.affine) and img.shape == t1.shape and set(np.unique(vol)) == {0, 1}
    tkr = nib.affines.apply_affine(t1.header.get_vox2ras_tkr(), np.argwhere(vol == 1))
    surf = hk.surfaces_from_fs(recon, out / "cache")["L"]; mid = (surf["white"] + surf["pial"])[band_L] / 2
    assert np.linalg.norm(tkr[:, None] - mid[None], axis=2).min(1).max() < synthetic.THICK / 2 + 1.2
    in_band = surf["faces"][band_L[surf["faces"]].all(1)]
    w, p = surf["white"][in_band], surf["pial"][in_band]; m3 = (w + p) / 2   # face area x thickness across the face, not radially
    mm3 = np.abs((np.cross(m3[:, 1] - m3[:, 0], m3[:, 2] - m3[:, 0]) / 2 * (p - w).mean(1)).sum(1)).sum()
    assert len(tkr) == pytest.approx(mm3, rel=0.15)                     # 1 mm voxels: as many as the cortex has mm3
    assert (root / "figures/s_knob.png").exists() and json.load(open(root / "annotations.json"))["subjects"]["s"] == good

    r2 = hk.export_subjects([item("s")], tmp_path, figures=False, labels=False, masks=False)
    assert r2["folder"] != r["folder"] and sorted(p.name for p in Path(r2["folder"]).iterdir()) == \
        ["README.txt", "annotations.json", "bands.csv", "marks.csv", "subjects.csv"]
    assert hk.export_subjects([item("s")], tmp_path, cancelled=lambda: True)["subjects"] == []
