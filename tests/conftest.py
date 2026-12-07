import os, shutil, sys, tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ["HK_SUPPORT"] = tempfile.mkdtemp(prefix="handy-test-")     # never touch the real app's subject list or log


@pytest.fixture(scope="session")
def recon(tmp_path_factory):
    """One synthetic recon for the session; the name has a space and a non-ASCII letter on purpose."""
    from synthetic import make_subject
    return make_subject(tmp_path_factory.mktemp("subjects") / "sub é 01")


def outline(meta, z, centre_tkr, half=5.0):
    """A square outline (2*half mm wide) on slice z around a tkr point, in the format the page saves."""
    import numpy as np
    A = np.array(meta["pix2scanner"][f"{z:g}"]); s2k = np.array(meta["scanner2tkr"])
    M = s2k[:3, :3] @ A[:3]; M[:, 2] += s2k[:3, 3]                     # pixel (col, row, 1) -> tkr
    c, r = np.linalg.lstsq(M[:, :2], np.asarray(centre_tkr, float) - M[:, 2], rcond=None)[0]
    h = half / meta["res_mm"]
    return dict(id="t1", type="outline", hemi="L" if centre_tkr[0] < 0 else "R",
                pix=[[c - h, r - h], [c + h, r - h], [c + h, r + h], [c - h, r + h]])
