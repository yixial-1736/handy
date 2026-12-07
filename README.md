# Handy

A Mac app for outlining the **hand knob** of the motor cortex on a person's own MRI, and measuring it on the cortical surface.

Open a [FreeSurfer](https://surfer.nmr.mgh.harvard.edu) subject, draw around the knob on axial slices, and Handy projects your outline onto the pial surface as you work.

![Handy: axial slice with both hand knobs outlined, beside lateral views of each hemisphere](docs/handy_gyri_lateral.png)

> For research use only. Handy is not a medical device and must not be used for diagnosis, surgical planning or treatment.

## Install

Needs an Apple Silicon Mac with macOS 14 or later.

1. Download `Handy.zip` from this repository's **Releases** page, unzip it and move Handy to your Applications folder.
2. Open it. macOS will block it the first time, because the app is not notarised by Apple.
3. Go to **System Settings → Privacy & Security**, scroll down and click **Open Anyway**.

If your scans are on the Desktop or in Documents, macOS also asks to let Handy read that folder. Slices won't load until you allow it.

## Use

1. Press **⌘O** and choose a FreeSurfer subject, or a folder of subjects. Handy lists what it found in each (**⌘I** shows this again).
2. Use **↑ ↓** to find the slice where the knob is clearest.
3. Press **O** and drag around the knob, once on each side.
4. Press **B** to compute the knob band on the surface.
5. Press **D** when a subject is done, then **⌘E** to export one or more subjects together.

Everything saves as you go. The [handbook](Handy_handbook.pdf) (4 pages) shows how to recognise the knob and lists every shortcut.

No scans to hand? Make a synthetic subject and open that (see [Run from source](#run-from-source) for the setup):

```bash
.venv/bin/python tests/synthetic.py ~/handy-demo
```

### Files each subject needs

| Files | Used for |
|---|---|
| `mri/T1.mgz`, `mri/transforms/talairach.xfm` | Slices (required) |
| `surf/{lh,rh}.pial` | Pial contour |
| the above plus `surf/{lh,rh}.white`, `label/{lh,rh}.aparc.annot` | Gyri, side views and band |
| `surf/{lh,rh}.sulc` | Surface shading (optional) |

The subject must already have been through FreeSurfer's `recon-all`; Handy does not run it. The precentral and postcentral labels are the ones `recon-all` fitted to that brain, and Handy uses them as they are.

### Export

**Export…** makes a new `Handy_export_<date>` folder wherever you choose. It recomputes every band, so the numbers always match the current outlines, and leaves the results in the subject folders alone.

| File | Contents |
|---|---|
| `subjects.csv` | One row per subject: outlines, band areas, status, and anything to check |
| `marks.csv`, `bands.csv` | The tables below, for all exported subjects together |
| `annotations.json` | The outlines |
| `figures/` | Figure of the band, per subject |
| `labels/<subject>/` | `?h.knob_band.label` and `?h.knob_footprint.label`, for FreeSurfer |
| `masks/` | The band through the cortex on the `T1.mgz` grid, as NIfTI (1 = left, 2 = right) |

Everything stays in each subject's own space, so register before averaging across subjects.

### Files in each subject folder

Results go in `<subject>/hand_knob/`, or `~/Documents/Handy/<subject>/` if the subject folder is read-only.

| File | Contents |
|---|---|
| `annotations.json` | Outlines, notes and done marks |
| `annotations_summary.csv` | One row per mark: centre in tkr, scanner and Talairach coordinates, area or length |
| `pial_knob/knob_pial.csv` | Per side: footprint and band area, span, mean width, band centre |
| `pial_knob/<subject>.npz` | Footprint and band as vertex masks on `?h.pial` |
| `pial_knob/<subject>_pial_knob.png` | Figure of the band |

The `tkr` coordinates are in the same space as the subject's own surfaces, so no transform is needed.

## Method

- **Slices.** Each image is the subject's own `T1.mgz`, sampled at 0.5 mm in native space. The Talairach transform (`talairach.xfm`, then Brett's `mni2tal`) only chooses which plane to show; the brain is not warped.
- **Footprint.** The area inside each outline is projected outwards to a smooth envelope of the hemisphere (7.5 mm ball closing), then onto the pial surface within 3 mm of it.
- **Band.** The full width of the precentral gyrus along the footprint's length (5th to 95th percentile of its area). The gyrus comes from FreeSurfer's Desikan–Killiany labels. Areas are measured on the midthickness surface.

## Privacy

Handy works offline. It runs a small server that only your own Mac can reach, refuses requests from websites, and sends nothing anywhere. `slices/<subject>/meta.json` records the subject's folder path, and the slice images are MRI data, so check both before sharing a `hand_knob` folder.

## Run from source

Needs Python 3.12 on an Apple Silicon Mac.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python app.py
```

| Command | What it does |
|---|---|
| `.venv/bin/python app.py --browser` | Opens Handy in your browser |
| `.venv/bin/python -m pytest` | Runs the tests on a synthetic subject |
| `./build.sh` | Builds the app, installs it to `~/Applications` and writes `dist/Handy.zip` |
| `./build.sh --no-install` | Only writes the zip |

`hk_core.py` does the computation, `hk_server.py` is the local server, `index.html` is the interface and `app.py` opens the window. If something goes wrong, look in `~/Library/Logs/Handy.log`.

**To release:** set `__version__` in `hk_core.py`, update `CHANGELOG.md`, then push a matching tag such as `v1.0.0`. GitHub tests and builds the app and leaves a draft release for you to publish.

## References

- Yousry TA, et al. Localization of the motor hand area to a knob on the precentral gyrus. *Brain* 1997;120:141–157. [doi:10.1093/brain/120.1.141](https://doi.org/10.1093/brain/120.1.141)
- Desikan RS, et al. An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage* 2006;31:968–980. [doi:10.1016/j.neuroimage.2006.01.021](https://doi.org/10.1016/j.neuroimage.2006.01.021)
- Images: Bom MS, et al. Large-scale fMRI dataset for the design of motor-based Brain-Computer Interfaces. OpenNeuro ds005366 (CC0). [doi:10.18112/openneuro.ds005366.v2.0.0](https://doi.org/10.18112/openneuro.ds005366.v2.0.0)

## Licence

[MIT](LICENSE). The app also contains open-source libraries; their licences are in `Handy.app/Contents/Resources/THIRD_PARTY_LICENSES.txt`.

Not related to the speech-to-text app that is also called Handy.
