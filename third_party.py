"""Print the licence texts of everything bundled in Handy.app (build.sh puts them inside the app)."""
import sys
from importlib.metadata import distributions
from pathlib import Path

BUILD_ONLY = {"pip", "pytest", "pluggy", "iniconfig", "pygments", "altgraph", "macholib", "pyinstaller-hooks-contrib"}

for d in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
    name = d.metadata["Name"]
    if name.lower() in BUILD_ONLY:
        continue
    print(f"\n{'=' * 78}\n{name} {d.version}  {d.metadata['License-Expression'] or ''}\n{'=' * 78}")
    files = [f for f in d.files or [] if ".dist-info" in str(f) and any(k in f.name.upper() for k in ("LICEN", "COPYING", "NOTICE"))]
    for f in files:
        print(f.read_text(encoding="utf-8"))
    if not files:
        print(d.metadata["License"] or "\n".join(c for c in d.metadata.get_all("Classifier") or [] if c.startswith("License")),
              d.metadata["Home-page"] or "", *(d.metadata.get_all("Project-URL") or []), sep="\n")

lic = Path(sys.base_prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "LICENSE.txt")
print(f"\n{'=' * 78}\nPython {sys.version.split()[0]}\n{'=' * 78}")
print(lic.read_text() if lic.is_file() else "PSF License, https://docs.python.org/3/license.html")
