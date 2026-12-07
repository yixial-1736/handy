#!/bin/bash
# Build Handy.app (Apple Silicon) and dist/Handy.zip.
#   ./build.sh               also installs the app to ~/Applications
#   ./build.sh --no-install  only makes the zip
# PYTHON=/path/to/python3.12 picks the Python used to create .venv the first time.
# Builds in ~/Library/Caches/Handy-build: in an iCloud-synced folder, file metadata breaks codesign.
set -eo pipefail
unset PYTHONPATH
cd "$(dirname "$0")"
PY="arch -arm64 .venv/bin/python"
if [ ! -x .venv/bin/python ]; then
  BASE="${PYTHON:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}"
  [ -x "$BASE" ] || BASE="$(command -v python3.12)"
  arch -arm64 "$BASE" -m venv .venv
  $PY -m pip install -q -r requirements-dev.txt
fi
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' hk_core.py)"
B="$HOME/Library/Caches/Handy-build"; rm -rf "$B"; mkdir -p "$B"
$PY third_party.py > "$B/THIRD_PARTY_LICENSES.txt"
$PY -m PyInstaller --noconfirm --clean --windowed --name "Handy" \
  --distpath "$B/dist" --workpath "$B/work" --specpath "$B" \
  --icon "$PWD/icon.icns" --osx-bundle-identifier org.local.handy \
  --add-data "$PWD/index.html:." --add-data "$PWD/LICENSE:." --add-data "$B/THIRD_PARTY_LICENSES.txt:." \
  --hidden-import skimage.measure --hidden-import skimage.measure._marching_cubes_lewiner \
  --exclude-module matplotlib --exclude-module tkinter --exclude-module IPython --exclude-module pandas \
  --exclude-module pytest \
  app.py
APP="$B/dist/Handy.app"
# the oldest macOS every bundled library supports
MINOS="$(find "$APP" -type f \( -name '*.so' -o -name '*.dylib' \) -exec /usr/bin/otool -l {} + | awk '$1=="minos"{print $2}' | sort -V | tail -1)"
for kv in "CFBundleShortVersionString $VERSION" "CFBundleVersion $VERSION" "LSMinimumSystemVersion $MINOS"; do
  /usr/bin/plutil -replace "${kv% *}" -string "${kv#* }" "$APP/Contents/Info.plist"
done
/usr/bin/xattr -cr "$APP"
/usr/bin/codesign -s - --force --deep "$APP"          # full path: FSL puts another codesign on PATH
/usr/bin/codesign --verify --deep --strict "$APP" && echo "Handy $VERSION, macOS $MINOS or later, signed (ad hoc)"
if [ "$1" != "--no-install" ]; then
  mkdir -p "$HOME/Applications"; rm -rf "$HOME/Applications/Handy.app"
  /usr/bin/ditto "$APP" "$HOME/Applications/Handy.app"
fi
mkdir -p dist; rm -f "dist/Handy.zip"
/usr/bin/ditto -c -k --keepParent "$APP" "dist/Handy.zip"
du -sh "$APP" "dist/Handy.zip"
