#!/bin/bash
# handbook.html -> ../Handy_handbook.pdf
cd "$(dirname "$0")"; "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/../Handy_handbook.pdf" "file://$PWD/handbook.html"
