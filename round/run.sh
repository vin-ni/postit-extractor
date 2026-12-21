#!/bin/zsh
# Usage: ./run.sh path/to/scan.pdf
# Results go to a folder next to the PDF: <name>_postits/
set -e
[[ -f "$1" ]] || { echo "Usage: $0 path/to/scan.pdf"; exit 1; }
HERE="${0:A:h}"
PDF="${1:A}"
WORK="${PDF:r}_postits"
mkdir -p "$WORK" && cd "$WORK"
rm -rf pages out debug web && mkdir pages   # overrides.json is kept
python3 -c "
import fitz, sys
for i, p in enumerate(fitz.open(sys.argv[1])):
    p.get_pixmap(dpi=300).save(f'pages/p{i+1:02d}.png')
" "$PDF"
python3 "$HERE/detect.py"
python3 "$HERE/extract.py"
python3 "$HERE/sheet.py" norm
python3 "$HERE/compress.py"
echo "Done: $WORK"
