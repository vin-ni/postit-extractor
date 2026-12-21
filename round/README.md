# Round and oval post-its

Extracts round and oval notes from a scanned PDF. Each note becomes a square,
transparent PNG with straightened text. Works on white and dark scan backgrounds,
with several notes per page.

```bash
pip install opencv-python numpy pymupdf pillow
./run.sh path/to/scan.pdf
```

Results go to `<name>_postits/` next to the PDF:

| Path | Content |
|---|---|
| `out/raw/` | 1600 x 1600 px PNG, original colours |
| `out/norm/` | same, paper colour matched per paper type (orange, blue, white, pink) |
| `web/webp/`, `web/png/` | small copies of `out/norm/` (WebP quality 95, 256-colour PNG) |
| `sheet_norm.jpg` | contact sheet, for a quick check |
| `out/angles.csv` | rotation per note |
| `debug/` | detected outlines and ink masks |

## How it works

1. **Circles** (`detect.py`): Hough circle search on grey, saturation and a
   "not background" mask, then a least-squares fit to the edge pixels.
2. **Ovals** (`detect.py`): a robust ellipse fit on what remains of the mask.
   Tape that sticks out is ignored.
3. **Straightening** (`extract.py`): circles turn by a projection profile of the ink
   (search range +-60 degrees). Ovals turn until the long axis is horizontal.
4. **Masking and colour** (`extract.py`): anti-aliased alpha mask, paper colour shifted
   to the median of its paper type.

## Limits

- The scripts do not detect upside-down text. Check the contact sheet, then put the
  extra turn in `<name>_postits/overrides.json`, e.g. `{"p43_1": 180}`, and run again.
- Disc radius must be 700 to 1250 px at 300 dpi (about 12 to 21 cm diameter). Change
  `R_MIN` and `R_MAX` in `detect.py` for other sizes.
- `SIZE`, `PAD` (border) and `SHRINK` (edge trim) are at the top of `extract.py`.
