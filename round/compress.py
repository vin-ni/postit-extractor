"""Small copies of out/norm for upload: web/webp (quality 95) and web/png (256 colours)."""
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
import glob, os

def job(f):
    n = os.path.basename(f)[:-4]
    im = Image.open(f)
    im.save(f"web/webp/{n}.webp", quality=95, method=6)
    im.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(f"web/png/{n}.png", optimize=True)

if __name__ == "__main__":
    for d in ("web/webp", "web/png"):
        os.makedirs(d, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        list(ex.map(job, sorted(glob.glob("out/norm/*.png"))))
