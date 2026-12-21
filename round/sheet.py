"""Contact sheet of out/<variant>/*.png on a grey background."""
import cv2, numpy as np, glob, sys
var = sys.argv[1] if len(sys.argv) > 1 else "norm"
fs = sorted(glob.glob(f"out/{var}/*.png")); T = 240; cols = 10
rows = (len(fs) + cols - 1) // cols
sheet = np.full((rows * (T + 30), cols * T, 3), 90, np.uint8)
for i, f in enumerate(fs):
    im = cv2.resize(cv2.imread(f, cv2.IMREAD_UNCHANGED), (T - 10, T - 10), interpolation=cv2.INTER_AREA)
    a = im[..., 3:4] / 255.0
    y, x = (i // cols) * (T + 30), (i % cols) * T
    tile = sheet[y + 5:y + T - 5, x + 5:x + T - 5]
    sheet[y + 5:y + T - 5, x + 5:x + T - 5] = (im[..., :3] * a + tile * (1 - a)).astype(np.uint8)
    cv2.putText(sheet, f.split("/")[-1][:-4], (x + 10, y + T + 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
cv2.imwrite(f"sheet_{var}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
