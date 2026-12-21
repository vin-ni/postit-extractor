"""Step 1: find the notes on each page (circles and ovals).

  circles - Hough circle search on three images (grey, saturation, "not background"
            mask), then a least-squares circle fit to the edge pixels. A candidate must
            have edge support around most of its outline, and may not overlap another.
  ovals   - what is left of the "not background" mask after the circles are removed:
            each big blob gets an ellipse fit, refined on its inlier outline points
            (so tape sticking out at the side is ignored).
Writes detections.json (x, y, a, b, angle; a = b for circles) and debug overlays.
"""
import cv2, numpy as np, json, glob, os

R_MIN, R_MAX = 700, 1250
os.makedirs("debug", exist_ok=True)


def hough(img8):
    small = cv2.resize(img8, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    c = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1, minDist=R_MIN * 0.25 * 1.8,
                         param1=60, param2=40, minRadius=int(R_MIN * .25), maxRadius=int(R_MAX * .25))
    if c is None:
        return []
    return [(x * 4, y * 4, r * 4) for x, y, r in c[0][:4]]


def refine_circle(edges, x, y, r, band=40):
    ys, xs = np.nonzero(edges)
    sel = np.abs(np.hypot(xs - x, ys - y) - r) < band
    xs, ys = xs[sel].astype(float), ys[sel].astype(float)
    if len(xs) < 50:
        return x, y, r
    for _ in range(3):
        A = np.c_[2 * xs, 2 * ys, np.ones_like(xs)]
        cx, cy, c = np.linalg.lstsq(A, xs ** 2 + ys ** 2, rcond=None)[0]
        cr = np.sqrt(c + cx ** 2 + cy ** 2)
        res = np.abs(np.hypot(xs - cx, ys - cy) - cr)
        keep = res < max(3, np.percentile(res, 80))
        xs, ys = xs[keep], ys[keep]
    return float(cx), float(cy), float(cr)


def support(edges, x, y, r, tol=6):
    """Fraction of the outline (inside the page) that has an edge pixel nearby."""
    h, w = edges.shape
    dil = cv2.dilate(edges, np.ones((2 * tol + 1, 2 * tol + 1), np.uint8))
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    px, py = (x + r * np.cos(t)).astype(int), (y + r * np.sin(t)).astype(int)
    ok = (px >= 5) & (px < w - 5) & (py >= 5) & (py < h - 5)
    if ok.sum() < 200:
        return 0.0
    return float((dil[py[ok], px[ok]] > 0).mean())


def fit_ellipse_robust(pts):
    pts = pts.astype(np.float32)
    e = cv2.fitEllipse(pts)
    for _ in range(4):
        (cx, cy), (w, h), ang = e
        t = np.deg2rad(ang)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        u = dx * np.cos(t) + dy * np.sin(t)
        v = -dx * np.sin(t) + dy * np.cos(t)
        res = np.abs(np.sqrt((u / (w / 2)) ** 2 + (v / (h / 2)) ** 2) - 1)
        keep = res < max(0.004, np.percentile(res, 75))
        if keep.sum() < 50:
            break
        pts = pts[keep]
        e = cv2.fitEllipse(pts)
    return e


def main():
    out = {}
    for f in sorted(glob.glob("pages/p*.png")):
        name = os.path.basename(f)
        img = cv2.imread(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB)
        edges = np.zeros(gray.shape, np.uint8)
        for ch in cv2.split(lab):
            edges |= cv2.Canny(ch, 20, 50)
        labf = lab.astype(np.float32)
        border = np.concatenate([labf[60:-60, :40].reshape(-1, 3), labf[60:-60, -40:].reshape(-1, 3)])
        bg = np.median(border, 0)
        fg = (np.linalg.norm(labf - bg, axis=2) > 18).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

        cand = hough(gray) + hough(cv2.normalize(hsv[:, :, 1], None, 0, 255, cv2.NORM_MINMAX)) + hough(fg)
        circles = []
        for x, y, r in cand:
            x, y, r = refine_circle(edges, x, y, r)
            if support(edges, x, y, r) < 0.6:
                continue
            if all(np.hypot(x - a, y - b) > 0.95 * (r + c) for a, b, c in circles):
                circles.append((x, y, r))
        dets = [dict(x=x, y=y, a=r, b=r, angle=0.0, kind="circle") for x, y, r in circles]

        # ovals: remaining big blobs
        rest = fg.copy()
        for x, y, r in circles:
            cv2.circle(rest, (int(x), int(y)), int(r + 30), 0, -1)
        rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((41, 41), np.uint8))
        cnts, _ = cv2.findContours(rest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if cv2.contourArea(c) < 0.6e6:
                continue
            pts = c[:, 0, :]
            h, w = fg.shape
            pts = pts[(pts[:, 0] > 3) & (pts[:, 0] < w - 4) & (pts[:, 1] > 3) & (pts[:, 1] < h - 4)]
            (cx, cy), (ew, eh), ang = fit_ellipse_robust(pts)
            if ew < eh:  # make 'a' the major axis
                ew, eh, ang = eh, ew, ang + 90
            dets.append(dict(x=cx, y=cy, a=ew / 2, b=eh / 2, angle=((ang + 90) % 180) - 90, kind="oval"))

        out[name] = dets
        vis = img.copy()
        for d in dets:
            cv2.ellipse(vis, ((d["x"], d["y"]), (2 * d["a"], 2 * d["b"]), d["angle"]), (0, 200, 0), 8)
        cv2.imwrite(f"debug/{name[:-4]}_det.jpg", cv2.resize(vis, None, fx=.2, fy=.2))
        print(name, [(d["kind"][0], round(d["x"]), round(d["y"]), round(d["a"]), round(d["b"]), round(d["angle"])) for d in dets])
    json.dump(out, open("detections.json", "w"), indent=1)


if __name__ == "__main__":
    main()
