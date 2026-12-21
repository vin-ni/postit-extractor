"""Step 2: cut each detected note into a square PNG with a transparent outside,
straighten the handwriting, and normalise size and paper colour.

Circles: text angle from a projection profile (search +-60 deg).
Ovals:   turn the long axis horizontal; the text angle is logged, not applied.
overrides.json can add a fixed extra turn per note, e.g. {"p43_1": 180}.

Outputs:
  out/raw/   - masked + straightened, original colours
  out/norm/  - same, paper colour normalised per paper type
  out/angles.csv - angle per method, so the methods can be compared
"""
import cv2, numpy as np, json, os, csv

SIZE = 1600          # output square, px (the long axis of the note fills it)
PAD = 0.01           # border around the note, fraction of the long axis
SHRINK = 3           # px taken off the outline, to drop the cut edge / shadow

dets = json.load(open("detections.json"))
overrides = json.load(open("overrides.json")) if os.path.exists("overrides.json") else {}
for d in ("out/raw", "out/norm", "debug/ink"):
    os.makedirs(d, exist_ok=True)


def crop(img, x, y, half):
    """Square crop centred on (x, y), side 2*half, replicate border if off-page."""
    big = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_REPLICATE)
    x0, y0 = int(round(x)), int(round(y))
    return big[y0:y0 + 2 * half, x0:x0 + 2 * half].copy(), (half + x - x0, half + y - y0)


def inside_ellipse(shape, cx, cy, a, b):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 < 1


def ink_mask(sq, inside):
    lab = cv2.cvtColor(sq, cv2.COLOR_BGR2LAB).astype(np.float32)
    paper = np.median(lab[inside], 0)
    ink = (np.linalg.norm(lab - paper, axis=2) > 45) & inside
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return ink.astype(bool), paper


def angle_profile(ink, lo, hi):
    """Projection profile: the rotation that gives the 'peakiest' row histogram."""
    ys, xs = np.nonzero(ink)
    if len(xs) < 200:
        return 0.0
    if len(xs) > 60000:
        i = np.random.default_rng(0).choice(len(xs), 60000, replace=False)
        xs, ys = xs[i], ys[i]
    xs = xs - ink.shape[1] / 2
    ys = ys - ink.shape[0] / 2

    def score(a):
        t = np.deg2rad(a)
        yr = -xs * np.sin(t) + ys * np.cos(t)
        h, _ = np.histogram(yr, bins=np.arange(yr.min(), yr.max() + 6, 6))
        return float((h.astype(np.float64) ** 2).sum())

    coarse = np.arange(lo, hi + 1, 1.0)
    best = coarse[np.argmax([score(a) for a in coarse])]
    fine = np.arange(best - 1, best + 1.01, 0.1)
    return float(fine[np.argmax([score(a) for a in fine])])


def angle_lines(ink):
    """Smear letters into line blobs, then take the length-weighted median orientation."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    blobs = cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blobs)
    angs, wts = [], []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 3000:
            continue
        ys, xs = np.nonzero(lab == i)
        (_, _), (w, h), a = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
        if w < h:
            w, h, a = h, w, a - 90
        if w < 2 * h:
            continue
        angs.append(((a + 90) % 180) - 90)
        wts.append(w)
    if not angs:
        return 0.0
    o = np.argsort(angs)
    c = np.cumsum(np.array(wts)[o])
    return float(np.array(angs)[o][np.searchsorted(c, c[-1] / 2)])


def paper_class(paper_lab):
    L, a, b = paper_lab - [0, 128, 128]
    if np.hypot(a, b) < 8:
        return "white"
    hue = np.degrees(np.arctan2(b, a)) % 360
    if hue > 120:
        return "blue"
    return "orange" if hue > 30 else "pink"


rows, items = [], []
for page, notes in dets.items():
    img = cv2.imread(f"pages/{page}")
    notes = sorted(notes, key=lambda c: c["y"])  # top to bottom
    for k, n in enumerate(notes):
        name = f"{page[:-4]}_{k + 1}"
        a, b = n["a"], n["b"]
        oval = n["kind"] == "oval"
        base = 0.0
        if oval:  # long axis horizontal, always turning clockwise (text runs bottom to top)
            base = n["angle"] - 180 if n["angle"] > 0 else n["angle"]
        half = int(np.ceil(a * (1 + PAD) * 1.45))
        sq, (cx, cy) = crop(img, n["x"], n["y"], half)
        M = cv2.getRotationMatrix2D((cx, cy), base, 1.0)
        sq0 = cv2.warpAffine(sq, M, sq.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ink, paper = ink_mask(sq0, inside_ellipse(sq0.shape, cx, cy, a * 0.93, b * 0.9))
        cv2.imwrite(f"debug/ink/{name}.png", cv2.resize(ink.astype(np.uint8) * 255, None, fx=.25, fy=.25))
        rng = 30 if oval else 60
        a_prof = angle_profile(ink, -rng, rng)
        a_line = angle_lines(ink)
        extra = overrides.get(name, 0)
        # ovals stay level with their long axis (turning them more would tilt the oval
        # against its mask); the text angle is only logged for them
        total = base + (0 if oval else a_prof) + extra
        rows.append(dict(name=name, kind=n["kind"], paper=paper_class(paper), base=round(base, 1),
                         profile=round(a_prof, 1), lines=round(a_line, 1), override=extra, total=round(total, 1)))
        items.append((name, sq, a, b, (cx, cy), total, paper))
        print(rows[-1])

classes = {}
for *_, paper in items:
    classes.setdefault(paper_class(paper), []).append(paper)
targets = {k: np.median(v, 0) for k, v in classes.items()}
print({k: (len(classes[k]), v.round()) for k, v in targets.items()})

for name, sq, a, b, (cx, cy), total, paper in items:
    M = cv2.getRotationMatrix2D((cx, cy), total, 1.0)
    rot = cv2.warpAffine(sq, M, sq.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    side = int(round(2 * a * (1 + PAD)))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    rot = rot[y0:y0 + side, x0:x0 + side]
    rot = cv2.resize(rot, (SIZE, SIZE), interpolation=cv2.INTER_AREA if side > SIZE else cv2.INTER_CUBIC)
    # anti-aliased elliptical alpha (circle when a == b): signed distance approx.
    s = SIZE / side
    ra, rb = (a - SHRINK) * s, (b - SHRINK) * s
    yy, xx = np.mgrid[:SIZE, :SIZE] + 0.5
    u, v = (xx - SIZE / 2) / ra, (yy - SIZE / 2) / rb
    f = np.sqrt(u ** 2 + v ** 2)
    grad = np.sqrt((u / ra) ** 2 + (v / rb) ** 2) / np.maximum(f, 1e-6)
    alpha = np.clip((1 - f) / np.maximum(grad, 1e-6) + 0.5, 0, 1)
    a8 = (alpha * 255).astype(np.uint8)
    cv2.imwrite(f"out/raw/{name}.png", np.dstack([rot, a8]))
    lab = cv2.cvtColor(rot, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt = targets[paper_class(paper)]
    lab[..., 0] *= tgt[0] / max(paper[0], 1)
    lab[..., 1:] += (tgt[1:] - paper[1:])
    norm = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    cv2.imwrite(f"out/norm/{name}.png", np.dstack([norm, a8]))

with open("out/angles.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
