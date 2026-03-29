#!/usr/bin/env python3
"""
Extract post-it notes from scanned images.
Detects colored regions on a white/light background,
straightens each post-it via perspective transform, and saves as separate files.

Usage:
    python3 extract_postits.py [--debug] image.jpg [image2.jpg ...]
"""

import sys
import os
import subprocess
import tempfile
import cv2
import numpy as np


def order_corners(pts):
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], dtype=np.float32)


def auto_orient(img):
    """Try 0/90/180/270 rotations, run OCR on each, return the one with the most text."""
    rotations = [
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]

    best_angle = 0
    best_count = -1

    for angle, rot_code in rotations:
        rotated = img if rot_code is None else cv2.rotate(img, rot_code)

        tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
        cv2.imwrite(tmp.name, rotated)
        try:
            result = subprocess.run(
                ['tesseract', tmp.name, '-', '--psm', '6'],
                capture_output=True, text=True, timeout=10,
            )
            text = result.stdout.strip()
            alpha_count = sum(1 for c in text if c.isalpha())
        except Exception:
            alpha_count = 0
        finally:
            os.unlink(tmp.name)

        if alpha_count > best_count:
            best_count = alpha_count
            best_angle = angle

    if best_angle == 0:
        return img

    rot_code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE}[best_angle]
    print(f"    Auto-rotated {best_angle}°")
    return cv2.rotate(img, rot_code)


def extract_postits(image_path, min_area_ratio=0.005, max_area_ratio=0.95, debug=False):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read '{image_path}'")
        return []

    h, w = img.shape[:2]
    total_area = h * w
    base, ext = os.path.splitext(image_path)

    # HSV saturation mask — white bg has sat ~0, colored post-its have sat ~50+
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    _, mask = cv2.threshold(sat, 30, 255, cv2.THRESH_BINARY)

    # Morphological close to fill small gaps (e.g. pen strokes breaking the boundary)
    # Only CLOSE — no OPEN or DILATE, which would round corners
    close_k = max(w, h) // 100
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find contours on the mask (used only for detection, not extraction)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter contours by size
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < total_area * min_area_ratio or area > total_area * max_area_ratio:
            continue
        rect = cv2.minAreaRect(cnt)
        candidates.append((cnt, rect, area))

    # Sort top-to-bottom, then left-to-right by center
    candidates.sort(key=lambda c: (c[1][0][1] // 50, c[1][0][0]))

    if not candidates:
        print(f"No post-its detected in '{image_path}'")
        return []

    if debug:
        debug_mask_path = f"{base}_debug_mask{ext}"
        cv2.imwrite(debug_mask_path, mask)
        print(f"  Debug mask: {debug_mask_path}")

        debug_outline = img.copy()
        for cnt, rect, _ in candidates:
            box = cv2.boxPoints(rect)
            cv2.polylines(debug_outline, [np.int32(box)], True, (0, 255, 0), 4)
        debug_outline_path = f"{base}_debug_outline{ext}"
        cv2.imwrite(debug_outline_path, debug_outline)
        print(f"  Debug outline: {debug_outline_path}")

    output_paths = []

    for i, (cnt, rect, _) in enumerate(candidates, 1):
        # Get the 4 corners of the minimum area rectangle
        box = cv2.boxPoints(rect)
        src_pts = order_corners(box)

        # Compute destination dimensions from corner distances
        dst_w = int(round(np.linalg.norm(src_pts[1] - src_pts[0])))
        dst_h = int(round(np.linalg.norm(src_pts[3] - src_pts[0])))

        # Perspective transform: map post-it corners directly to axis-aligned rectangle
        # Works on original image — no mask-based white-out needed
        dst_pts = np.array([
            [0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        crop = cv2.warpPerspective(img, M, (dst_w, dst_h),
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(255, 255, 255))

        # Auto-orient: try 0, 90, 180, 270 and pick rotation with most OCR text
        crop = auto_orient(crop)

        out_path = f"{base}_postit_{i}{ext}"
        cv2.imwrite(out_path, crop)
        output_paths.append(out_path)
        print(f"  Saved: {out_path}")

    print(f"Extracted {len(output_paths)} post-it(s) from '{image_path}'")
    return output_paths


def main():
    args = sys.argv[1:]
    debug = '--debug' in args
    if debug:
        args.remove('--debug')

    if not args:
        print("Usage: python3 extract_postits.py [--debug] image.jpg [image2.jpg ...]")
        sys.exit(1)

    for path in args:
        extract_postits(path, debug=debug)


if __name__ == "__main__":
    main()
