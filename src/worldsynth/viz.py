"""Draw WorldSynth labels on images: masks, 2D boxes, projected 3D boxes, pose axes and class names."""

import cv2
import numpy as np

from . import labels as L

EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def color(i: int) -> tuple[int, int, int]:
    hue = (i * 47) % 180
    c = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


def draw(img: np.ndarray, label: dict) -> np.ndarray:
    """Draw masks, 2D boxes and class names; 3D boxes and pose axes when the label has them (rendered datasets)."""
    out = img.copy()
    overlay = img.copy()
    k = np.array(label["camera"]["K"]) if label.get("camera", {}).get("K") else None
    for obj in label["objects"]:
        c = color(obj["instance_id"])
        mask = L.rle_decode(obj["mask_rle"])
        overlay[mask] = c
        x0, y0, x1, y1 = obj["bbox_2d"]
        style = 1 if obj["ignore"] else 2
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), c, style)
        if "bbox_3d" in obj:
            pts = np.round(np.array(obj["bbox_3d"]["corners_2d"])).astype(int)
            for a, b in EDGES:
                cv2.line(out, tuple(pts[a]), tuple(pts[b]), c, 1, cv2.LINE_AA)
        if "pose" in obj and "bbox_3d" in obj and k is not None:
            t = np.array(obj["pose"]["T_cam_obj"])
            size = 0.5 * float(np.min(np.array(obj["bbox_3d"]["max_obj"]) - np.array(obj["bbox_3d"]["min_obj"])))
            axes = L.transform_points(t, np.array([[0, 0, 0], [size, 0, 0], [0, size, 0], [0, 0, size]], dtype=float))
            if np.all(axes[:, 2] > 0):
                uv = np.round(L.project(k, axes)).astype(int)
                for j, col in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0)), strict=True):
                    cv2.line(out, tuple(uv[0]), tuple(uv[j]), col, 2, cv2.LINE_AA)
        text = f"{obj['class']} v={obj['visible_fraction']:.2f}" if "visible_fraction" in obj else obj["class"]
        cv2.putText(out, text, (x0, max(10, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.35, out, 0.65, 0)


def draw_stacking(img: np.ndarray, label: dict) -> np.ndarray:
    """Pick view of the stacking labels: parts nothing lies on in green ("TOP"), covered parts orange to red by their
    layer ("L1", "L2", ...) with the outline of their whole silhouette, hidden parts included."""
    out = img.copy()
    overlay = img.copy()
    objs = [o for o in label["objects"] if "is_top" in o]
    for obj in sorted(objs, key=lambda o: o["is_top"]):  # top parts drawn last
        layer = obj["layer"]
        c = (60, 220, 60) if obj["is_top"] else (0, max(40, 160 - 50 * (layer - 1)), 255)  # BGR
        mask = L.rle_decode(obj["mask_rle"])
        overlay[mask] = c
        if not obj["is_top"] and "mask_amodal_rle" in obj:
            amodal = L.rle_decode(obj["mask_amodal_rle"]).astype(np.uint8)
            contours, _ = cv2.findContours(amodal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, c, 1, cv2.LINE_AA)
    for obj in objs:
        ys, xs = np.nonzero(L.rle_decode(obj["mask_rle"]))
        if xs.size == 0:
            continue
        text = "TOP" if obj["is_top"] else f"L{obj['layer']}"
        org = (int(np.median(xs)) - 12, int(np.median(ys)) + 5)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
