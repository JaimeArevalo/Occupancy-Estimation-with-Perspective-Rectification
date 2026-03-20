# src/processing.py
import cv2
import numpy as np
import json
import math
from pathlib import Path
import csv

from config import (
    BASE_DIR, OUTPUT_DIR, OUT_SIZE, INNER_PAD, INNER_RATIO,
    MIN_CABLE_AREA, CLASS_DUCT_RECT, CLASS_DUCT_CIRC, CLASS_CABLE
)
from visualization import draw_rounded_rect


# Help Functions
def read_labelme_json(json_path):
    """Reads a LabelMe JSON file and returns the list of labeled shapes."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("shapes", [])


def get_polygon_mask(points, shape):
    """Creates a binary mask from polygon points."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    pts = np.array(points, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def belongs_to_class(label, class_list):
    """Checks if a label name matches any class in the provided list."""
    if not isinstance(label, str):
        return False
    label = label.lower()
    return any(name.lower() in label for name in class_list)


def shrink_contour(cnt, scale):
    """Scales a contour inward (used to shrink cable regions)."""
    M = cv2.moments(cnt)
    if M["m00"] == 0:
        return cnt
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    cntf = cnt.astype(np.float32)
    cntf[:, 0, 0] = (cntf[:, 0, 0] - cx) * scale + cx
    cntf[:, 0, 1] = (cntf[:, 0, 1] - cy) * scale + cy
    return cntf.astype(np.int32)


def order_quad(pts):
    """Orders the four corner points of a quadrilateral consistently."""
    pts = pts.reshape(-1, 2).astype(np.float32)
    cx = pts[:, 0].mean()
    cy = pts[:, 1].mean()
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    idx = np.argsort(angles)
    sorted_pts = pts[idx]
    sums = sorted_pts.sum(axis=1)
    tl_idx = np.argmin(sums)
    ordered = np.roll(sorted_pts, -tl_idx, axis=0)
    return ordered.astype(np.float32)


# Main Processing Function
def process_json_image(json_path):
    """
    Processes a LabelMe JSON file and its corresponding image.
    Returns a dictionary with duct occupancy results.
    """
    stem = json_path.stem
    img_path = BASE_DIR / (stem + ".jpg")
    if not img_path.exists():
        img_path = BASE_DIR / (stem + ".png")
        if not img_path.exists():
            print(f"[❌] No image found for {stem}, skipping")
            return None

    print(f"[→] Processing {img_path.name} ...")
    img = cv2.imread(str(img_path))
    if img is None:
        print("  [!] Failed to read image, skipping")
        return None

    H_img, W_img = img.shape[:2]
    shapes = read_labelme_json(json_path)
    if not shapes:
        print("  [!] No labeled shapes found, skipping")
        return None

    # Initialize masks
    duct_mask = np.zeros((H_img, W_img), np.uint8)
    cable_mask = np.zeros((H_img, W_img), np.uint8)
    duct_type = None

    # Build masks for ducts and cables
    for s in shapes:
        label = s.get("label", "")
        pts = s.get("points", [])
        if belongs_to_class(label, CLASS_DUCT_RECT):
            duct_mask = cv2.bitwise_or(duct_mask, get_polygon_mask(pts, img.shape))
            duct_type = "rect"
        elif belongs_to_class(label, CLASS_DUCT_CIRC):
            duct_mask = cv2.bitwise_or(duct_mask, get_polygon_mask(pts, img.shape))
            duct_type = "circ"
        elif belongs_to_class(label, CLASS_CABLE):
            cable_mask = cv2.bitwise_or(cable_mask, get_polygon_mask(pts, img.shape))

    if duct_type is None:
        print("  [!] No duct label found, skipping")
        return None

    cnts, _ = cv2.findContours(duct_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        print("  [!] No duct contour found, skipping")
        return None
    duct_cnt = max(cnts, key=cv2.contourArea)

    out = np.ones((OUT_SIZE, OUT_SIZE, 3), np.uint8) * 255
    out_cx, out_cy = OUT_SIZE // 2, OUT_SIZE // 2
    drawing_max = OUT_SIZE - 2 * INNER_PAD

    # RECTANGULAR DUCT
    if duct_type == "rect":
        epsilon = 0.02 * cv2.arcLength(duct_cnt, True)
        approx = cv2.approxPolyDP(duct_cnt, epsilon, True)

        if len(approx) != 4:
            print("  [!] Rectangular duct did not approximate to 4 points; skipping")
            return None

        src_quad = order_quad(approx)
        w_real = np.linalg.norm(src_quad[1] - src_quad[0])
        h_real = np.linalg.norm(src_quad[3] - src_quad[0])
        aspect_ratio = (w_real / h_real) if h_real > 0 else 1.0

        # Define destination rectangle size
        if aspect_ratio >= 1.0:
            w_tgt = drawing_max
            h_tgt = max(4, int(round(w_tgt / aspect_ratio)))
        else:
            h_tgt = drawing_max
            w_tgt = max(4, int(round(h_tgt * aspect_ratio)))

        dst_quad = np.array([
            [0, 0],
            [w_tgt - 1, 0],
            [w_tgt - 1, h_tgt - 1],
            [0, h_tgt - 1]
        ], np.float32)

        H_mat, status = cv2.findHomography(src_quad, dst_quad)
        if H_mat is None:
            print("  [!] Homography computation failed, skipping")
            return None

        duct_rect = cv2.warpPerspective(duct_mask, H_mat, (w_tgt, h_tgt))
        cable_rect = cv2.warpPerspective(cable_mask, H_mat, (w_tgt, h_tgt))

        if np.count_nonzero(cable_rect) < 10:
            cable_mask_d = cv2.dilate(cable_mask, np.ones((5, 5), np.uint8), iterations=1)
            cable_rect = cv2.warpPerspective(cable_mask_d, H_mat, (w_tgt, h_tgt))

        inter = cv2.bitwise_and(duct_rect, cable_rect)
        pad_x = int((1.0 - INNER_RATIO) * w_tgt / 2.0)
        pad_y = int((1.0 - INNER_RATIO) * h_tgt / 2.0)
        mask_inner = np.zeros((h_tgt, w_tgt), np.uint8)
        cv2.rectangle(mask_inner, (pad_x, pad_y),
                      (w_tgt - pad_x - 1, h_tgt - pad_y - 1), 255, -1)

        inter_inner = cv2.bitwise_and(inter, mask_inner)
        duct_inner = cv2.bitwise_and(duct_rect, mask_inner)

        area_duct = int(np.count_nonzero(duct_inner))
        cable_cnts, _ = cv2.findContours(inter_inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cable_shrunk_mask = np.zeros_like(inter_inner)
        for cc in cable_cnts:
            if cv2.contourArea(cc) < MIN_CABLE_AREA:
                continue
            cc_s = shrink_contour(cc, math.sqrt(0.8))
            cv2.drawContours(cable_shrunk_mask, [cc_s], -1, 255, -1)

        rect_rgb = np.zeros((h_tgt, w_tgt, 3), np.uint8)
        rect_rgb[duct_rect > 0] = (255, 0, 0)
        rect_rgb[cable_shrunk_mask > 0] = (0, 255, 0)
        x0 = out_cx - w_tgt // 2
        y0 = out_cy - h_tgt // 2
        out[y0:y0 + h_tgt, x0:x0 + w_tgt] = rect_rgb

        draw_rounded_rect(out, (out_cx, out_cy), (w_tgt, h_tgt),
                          radius=max(6, min(30, min(w_tgt, h_tgt)//10)), color=(255, 0, 0))

        area_cable = int(np.count_nonzero(cable_shrunk_mask))
        occupancy = 100.0 * (area_cable / area_duct) if area_duct > 0 else 0.0

        cv2.putText(out, "Rectangular Duct", (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(out, f"Occupancy: {occupancy:.2f} %",
                    (16, OUT_SIZE - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        out_path = OUTPUT_DIR / f"{stem}_frontal_rectified.jpg"
        cv2.imwrite(str(out_path), out)

    # CIRCULAR DUCT
    else:
        (x_c, y_c), r = cv2.minEnclosingCircle(duct_cnt)
        x_c, y_c, r = int(round(x_c)), int(round(y_c)), int(round(r))
        x0 = max(0, x_c - r - 2)
        y0 = max(0, y_c - r - 2)
        x1 = min(W_img, x_c + r + 2)
        y1 = min(H_img, y_c + r + 2)
        duct_crop = duct_mask[y0:y1, x0:x1]
        cable_crop = cable_mask[y0:y1, x0:x1]
        tgt = drawing_max
        duct_scaled = cv2.resize(duct_crop, (tgt, tgt), interpolation=cv2.INTER_NEAREST)
        cable_scaled = cv2.resize(cable_crop, (tgt, tgt), interpolation=cv2.INTER_NEAREST)
        inter = cv2.bitwise_and(duct_scaled, cable_scaled)

        mask_h, mask_w = duct_scaled.shape
        cx_m, cy_m = mask_w // 2, mask_h // 2
        max_r = int(min(mask_w, mask_h) / 2)
        inner_r = int(round(max_r * INNER_RATIO))
        Y, X = np.ogrid[:mask_h, :mask_w]
        dist = np.sqrt((X - cx_m)**2 + (Y - cy_m)**2)
        mask_inner = (dist <= inner_r).astype(np.uint8) * 255

        inter_inner = cv2.bitwise_and(inter, mask_inner)
        duct_inner = cv2.bitwise_and(duct_scaled, mask_inner)

        cable_cnts, _ = cv2.findContours(inter_inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cable_shrunk_mask = np.zeros_like(inter_inner)
        for cc in cable_cnts:
            if cv2.contourArea(cc) < MIN_CABLE_AREA:
                continue
            cc_s = shrink_contour(cc, math.sqrt(0.8))
            cv2.drawContours(cable_shrunk_mask, [cc_s], -1, 255, -1)

        rectified_rgb = np.zeros((tgt, tgt, 3), np.uint8)
        rectified_rgb[duct_scaled > 0] = (255, 0, 0)
        rectified_rgb[cable_shrunk_mask > 0] = (0, 255, 0)
        x0_p = out_cx - tgt // 2
        y0_p = out_cy - tgt // 2
        out[y0_p:y0_p + tgt, x0_p:x0_p + tgt] = rectified_rgb

        area_duct = int(np.count_nonzero(duct_inner))
        area_cable = int(np.count_nonzero(cable_shrunk_mask))
        occupancy = 100.0 * area_cable / area_duct if area_duct > 0 else 0.0

        cv2.circle(out, (out_cx, out_cy), tgt // 2, (0, 0, 0), 2)
        cv2.putText(out, "Circular Duct", (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(out, f"Occupancy: {occupancy:.2f} %",
                    (16, OUT_SIZE - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        out_path = OUTPUT_DIR / f"{stem}_frontal_circular.jpg"
        cv2.imwrite(str(out_path), out)

    # Final Result
    return {
        "filename": stem,
        "duct_type": duct_type,
        "duct_area_px2": area_duct,
        "cable_area_px2": area_cable,
        "occupancy_percent": occupancy
    }


# Batch Processing and CSV Saving
def process_dataset(dataset_dir, output_dir):
    """
    Iterates through all JSON files in the dataset,
    processes each one, and returns a list of results.
    """
    dataset_dir = Path(dataset_dir)
    json_files = list(dataset_dir.glob("*.json"))
    results = []

    print(f"🔍 Found {len(json_files)} JSON files in dataset.")

    for json_path in json_files:
        result = process_json_image(json_path)
        if result is not None:
            results.append(result)

    print(f"✅ Finished processing. Total valid results: {len(results)}")
    return results


def save_results_to_csv(results, csv_path):
    """Saves the results list into a CSV file."""
    fieldnames = ["filename", "duct_type", "duct_area_px2", "cable_area_px2", "occupancy_percent"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"💾 CSV saved to: {csv_path}")