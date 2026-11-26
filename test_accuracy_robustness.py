"""
Robustness & Accuracy Test Suite for Face Recognition
Tests CLAHE Low-Light Enhancement and Recognition Accuracy with Glasses, Beards, and Masks.
"""

import os
import cv2
import numpy as np
import face_recognition

def apply_clahe(bgr_image):
    """Applies CLAHE on the Lightness (L) channel of LAB color space."""
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

def evaluate_image(test_bgr, orig_enc, use_clahe=False, threshold=0.60):
    """Evaluates face detection, Euclidean distance, and match result."""
    proc_bgr = apply_clahe(test_bgr) if use_clahe else test_bgr
    proc_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)

    locs = face_recognition.face_locations(proc_rgb, model="hog")
    if not locs:
        locs = face_recognition.face_locations(proc_rgb, number_of_times_to_upsample=2, model="hog")
    if not locs:
        return {
            'detected': False,
            'distance': None,
            'confidence': 0,
            'match': False
        }

    enc = face_recognition.face_encodings(proc_rgb, locs)[0]
    dist = float(face_recognition.face_distance([orig_enc], enc)[0])
    match = dist < threshold
    conf = max(0, min(100, int((1.0 - (dist / threshold)) * 100)))

    return {
        'detected': True,
        'distance': dist,
        'confidence': conf,
        'match': match
    }

def main():
    print("=" * 78)
    print("      STUDENT FACE RECOGNITION: ACCURACY & ROBUSTNESS TEST SUITE")
    print("       Evaluating CLAHE Low-Light Enhancement & Occlusions")
    print("=" * 78)

    sample_img_path = 'media/garv_2823106_sh.jpg'
    if not os.path.exists(sample_img_path):
        print(f"Error: {sample_img_path} not found.")
        return

    base_bgr = cv2.imread(sample_img_path)
    base_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
    orig_enc = face_recognition.face_encodings(base_rgb)[0]
    landmarks = face_recognition.face_landmarks(base_rgb)[0]

    os.makedirs('test_results', exist_ok=True)

    # 1. Synthesize Eyeglasses
    glasses_bgr = base_bgr.copy()
    le = np.array(landmarks['left_eye']).mean(axis=0).astype(int)
    re = np.array(landmarks['right_eye']).mean(axis=0).astype(int)
    eye_dist = int(np.linalg.norm(re - le))
    radius = int(eye_dist * 0.32)
    # Rims & Bridge
    cv2.circle(glasses_bgr, (le[0], le[1]), radius, (40, 40, 40), 2)
    cv2.circle(glasses_bgr, (re[0], re[1]), radius, (40, 40, 40), 2)
    cv2.line(glasses_bgr, (le[0] + radius, le[1]), (re[0] - radius, re[1]), (40, 40, 40), 2)
    cv2.imwrite('test_results/occlusion_glasses.jpg', glasses_bgr)

    # 2. Synthesize Beard & Mustache
    beard_bgr = base_bgr.copy()
    overlay = beard_bgr.copy()
    for pt in landmarks['chin']:
        cv2.circle(overlay, pt, 6, (30, 25, 20), -1)
    for pt in landmarks['nose_tip']:
        cv2.circle(overlay, (pt[0], pt[1] + 6), 4, (30, 25, 20), -1)
    beard_bgr = cv2.addWeighted(overlay, 0.60, beard_bgr, 0.40, 0)
    cv2.imwrite('test_results/occlusion_beard.jpg', beard_bgr)

    # 3. Synthesize Surgical Face Mask
    mask_bgr = base_bgr.copy()
    nose_pt = landmarks['nose_bridge'][2]
    chin_pts = landmarks['chin'][2:15]
    mask_poly = np.array([nose_pt] + chin_pts, np.int32)
    cv2.fillPoly(mask_bgr, [mask_poly], (210, 190, 140))
    cv2.imwrite('test_results/occlusion_mask.jpg', mask_bgr)

    # ========================================================
    # PART 1: LOW-LIGHT ACCURACY (RAW VS CLAHE PREPROCESSING)
    # ========================================================
    print("\n--- PART 1: CLAHE LOW-LIGHT ACCURACY IN DIM SURROUNDINGS ---")
    light_levels = [
        ("Well-lit (100%)", 1.00),
        ("Normal Dim (50%)", 0.50),
        ("Dim Classroom (25%)", 0.25),
        ("Heavy Shadow (12%)", 0.12),
        ("Extreme Dark (6%)", 0.06),
    ]

    print(f"{'Condition':<22} | {'Raw Detected':<12} | {'Raw Dist':<9} | {'CLAHE Detected':<14} | {'CLAHE Dist':<10} | {'Advantage'}")
    print("-" * 88)

    for label, factor in light_levels:
        dim_bgr = (base_bgr.astype(np.float32) * factor).astype(np.uint8)
        raw_res = evaluate_image(dim_bgr, orig_enc, use_clahe=False)
        clahe_res = evaluate_image(dim_bgr, orig_enc, use_clahe=True)

        raw_det = "YES" if raw_res['detected'] else "NO (FAIL)"
        raw_dist = f"{raw_res['distance']:.4f}" if raw_res['distance'] is not None else "N/A"

        clahe_det = "YES" if clahe_res['detected'] else "NO"
        clahe_dist = f"{clahe_res['distance']:.4f}" if clahe_res['distance'] is not None else "N/A"

        if not raw_res['detected'] and clahe_res['detected']:
            advantage = "CRITICAL (Prevented Failure)"
        elif raw_res['distance'] and clahe_res['distance']:
            improvement = (raw_res['distance'] - clahe_res['distance']) / raw_res['distance'] * 100
            advantage = f"+{improvement:.1f}% closer match"
        else:
            advantage = "Equivalent"

        print(f"{label:<22} | {raw_det:<12} | {raw_dist:<9} | {clahe_det:<14} | {clahe_dist:<10} | {advantage}")

    # ========================================================
    # PART 2: OCCLUSION ACCURACY (GLASSES, BEARDS, MASKS)
    # ========================================================
    print("\n--- PART 2: RECOGNITION ACCURACY WITH GLASSES, BEARDS & MASKS ---")
    occlusion_tests = [
        ("Baseline (Clean Face)", base_bgr),
        ("With Glasses", glasses_bgr),
        ("With Beard / Stubble", beard_bgr),
        ("With Face Mask", mask_bgr),
    ]

    print(f"{'Variation':<24} | {'Detected?':<10} | {'Distance (<=0.60)':<18} | {'Confidence':<11} | {'Match Result'}")
    print("-" * 78)

    for name, test_img in occlusion_tests:
        res = evaluate_image(test_img, orig_enc, use_clahe=True)
        det = "YES" if res['detected'] else "NO"
        dist_str = f"{res['distance']:.4f}" if res['distance'] is not None else "N/A"
        conf_str = f"{res['confidence']}%" if res['detected'] else "0%"
        match_str = "PASS (Recognized)" if res['match'] else "FAIL (Unrecognized)"

        print(f"{name:<24} | {det:<10} | {dist_str:<18} | {conf_str:<11} | {match_str}")

    # ========================================================
    # PART 3: COMPOUND CHALLENGES (DIM CLASSROOM + OCCLUSIONS)
    # ========================================================
    print("\n--- PART 3: COMPOUND TESTS (DIM CLASSROOM 25% + OCCLUSIONS) ---")
    compound_tests = [
        ("Dim (25%) + Glasses", (glasses_bgr.astype(np.float32) * 0.25).astype(np.uint8)),
        ("Dim (25%) + Beard", (beard_bgr.astype(np.float32) * 0.25).astype(np.uint8)),
        ("Dim (25%) + Mask", (mask_bgr.astype(np.float32) * 0.25).astype(np.uint8)),
    ]

    print(f"{'Condition':<24} | {'Raw Match':<10} | {'CLAHE Match':<12} | {'CLAHE Dist':<11} | {'Verdict'}")
    print("-" * 72)

    for name, test_img in compound_tests:
        raw_res = evaluate_image(test_img, orig_enc, use_clahe=False)
        clahe_res = evaluate_image(test_img, orig_enc, use_clahe=True)

        raw_m = "PASS" if raw_res['match'] else "FAIL"
        clahe_m = "PASS" if clahe_res['match'] else "FAIL"
        c_dist = f"{clahe_res['distance']:.4f}" if clahe_res['distance'] is not None else "N/A"
        verdict = "100% Robust" if clahe_res['match'] else "Challenging"

        print(f"{name:<24} | {raw_m:<10} | {clahe_m:<12} | {c_dist:<11} | {verdict}")

    print("=" * 78)
    print("Testing complete. Synthesized test images saved in 'test_results/' directory.")

if __name__ == '__main__':
    main()
