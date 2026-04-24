
import sys, os, cv2, tempfile
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageChops

def run_ela(pil_img, quality=90):
    """Perform Error Level Analysis (ELA) by resaving and measuring difference."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as t: 
        path = t.name
    pil_img.save(path, "JPEG", quality=quality)
    resaved = Image.open(path).convert("RGB")
    diff = np.array(ImageChops.difference(pil_img, resaved)).astype(np.float32) * 15
    os.remove(path)
    ela_map = diff.clip(0, 255).astype(np.uint8)
    return ela_map, float(np.mean(ela_map))

def analyze_image(path):
    print(f"\nEvaluating: {path}\n" + "-"*40)
    img = cv2.imread(path)
    if img is None:
        return print(f"Error loading image at {path}")
    
    # Resize image if it's too large to prevent slow processing
    if max(img.shape[:2]) > 1024:
        scale = 1024 / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pil_img = Image.fromarray(rgb)
    h, w = gray.shape

    results, scores = {}, {}

    # 1. ELA (Error Level Analysis)
    ela_map, ela_score = run_ela(pil_img)
    scores['ELA'] = (ela_score > 15.0, 25)
    results['ELA Map'] = ela_map

    # 2. Edge & Hough Lines detection for spliced edges
    edge_map = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edge_density = np.count_nonzero(edge_map) / max(edge_map.size, 1)
    lines = cv2.HoughLinesP(edge_map, 1, np.pi/180, 80, minLineLength=50, maxLineGap=10)
    hough_cnt = len(lines) if lines is not None else 0
    scores['Edge/Hough'] = (edge_density > 0.08 or hough_cnt > 10, 25)
    results['Edge Map'] = edge_map

    # 3. Block-level analysis for Noise and Laplacian Map
    b_size = 32
    lap_vars, noise_vals = [], []
    smooth = cv2.medianBlur(gray, 3).astype(np.float32)
    noise_map_raw = np.abs(gray.astype(np.float32) - smooth)
    
    for y in range(0, h - b_size, b_size):
        for x in range(0, w - b_size, b_size):
            lap_vars.append(cv2.Laplacian(gray[y:y+b_size, x:x+b_size], cv2.CV_64F).var())
            noise_vals.append(np.mean(noise_map_raw[y:y+b_size, x:x+b_size]))

    if lap_vars:
        m_lap, s_lap = np.mean(lap_vars), np.std(lap_vars)
        suspicious_lap = sum(1 for v in lap_vars if m_lap - v > 2 * s_lap)
        scores['Laplacian'] = ((suspicious_lap / len(lap_vars)) > 0.12, 10)
    
    if noise_vals:
        m_noi, s_noi = np.mean(noise_vals), np.std(noise_vals)
        suspicious_noi = sum(1 for v in noise_vals if abs(v - m_noi) > 2 * s_noi)
        scores['Noise'] = ((suspicious_noi / len(noise_vals)) > 0.15, 15)
        results['Noise Map'] = noise_map_raw.astype(np.uint8)

    # 4. Copy-Move Forgery Detection (ORB)
    orb = cv2.ORB_create(1000)
    kp, des = orb.detectAndCompute(gray, None)
    cm_matches = 0
    cm_img = rgb.copy()
    if des is not None and len(kp) > 1:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        for m in bf.match(des, des):
            if m.queryIdx != m.trainIdx and m.distance < 30:
                p1, p2 = np.array(kp[m.queryIdx].pt), np.array(kp[m.trainIdx].pt)
                if np.linalg.norm(p1 - p2) > 20: 
                    cm_matches += 1
                    if cm_matches <= 50:
                        cv2.line(cm_img, tuple(p1.astype(int)), tuple(p2.astype(int)), (0, 255, 0), 1)
    scores['Copy-Move'] = (cm_matches > 5, 15)
    results['Copy-Move'] = cm_img

    # 5. Face Analysis (Targeted ELA)
    face_img = rgb.copy()
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_flagged = False
    if os.path.exists(cascade_path):
        faces = cv2.CascadeClassifier(cascade_path).detectMultiScale(gray, 1.1, 5)
        for (fx, fy, fw, fh) in faces:
            _, f_score = run_ela(pil_img.crop((fx, fy, fx+fw, fy+fh)))
            if f_score > 18.0: face_flagged = True
            color = (255, 0, 0) if f_score > 18.0 else (0, 255, 0)
            cv2.rectangle(face_img, (fx, fy), (fx+fw, fy+fh), color, 2)
    scores['Face Analysis'] = (face_flagged, 10)
    results['Faces Detected'] = face_img

    # Final Score Calculation
    total_score = sum(w for (flagged, w) in scores.values() if flagged)
    verdict = "TAMPERED" if total_score > 60 else "SUSPICIOUS" if total_score > 35 else "AUTHENTIC"
    
    # Display the final report in the terminal
    for name, (flag, weight) in scores.items():
        status = f"FLAGGED (+{weight})" if flag else "Clean"
        print(f"  {name:15}: {status}")
    print(f"\nTOTAL SCORE: {total_score}/100 => {verdict}\n" + "="*40)

    # Visualization Setup
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.patch.set_facecolor("#1e1e1e")
    panels = [('Original Image', rgb)] + list(results.items())[:5]
    for ax, (title, img_data) in zip(axes.flatten(), panels):
        ax.imshow(img_data, cmap='gray' if len(img_data.shape) == 2 else None)
        ax.set_title(title, color="white", fontsize=12, pad=10)
        ax.axis('off')
    
    plt.suptitle(f"Verdict: {verdict} | Score: {total_score}/100", color="white", fontsize=16)
    plt.tight_layout()
    
    out_name = f"{os.path.splitext(os.path.basename(path))[0]}_report.png"
    plt.savefig(out_name, facecolor="#1e1e1e")
    plt.close()
    print(f"Visual report saved to: {out_name}\n")

if __name__ == '__main__':
    img_path = sys.argv[1] if len(sys.argv) > 1 else input("Enter path to image: ").strip().strip('"')
    if os.path.exists(img_path):
        analyze_image(img_path)
    else:
        print("File not found!")