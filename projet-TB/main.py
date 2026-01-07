import cv2, numpy as np, matplotlib.pyplot as plt

# Réglages 
VIDEO   = "Camera_15_04_58.mp4"   # chemin vers la vidéo
H_PHYS  = 2.0                     # hauteur réelle du fusible intact (mm)


# 1) Lecture et conversion en gris 
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise IOError(f"Impossible d’ouvrir '{VIDEO}'")
frames = []
while True:
    ret, im = cap.read()
    if not ret: break
    frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
cap.release()

# 2) Segmentation Otsu + nettoyage morpho léger 
def segment(gray):
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE,
                          np.ones((5,5),np.uint8), 1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN,
                          np.ones((3,3),np.uint8), 1)
    return th.astype(np.uint8)

# 3) Calibration sur la première frame via la plus grosse composante 
m0 = segment(frames[0])
nc, labels, stats, _ = cv2.connectedComponentsWithStats(m0)
areas = stats[1:, cv2.CC_STAT_AREA]
id_max = np.argmax(areas) + 1
H_pix      = stats[id_max, cv2.CC_STAT_HEIGHT]
mm_per_px  = H_PHYS / H_pix
print(f"Calibrage : H_pix = {H_pix}px  → 1px = {mm_per_px:.4f} mm")

# 4) Mesure du gap par transformée de distance 
gaps = []
for gray in frames:
    m = segment(gray)
    nc, _, stats, _ = cv2.connectedComponentsWithStats(m)

    if nc < 3:
        gaps.append(0)
        continue

    # on récupère les deux plus grosses composantes
    areas = stats[1:, cv2.CC_STAT_AREA]
    top2 = np.argsort(areas)[-2:] + 1

    # leurs boîtes englobantes horizontales
    boxes = [(stats[i,cv2.CC_STAT_LEFT], stats[i,cv2.CC_STAT_WIDTH])
             for i in top2]
    boxes.sort(key=lambda b: b[0])
    xL, wL = boxes[0]
    xR, _  = boxes[-1]
    xL_end = xL + wL
    xR_start = xR

    # création d'un masque du gap (zone entre les 2 boîtes)
    gap_zone = np.zeros_like(m, dtype=np.uint8)
    gap_zone[:, xL_end:xR_start] = (m[:, xL_end:xR_start] == 0).astype(np.uint8)

    # transformée de distance sur cette zone
    D = cv2.distanceTransform(gap_zone, cv2.DIST_L2, 5)
    r_max = D.max()
    gap_px = int(round(2 * r_max))
    gaps.append(gap_px)

# 5) Monotonie + conversion en mm + tracé 
d_mm = np.maximum.accumulate(gaps) * mm_per_px
plt.plot(d_mm, linewidth=1.4)
plt.xlabel("Frame index")
plt.ylabel("d [mm]")
plt.title("Ouverture du fusible (d vs frame)")
plt.grid(True)
plt.tight_layout()
plt.show()
