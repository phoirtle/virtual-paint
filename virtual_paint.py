import cv2
import mediapipe as mp
import numpy as np
import math
import urllib.request
import os

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)

options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.VIDEO,  
    num_hands=1,                               
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5,
)

detector = mp_vision.HandLandmarker.create_from_options(options)

COLORS = [
    ("Merah",  (0,   0,   255)),
    ("Hijau",  (0,   200,  80)),
    ("Biru",   (255, 100,   0)),
    ("Kuning", (0,   220, 220)),
    ("Ungu",   (200,   0, 180)),
    ("Putih",  (255, 255, 255)),
    ("Hapus",  (0,     0,   0)),
]

BRUSH_SIZES  = [3, 6, 12, 20]  
HEADER_H     = 110            
ERASER_THICK = 40              

current_color     = COLORS[0][1] 
current_brush_idx = 1            
prev_x, prev_y    = 0, 0         

# inisialisasi kamera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

CAM_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
CAM_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# kanvas buat gambar
canvas = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)


# fungsi pembantu

def get_finger_states(landmarks):
    """
    tentuin jari mana yang tegak.
    landmark MediaPipe 0.10+ = list NormalizedLandmark dengan atribut .x, .y
    id landmark:
      8  = ujung telunjuk (tip),  6  = ruas tengah telunjuk (pip)
      12 = ujung tengah,          10 = ruas tengah tengah
      16 = ujung manis,           14 = ruas tengah manis
      20 = ujung kelingking,      18 = ruas tengah kelingking
    jari dianggap tegak jika Y ujung (tip) < Y ruas (pip)
    karena sumbu Y di layar: atas = 0, bawah = tinggi
    """
    index_up  = landmarks[8].y  < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up   = landmarks[16].y < landmarks[14].y
    pinky_up  = landmarks[20].y < landmarks[18].y
    return index_up, middle_up, ring_up, pinky_up


def lm_to_px(lm, w, h):
    """konversi koordinat landmark (float 0-1) ke pixel (int)."""
    return int(lm.x * w), int(lm.y * h)


def distance_2d(p1, p2):
    """jarak Euclidean antara dua titik 2D."""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def draw_header(frame, active_color, brush_idx):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (CAM_W, HEADER_H), (25, 25, 35), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    btn_w, padding, start_x = 80, 8, 10

    # tombol warna
    for i, (label, color) in enumerate(COLORS):
        x1 = start_x + i * (btn_w + padding)
        x2 = x1 + btn_w
        cv2.rectangle(frame, (x1, 8), (x2, 70), color, -1)
        # highlight untuk warna yang dipakai
        if color == active_color:
            cv2.rectangle(frame, (x1-3, 5), (x2+3, 73), (255, 255, 255), 3)
            cv2.rectangle(frame, (x1-5, 3), (x2+5, 75), (100, 200, 255), 1)
        else:
            cv2.rectangle(frame, (x1, 8), (x2, 70), (100, 100, 100), 1)
        txt_col = (0, 0, 0) if label != "Hapus" else (200, 200, 200)
        cv2.putText(frame, label, (x1+5, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, txt_col, 1, cv2.LINE_AA)

    # tombol ukuran kuas
    sx = start_x + len(COLORS) * (btn_w + padding) + 20
    cv2.putText(frame, "Kuas:", (sx, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    for i, size in enumerate(BRUSH_SIZES):
        cx, cy = sx + 60 + i * 45, 40
        col = (255, 255, 255) if i == brush_idx else (100, 100, 100)
        cv2.circle(frame, (cx, cy), size, col, -1)
        if i == brush_idx:
            cv2.circle(frame, (cx, cy), size + 3, (100, 200, 255), 1)

    # bagian info singkat
    cv2.putText(frame,
        "Virtual Paint",
        (10, HEADER_H - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)


def handle_selection(ix, iy, frame):
    global current_color, current_brush_idx
    btn_w, padding, start_x = 80, 8, 10

    if iy < HEADER_H:
        # buat cek tombol warna
        for i, (label, color) in enumerate(COLORS):
            x1 = start_x + i * (btn_w + padding)
            x2 = x1 + btn_w
            if x1 < ix < x2 and 8 < iy < 70:
                current_color = color
                cv2.rectangle(frame, (x1-3, 5), (x2+3, 73), (0, 220, 255), 3)
                return
        # buat cek tombol ukuran kuas
        sx = start_x + len(COLORS) * (btn_w + padding) + 20
        for i, size in enumerate(BRUSH_SIZES):
            cx, cy = sx + 60 + i * 45, 40
            if distance_2d((ix, iy), (cx, cy)) < 20:
                current_brush_idx = i
                return

print("   Telunjuk = Menggambar")
print("   Telunjuk + Tengah = Memilih")
print("   [C] Bersihkan kanvas  |  [Q]/Esc Keluar")

frame_timestamp_ms = 0

while True:
    success, frame = cap.read()
    if not success:
        print("❌ Gagal membaca frame kamera.")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    frame_timestamp_ms += 33  # asumsi ~30fps → ~33ms per frame
    result = detector.detect_for_video(mp_image, frame_timestamp_ms)

    drawing_mode   = False
    selection_mode = False

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]

        # gambar kerangka tangan untuk visualisasi
        CONNECTIONS = [
            (0,1),(1,2),(2,3),(3,4),
            (0,5),(5,6),(6,7),(7,8),
            (5,9),(9,10),(10,11),(11,12),
            (9,13),(13,14),(14,15),(15,16),
            (13,17),(0,17),(17,18),(18,19),(19,20),
        ]
        pts = [lm_to_px(lm, CAM_W, CAM_H) for lm in landmarks]
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (70, 70, 70), 1)
        for px_pt, py_pt in pts:
            cv2.circle(frame, (px_pt, py_pt), 3, (110, 110, 110), -1)

        # koordinat jari telunjuk dan jari tengah dalam pixel
        ix, iy = lm_to_px(landmarks[8],  CAM_W, CAM_H)
        mx, my = lm_to_px(landmarks[12], CAM_W, CAM_H)
        
        index_up, middle_up, ring_up, pinky_up = get_finger_states(landmarks)
        fingers_close = distance_2d((ix, iy), (mx, my)) < 45  # "rapat" < 45px

        if index_up and middle_up and fingers_close and not ring_up and not pinky_up:
            selection_mode = True
            prev_x, prev_y = 0, 0  # stop gambar
            mid_x = (ix + mx) // 2
            mid_y = (iy + my) // 2
            cv2.circle(frame, (mid_x, mid_y), 12, (0, 255, 255), 2)
            cv2.putText(frame, "SELECT", (mid_x - 30, mid_y - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            handle_selection(ix, iy, frame)

        elif index_up and not middle_up and not ring_up and not pinky_up:
            drawing_mode = True
            is_eraser    = (current_color == (0, 0, 0))
            thickness    = ERASER_THICK if is_eraser else BRUSH_SIZES[current_brush_idx]

            # mastiin cuma bisa gambar di bagian bawah header
            if iy > HEADER_H:
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = ix, iy  # mulai titik baru
                cv2.line(canvas, (prev_x, prev_y), (ix, iy), current_color, thickness)

            prev_x, prev_y = ix, iy
            cursor_col = (100, 200, 255) if not is_eraser else (200, 200, 200)
            cv2.circle(frame, (ix, iy), thickness // 2 + 2, cursor_col, 2)

        else:
            prev_x, prev_y = 0, 0

    else:
        prev_x, prev_y = 0, 0

    gray       = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask    = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
    mask_inv   = cv2.bitwise_not(mask)
    frame_bg   = cv2.bitwise_and(frame, frame, mask=mask_inv)  
    canvas_fg  = cv2.bitwise_and(canvas, canvas, mask=mask)     
    frame      = cv2.add(frame_bg, canvas_fg)                 

    draw_header(frame, current_color, current_brush_idx)

    if drawing_mode:
        s_label, s_col = "Drawing",   (100, 255, 150)
    elif selection_mode:
        s_label, s_col = "Selection", (0,   220, 255)
    else:
        s_label, s_col = "Standby",   (120, 120, 120)

    cv2.putText(frame, s_label, (15, HEADER_H + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, s_col, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Kuas: {BRUSH_SIZES[current_brush_idx]}px",
                (200, HEADER_H + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    cv2.imshow("Virtual Paint - MediaPipe 0.10+", frame)

    # 12. cek input dari keyboard
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:   # Q atau Esc = keluar
        break
    elif key == ord('c'):              # C = bersihkan kanvas
        canvas = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        print("Kanvas dibersihkan.")

cap.release()
cv2.destroyAllWindows()
detector.close()