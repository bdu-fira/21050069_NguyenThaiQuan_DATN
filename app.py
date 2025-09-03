import cv2
import time
import threading
import numpy as np
from pathlib import Path
from datetime import datetime
from flask import Flask, Response, jsonify, request, send_from_directory, session, render_template, redirect, url_for, flash
from openpyxl import load_workbook
from werkzeug.utils import secure_filename
import os, sys

sys.stdout.reconfigure(encoding='utf-8')

# ========================
# Nhận diện khuôn mặt (Histogram + Euclidean)
# ========================
class FaceRecognitionAttendance:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.known_faces = []
        self.known_names = []
        self.attended_today = set()
        self.today = datetime.now().strftime("%d/%m/%Y")
        self.selected_date = None   # ngày chọn (dd/mm/yyyy)

    def detect_faces(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces, gray

    def extract_face_features(self, face_image):
        face_resized = cv2.resize(face_image, (100, 100))
        features = []
        h, w = face_resized.shape
        cell_h, cell_w = h // 4, w // 4
        for i in range(4):
            for j in range(4):
                cell = face_resized[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                hist = cv2.calcHist([cell], [0], None, [256], [0, 256])
                features.extend(hist.flatten())
        return np.array(features, dtype=np.float32)

    def load_known_faces(self, faces_folder: str):
        self.known_faces.clear()
        self.known_names.clear()
        p = Path(faces_folder)
        if not p.exists():
            print(f"❌ Không thấy thư mục {faces_folder}")
            return
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        cnt = 0
        for imgp in p.iterdir():
            if imgp.suffix.lower() not in exts:
                continue
            img = cv2.imread(str(imgp))
            if img is None:
                continue
            faces, gray = self.detect_faces(img)
            if len(faces) == 0:
                print(f"⚠️ Không thấy mặt trong {imgp.name}")
                continue
            x, y, w, h = faces[0]
            roi = gray[y:y+h, x:x+w]
            feat = self.extract_face_features(roi)
            self.known_faces.append(feat)
            self.known_names.append(imgp.stem)
            cnt += 1
            print(f"✅ Tải: {imgp.stem}")
        print(f"📂 Đã tải {cnt} sinh viên.")

    def recognize_face(self, face_roi):
        if not self.known_faces:
            return "Unknown", 0.0
        f = self.extract_face_features(face_roi)
        min_dist, best = float("inf"), "Unknown"
        for name, kf in zip(self.known_names, self.known_faces):
            d = np.linalg.norm(f - kf)
            if d < min_dist:
                min_dist, best = d, name
        threshold = 50000
        if min_dist < threshold:
            conf = max(0.0, 100.0 - (min_dist/threshold*100.0))
            return best, conf
        return "Unknown", 0.0

    # ---- Điểm danh vào file lớp ----
    def diem_danh(self, ma_sv: str, ngay_diem_danh: str, class_file: str):
        try:
            fp = Path(class_file)
            if not fp.exists():
                return f"❌ File lớp không tồn tại: {class_file}"

            wb = load_workbook(fp)
            ws = wb.active

            ngay_input = datetime.strptime(ngay_diem_danh, "%d/%m/%Y").date()

            # Tìm cột ngày (bắt đầu từ G4)
            col_diem_danh = None
            for col in range(7, ws.max_column + 1):
                val = ws.cell(row=4, column=col).value
                if isinstance(val, datetime) and val.date() == ngay_input:
                    col_diem_danh = col
                    break
            if col_diem_danh is None:
                return "❌ Không tìm thấy cột ngày học trong file lớp"

            # Tìm MSSV ở cột 2
            row_ma_sv = None
            for row in range(4, ws.max_row + 1):
                cell_val = ws.cell(row=row, column=2).value
                if cell_val and str(cell_val).strip() == str(ma_sv):
                    row_ma_sv = row
                    break
            if row_ma_sv is None:
                return f"❌ Không tìm thấy MSSV {ma_sv} trong lớp"

            if ws.cell(row=row_ma_sv, column=col_diem_danh).value == "Có":
                return f"ℹ️ MSSV {ma_sv} đã điểm danh"
            ws.cell(row=row_ma_sv, column=col_diem_danh).value = "Có"
            wb.save(fp)
            return f"✅ Điểm danh thành công MSSV {ma_sv}"
        except Exception as e:
            return f"❌ Lỗi khi điểm danh: {e}"


# ========================
# Flask
# ========================
app = Flask(__name__)
app.secret_key = "supersecretkey"  # cần cho session

CLASSES_DIR = Path("classes")
CLASSES_DIR.mkdir(exist_ok=True)
CURRENT_CLASS = None

attendance = FaceRecognitionAttendance()
attendance.load_known_faces("known_faces")

running = False
camera = None
last_frame = None
visible_faces = 0
lock = threading.Lock()

# ========================
# Đăng nhập
# ========================
def load_users():
    users = {}
    if os.path.exists("users.txt"):
        with open("users.txt", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if "," in line:
                    username, password = line.split(",", 1)
                    users[username.strip()] = password.strip()
    return users

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        users = load_users()
        if username in users and users[username] == password:
            session["username"] = username
            return redirect(url_for("home"))
        else:
            return render_template("login.html", error="Sai tài khoản hoặc mật khẩu!")
    return render_template("login.html")

# ---- Trang chính ----
@app.route("/")
def index():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", username=session["username"])

# ---- Đăng xuất ----
@app.route("/logout")
def logout():
    session.pop("username", None)  # Xoá session
    flash("Bạn đã đăng xuất!", "info")
    return redirect(url_for("login"))


# ----------- UPLOAD FILE LỚP -----------
@app.route("/api/upload_class", methods=["POST"])
def api_upload_class():
    global CURRENT_CLASS
    if "file" not in request.files:
        return jsonify({"error": "Không có file"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "Tên file rỗng"}), 400

    filename = secure_filename(f.filename)
    save_path = CLASSES_DIR / filename
    f.save(save_path)

    CURRENT_CLASS = str(save_path)
    return jsonify({
        "status": f"Đã upload và chọn lớp {filename}",
        "file": CURRENT_CLASS
    })


# ----------- CHỌN NGÀY ĐIỂM DANH -----------
@app.route("/api/set_date", methods=["POST"])
def api_set_date():
    global CURRENT_CLASS
    if not CURRENT_CLASS:
        return jsonify({"error": "Chưa chọn lớp"}), 400
    
    data = request.get_json(silent=True) or {}
    ngay_str = data.get("date", "").strip()
    if not ngay_str:
        return jsonify({"error": "Thiếu tham số date (dd/mm/yyyy)"}), 400

    try:
        date_obj = datetime.strptime(ngay_str, "%d/%m/%Y")
    except:
        return jsonify({"error": "Sai định dạng ngày, phải dd/mm/yyyy"}), 400

    fp = Path(CURRENT_CLASS)
    wb = load_workbook(fp)
    ws = wb.active

    # Tìm cột cuối cùng có ngày ở hàng 4
    last_col = 6
    for col in range(7, ws.max_column + 1):
        val = ws.cell(row=4, column=col).value
        if isinstance(val, datetime):
            last_col = col

    # Nếu G4 trống thì điền, ngược lại thêm kế tiếp
    if ws.cell(row=4, column=7).value is None:
        target_col = 7
    else:
        target_col = last_col + 1

    # 👉 Chỉ ghi ngày ở hàng 4
    ws.cell(row=4, column=target_col, value=date_obj)

    wb.save(fp)

    attendance.selected_date = ngay_str
    return jsonify({"status": f"Đã chọn ngày {ngay_str}", "column": target_col})


def camera_loop():
    global camera, running, last_frame, visible_faces, CURRENT_CLASS

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("❌ Không thể mở webcam")
        running = False
        return

    while running:
        ret, frame = camera.read()
        if not ret:
            break

        # Xử lý nhận diện mặt...
        faces, gray = attendance.detect_faces(frame)
        visible_faces = len(faces)
        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            mssv, conf = attendance.recognize_face(roi)
            if CURRENT_CLASS and mssv != "Unknown" and conf > 60:
                ngay_diem_danh = attendance.selected_date or attendance.today
                result = attendance.diem_danh(mssv, ngay_diem_danh, CURRENT_CLASS)
                if result.startswith("✅") or result.startswith("ℹ️"):
                    attendance.attended_today.add(mssv)

        cv2.putText(frame, f"Ngay: {attendance.selected_date or attendance.today}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        with lock:
            last_frame = frame.copy()

        # Tạm nghỉ nhỏ để giảm tải CPU
        time.sleep(0.02)

    # Khi vòng lặp kết thúc, camera được release
    if camera is not None and camera.isOpened():
        camera.release()
        camera = None

    print("📷 Camera stopped")

# ----------- ĐIỂM DANH THỦ CÔNG (MSSV) -----------
@app.route("/api/manual_attendance", methods=["POST"])
def api_manual_attendance():
    global CURRENT_CLASS
    if not CURRENT_CLASS:
        return jsonify({"error": "Chưa chọn lớp"}), 400
    if not attendance.selected_date:
        return jsonify({"error": "Chưa chọn ngày điểm danh"}), 400

    data = request.get_json(silent=True) or {}
    ma_sv = str(data.get("mssv", "")).strip()
    if not ma_sv:
        return jsonify({"error": "Thiếu MSSV"}), 400

    ngay_diem_danh = attendance.selected_date or attendance.today
    result = attendance.diem_danh(ma_sv, ngay_diem_danh, CURRENT_CLASS)

    if result.startswith("✅") or result.startswith("ℹ️"):
        attendance.attended_today.add(ma_sv)

    return jsonify({"status": result})

# ---------- Routes ----------
@app.route("/")
def home():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")   # Dùng render_template thay vì send_from_directory

@app.route("/api/classes")
def api_classes():
    classes = sorted([p.stem for p in CLASSES_DIR.glob("*.xlsx")])
    current = Path(CURRENT_CLASS).stem if CURRENT_CLASS else None
    return jsonify({"classes": classes, "current_class": current})

@app.route("/api/select_class", methods=["POST"])
def api_select_class():
    global CURRENT_CLASS
    data = request.get_json(silent=True) or {}
    class_name = str(data.get("class_name", "")).strip()
    fp = CLASSES_DIR / f"{class_name}.xlsx"
    if not class_name or not fp.exists():
        return jsonify({"error": "Lớp không tồn tại"}), 404
    CURRENT_CLASS = str(fp)
    return jsonify({"status": f"Đang chọn lớp {class_name}", "file": CURRENT_CLASS})

@app.route("/api/start", methods=["POST"])
def api_start():
    global running
    if running:
        return jsonify({"status": "already_running"})
    if not CURRENT_CLASS:
        return jsonify({"error": "Chưa chọn lớp"}), 400
    if not attendance.selected_date:
        return jsonify({"error": "Chưa chọn ngày điểm danh"}), 400
    running = True
    t = threading.Thread(target=camera_loop, daemon=True)
    t.start()
    return jsonify({"status": "started"})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    global running, camera
    running = False

    # Nếu camera đang mở thì release luôn
    if camera is not None and camera.isOpened():
        camera.release()
        camera = None

    return jsonify({"status": "stopped"})

@app.route("/api/reset", methods=["POST"])
def api_reset():
    attendance.attended_today.clear()
    return jsonify({"status": "reset_done"})

@app.route("/api/status")
def api_status():
    current = Path(CURRENT_CLASS).stem if CURRENT_CLASS else None
    return jsonify({
        "today": attendance.today,
        "selected_date": attendance.selected_date,
        "running": running,
        "attended": sorted(list(attendance.attended_today)),
        "attended_count": len(attendance.attended_today),
        "visible_count": visible_faces,
        "current_class": current
    })

@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            if not running:
                time.sleep(0.1)
                continue
            frame = None
            with lock:
                if last_frame is not None:
                    frame = last_frame.copy()
            if frame is None:
                time.sleep(0.01)
                continue
            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                   buf.tobytes() + b"\r\n")
            time.sleep(0.03)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
