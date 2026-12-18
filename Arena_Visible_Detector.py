import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import mss
import numpy as np
from ultralytics import YOLO

APP_TITLE = "Arena Visible Detector"
MODEL_FILE = "yolov8n.pt"
CONFIDENCE = 0.38
SCAN_SCALE = 0.75
BEEP_COOLDOWN = 2.0

def resource_path(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)

class DetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("360x210")
        self.root.resizable(False, False)
        self.running = False
        self.stop_event = threading.Event()
        self.last_beep = 0.0
        self.model = None

        ttk.Label(root, text="Arena Visible Detector", font=("Segoe UI", 14, "bold")).pack(pady=(12, 4))
        ttk.Label(root, text="Обводит обнаруженных людей на изображении экрана.\nРаботает только с тем, что действительно видно.",
                  justify="center").pack(pady=4)
        self.status = ttk.Label(root, text="Статус: выключено")
        self.status.pack(pady=5)
        self.toggle = ttk.Button(root, text="Запустить распознавание", command=self.toggle_detection)
        self.toggle.pack(pady=5)
        ttk.Label(root, text="Важно: модель COCO не обучена специально для Arena Breakout.\nВозможны пропуски и ложные срабатывания.",
                  foreground="#8a4b08", justify="center").pack(pady=6)
        self.overlay = Overlay()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def toggle_detection(self):
        if not self.running:
            self.running = True
            self.stop_event.clear()
            self.toggle.config(text="Остановить распознавание")
            self.status.config(text="Статус: загружается модель…")
            threading.Thread(target=self.worker, daemon=True).start()
        else:
            self.running = False
            self.stop_event.set()
            self.overlay.set_boxes([])
            self.toggle.config(text="Запустить распознавание")
            self.status.config(text="Статус: выключено")

    def worker(self):
        try:
            model_path = resource_path(MODEL_FILE)
            self.model = YOLO(model_path)
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                while not self.stop_event.is_set():
                    shot = np.array(sct.grab(monitor))
                    frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
                    h, w = frame.shape[:2]
                    if SCAN_SCALE != 1.0:
                        small = cv2.resize(frame, (int(w*SCAN_SCALE), int(h*SCAN_SCALE)))
                    else:
                        small = frame
                    result = self.model.predict(small, conf=CONFIDENCE, classes=[0], verbose=False)[0]
                    boxes = []
                    if result.boxes is not None:
                        for b in result.boxes:
                            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                            boxes.append((int(x1 / SCAN_SCALE), int(y1 / SCAN_SCALE),
                                          int(x2 / SCAN_SCALE), int(y2 / SCAN_SCALE)))
                    self.root.after(0, self.overlay.set_boxes, boxes)
                    self.root.after(0, self.status.config, {"text": f"Статус: работает | обнаружено: {len(boxes)}"})
                    if boxes and time.time() - self.last_beep > BEEP_COOLDOWN:
                        self.last_beep = time.time()
                        try:
                            import winsound
                            winsound.Beep(1100, 120)
                        except Exception:
                            pass
                    time.sleep(0.08)
        except Exception as exc:
            self.running = False
            self.root.after(0, self.toggle.config, {"text": "Запустить распознавание"})
            self.root.after(0, self.status.config, {"text": "Ошибка запуска"})
            self.root.after(0, messagebox.showerror, "Ошибка", str(exc))

    def close(self):
        self.stop_event.set()
        self.overlay.destroy()
        self.root.destroy()

class Overlay:
    def __init__(self):
        self.root = tk.Toplevel()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-transparentcolor", "magenta")
        self.root.configure(bg="magenta")
        self.canvas = tk.Canvas(self.root, bg="magenta", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.withdraw()
        self.root.update_idletasks()
        self.root.geometry(f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0")
        self.root.deiconify()
        self._make_clickthrough()

    def _make_clickthrough(self):
        if sys.platform != "win32":
            return
        try:
            import ctypes
            hwnd = self.root.winfo_id()
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
            )
        except Exception:
            pass

    def set_boxes(self, boxes):
        try:
            self.canvas.delete("all")
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            self.canvas.config(width=sw, height=sh)
            for x1, y1, x2, y2 in boxes:
                self.canvas.create_rectangle(x1, y1, x2, y2, outline="#ff2020", width=3)
        except tk.TclError:
            pass

    def destroy(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass

if __name__ == "__main__":
    main = tk.Tk()
    app = DetectorApp(main)
    main.mainloop()
