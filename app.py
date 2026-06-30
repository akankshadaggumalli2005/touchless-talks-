#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Hand Gesture Recognition — GUI Edition
Wraps the original logic with a Tkinter frontend.
Displays detected gesture in English, Hindi, and Kannada.
All original detection logic is UNCHANGED.
"""

import csv
import copy
import argparse
import itertools
from collections import Counter
from collections import deque

import cv2 as cv
import numpy as np
import mediapipe as mp
import tkinter as tk
from tkinter import ttk, font as tkfont
from PIL import Image, ImageTk   # pip install Pillow

from utils import CvFpsCalc
from model import KeyPointClassifier
from model import PointHistoryClassifier


# ──────────────────────────────────────────────────────────────────────────────
# TRANSLATION TABLE  (add / edit gestures here)
# key  = English label (must match keypoint_classifier_label.csv exactly)
# ──────────────────────────────────────────────────────────────────────────────
TRANSLATIONS = {
    # English          Hindi (Devanagari)   Kannada
    "Open":          ("खुला",              "ತೆರೆದ"),
    "Close":         ("बंद",               "ಮುಚ್ಚಿದ"),
    "Pointer":       ("संकेत",             "ಸೂಚಕ"),
    "OK":            ("ठीक है",            "ಸರಿ"),
    "Peace":         ("शांति",             "ಶಾಂತಿ"),
    "Thumbs Up":     ("शाबाश",            "ಭಲೇ"),
    "Thumbs Down":   ("बुरा",              "ಕೆಟ್ಟ"),
    "Call Me":       ("मुझे कॉल करो",      "ನನಗೆ ಕರೆ ಮಾಡು"),
    "Rock":          ("रॉक",               "ರಾಕ್"),
    "Spider-Man":    ("स्पाइडर-मैन",       "ಸ್ಪೈಡರ್-ಮ್ಯಾನ್"),
}

FINGER_GESTURE_TRANSLATIONS = {
    "Stop":          ("रुको",              "ನಿಲ್ಲು"),
    "Clockwise":     ("दक्षिणावर्त",       "ಗಡಿಯಾರದ ದಿಕ್ಕಿನಲ್ಲಿ"),
    "Counter Clockwise": ("वामावर्त",      "ಗಡಿಯಾರದ ವಿರುದ್ಧ"),
    "Move":          ("चलो",               "ಚಲಿಸು"),
}


def translate(label: str, table: dict):
    """Return (english, hindi, kannada) for a label."""
    if label in table:
        hi, kn = table[label]
        return label, hi, kn
    return label, label, label   # fallback: show original


# ──────────────────────────────────────────────────────────────────────────────
# Original helper functions (UNCHANGED)
# ──────────────────────────────────────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help='cap width', type=int, default=960)
    parser.add_argument("--height", help='cap height', type=int, default=540)
    parser.add_argument('--use_static_image_mode', action='store_true')
    parser.add_argument("--min_detection_confidence",
                        help='min_detection_confidence',
                        type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence",
                        help='min_tracking_confidence',
                        type=int, default=0.5)
    args = parser.parse_args()
    return args


def select_mode(key, mode):
    number = -1
    if 48 <= key <= 57:
        number = key - 48
    if key == 110:
        mode = 0
    if key == 107:
        mode = 1
    if key == 104:
        mode = 2
    return number, mode


def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_array = np.empty((0, 2), int)
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point = [np.array((landmark_x, landmark_y))]
        landmark_array = np.append(landmark_array, landmark_point, axis=0)
    x, y, w, h = cv.boundingRect(landmark_array)
    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])
    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
    max_value = max(list(map(abs, temp_landmark_list)))
    def normalize_(n):
        return n / max_value
    temp_landmark_list = list(map(normalize_, temp_landmark_list))
    return temp_landmark_list


def pre_process_point_history(image, point_history):
    image_width, image_height = image.shape[1], image.shape[0]
    temp_point_history = copy.deepcopy(point_history)
    base_x, base_y = 0, 0
    for index, point in enumerate(temp_point_history):
        if index == 0:
            base_x, base_y = point[0], point[1]
        temp_point_history[index][0] = (temp_point_history[index][0] - base_x) / image_width
        temp_point_history[index][1] = (temp_point_history[index][1] - base_y) / image_height
    temp_point_history = list(itertools.chain.from_iterable(temp_point_history))
    return temp_point_history


def logging_csv(number, mode, landmark_list, point_history_list):
    if mode == 0:
        pass
    if mode == 1 and (0 <= number <= 9):
        csv_path = 'model/keypoint_classifier/keypoint.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])
    if mode == 2 and (0 <= number <= 9):
        csv_path = 'model/point_history_classifier/point_history.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *point_history_list])
    return


def draw_landmarks(image, landmark_point):
    if len(landmark_point) > 0:
        pairs = [
            (2,3),(3,4),(5,6),(6,7),(7,8),
            (9,10),(10,11),(11,12),(13,14),(14,15),(15,16),
            (17,18),(18,19),(19,20),(0,1),(1,2),(2,5),
            (5,9),(9,13),(13,17),(17,0),
        ]
        for a, b in pairs:
            cv.line(image, tuple(landmark_point[a]), tuple(landmark_point[b]), (0,0,0), 6)
            cv.line(image, tuple(landmark_point[a]), tuple(landmark_point[b]), (255,255,255), 2)
        tips = {4, 8, 12, 16, 20}
        for index, landmark in enumerate(landmark_point):
            r = 8 if index in tips else 5
            cv.circle(image, (landmark[0], landmark[1]), r, (255,255,255), -1)
            cv.circle(image, (landmark[0], landmark[1]), r, (0,0,0), 1)
    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]), (0,0,0), 1)
    return image


def draw_info_text(image, brect, handedness, hand_sign_text, finger_gesture_text):
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22), (0,0,0), -1)
    info_text = handedness.classification[0].label[0:]
    if hand_sign_text != "":
        info_text = info_text + ':' + hand_sign_text
    cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv.LINE_AA)
    if finger_gesture_text != "":
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 4, cv.LINE_AA)
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv.LINE_AA)
    return image


def draw_point_history(image, point_history):
    for index, point in enumerate(point_history):
        if point[0] != 0 and point[1] != 0:
            cv.circle(image, (point[0], point[1]), 1 + int(index / 2), (152, 251, 152), 2)
    return image


def draw_info(image, fps, mode, number):
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (0,0,0), 4, cv.LINE_AA)
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (255,255,255), 2, cv.LINE_AA)
    mode_string = ['Logging Key Point', 'Logging Point History']
    if 1 <= mode <= 2:
        cv.putText(image, "MODE:" + mode_string[mode - 1], (10, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv.LINE_AA)
        if 0 <= number <= 9:
            cv.putText(image, "NUM:" + str(number), (10, 110),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv.LINE_AA)
    return image


# ──────────────────────────────────────────────────────────────────────────────
# GUI APPLICATION
# ──────────────────────────────────────────────────────────────────────────────

class GestureApp:
    # Colour palette
    BG        = "#0d0f14"
    PANEL_BG  = "#13161e"
    ACCENT    = "#00e5ff"
    ACCENT2   = "#ff4081"
    TEXT_PRI  = "#e8eaf6"
    TEXT_SEC  = "#90a4ae"
    CARD_BG   = "#1a1d27"
    GREEN     = "#00e676"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("✋  Hand Gesture Recognition")
        self.root.configure(bg=self.BG)
        self.root.resizable(False, False)

        # State
        self.mode       = 0
        self.number     = -1
        self.running    = True

        # Models & camera ── same as original main()
        args = get_args()
        self.cap = cv.VideoCapture(args.device)
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH,  args.width)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

        mp_hands = mp.solutions.hands
        self.hands = mp_hands.Hands(
            static_image_mode=args.use_static_image_mode,
            max_num_hands=2,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )
        self.kp_clf   = KeyPointClassifier()
        self.ph_clf   = PointHistoryClassifier()

        with open('model/keypoint_classifier/keypoint_classifier_label.csv',
                  encoding='utf-8-sig') as f:
            self.kp_labels = [row[0] for row in csv.reader(f)]

        with open('model/point_history_classifier/point_history_classifier_label.csv',
                  encoding='utf-8-sig') as f:
            self.ph_labels = [row[0] for row in csv.reader(f)]

        self.cvFpsCalc            = CvFpsCalc(buffer_len=10)
        history_length            = 16
        self.point_history        = deque(maxlen=history_length)
        self.finger_gesture_history = deque(maxlen=history_length)
        self.history_length       = history_length
        self.use_brect            = True

        self._build_ui()
        self._poll_frame()

    # ── UI Layout ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = self.root

        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(root, bg=self.BG)
        hdr.pack(fill="x", padx=20, pady=(18, 6))

        tk.Label(hdr, text="✋", font=("Segoe UI Emoji", 26),
                 bg=self.BG, fg=self.ACCENT).pack(side="left")
        tk.Label(hdr, text="  Hand Gesture Recognition",
                 font=("Consolas", 20, "bold"),
                 bg=self.BG, fg=self.TEXT_PRI).pack(side="left")

        self.fps_lbl = tk.Label(hdr, text="FPS: --",
                                font=("Consolas", 11),
                                bg=self.BG, fg=self.TEXT_SEC)
        self.fps_lbl.pack(side="right", padx=10)

        tk.Frame(root, bg=self.ACCENT, height=2).pack(fill="x", padx=20)

        # ── Body ──────────────────────────────────────────────────────────────
        body = tk.Frame(root, bg=self.BG)
        body.pack(padx=20, pady=12)

        # Camera feed
        self.cam_lbl = tk.Label(body, bg="#000000",
                                relief="flat", bd=0)
        self.cam_lbl.grid(row=0, column=0, padx=(0, 16))

        # Right panel
        rp = tk.Frame(body, bg=self.PANEL_BG, width=280,
                      highlightbackground=self.ACCENT,
                      highlightthickness=1)
        rp.grid(row=0, column=1, sticky="nsew")
        rp.grid_propagate(False)
        body.grid_rowconfigure(0, weight=1)

        # ── Detected Gesture card ─────────────────────────────────────────────
        self._section(rp, "DETECTED GESTURE", self.ACCENT)

        self.en_lbl = self._lang_card(rp, "🇬🇧  English",  self.ACCENT,  "---")
        self.hi_lbl = self._lang_card(rp, "🇮🇳  हिन्दी",    self.ACCENT2, "---")
        self.kn_lbl = self._lang_card(rp, "🏳  ಕನ್ನಡ",     self.GREEN,   "---")

        tk.Frame(rp, bg="#2a2d3a", height=1).pack(fill="x", padx=12, pady=10)

        # ── Mode indicator ────────────────────────────────────────────────────
        self._section(rp, "MODE", self.TEXT_SEC)
        self.mode_lbl = tk.Label(rp, text="Normal",
                                 font=("Consolas", 11),
                                 bg=self.PANEL_BG, fg=self.TEXT_PRI)
        self.mode_lbl.pack(anchor="w", padx=16, pady=(0, 4))

        # ── Controls hint ─────────────────────────────────────────────────────
        hint_frame = tk.Frame(rp, bg="#0d0f14")
        hint_frame.pack(fill="x", padx=12, pady=(6, 12))
        hints = [
            ("N", "Normal mode"),
            ("K", "Log key points"),
            ("H", "Log point history"),
            ("0-9", "Label number"),
            ("ESC", "Quit"),
        ]
        for key, desc in hints:
            row = tk.Frame(hint_frame, bg="#0d0f14")
            row.pack(fill="x", pady=1)
            tk.Label(row, text=f" {key} ", font=("Consolas", 9, "bold"),
                     bg=self.ACCENT, fg="#000000",
                     padx=4).pack(side="left")
            tk.Label(row, text=f"  {desc}", font=("Consolas", 9),
                     bg="#0d0f14", fg=self.TEXT_SEC).pack(side="left")

        # ── Quit button ───────────────────────────────────────────────────────
        tk.Button(rp, text="⏹  QUIT", command=self._quit,
                  font=("Consolas", 11, "bold"),
                  bg=self.ACCENT2, fg="#ffffff",
                  activebackground="#c62828",
                  relief="flat", cursor="hand2",
                  pady=8).pack(fill="x", padx=12, pady=(4, 14))

        # bind keyboard to root window
        root.bind("<Key>", self._on_key)
        root.focus_force()

    def _section(self, parent, title, color):
        f = tk.Frame(parent, bg=self.PANEL_BG)
        f.pack(fill="x", padx=12, pady=(10, 2))
        tk.Label(f, text=title, font=("Consolas", 8, "bold"),
                 bg=self.PANEL_BG, fg=color).pack(side="left")

    def _lang_card(self, parent, lang_label, color, init_text):
        card = tk.Frame(parent, bg=self.CARD_BG,
                        highlightbackground=color,
                        highlightthickness=1)
        card.pack(fill="x", padx=12, pady=3)

        tk.Label(card, text=lang_label, font=("Segoe UI Emoji", 8),
                 bg=self.CARD_BG, fg=color).pack(anchor="w", padx=8, pady=(4, 0))

        val = tk.Label(card, text=init_text,
                       font=("Noto Sans", 16, "bold"),
                       bg=self.CARD_BG, fg=self.TEXT_PRI,
                       wraplength=230, justify="left")
        val.pack(anchor="w", padx=8, pady=(0, 6))
        return val

    # ── Key handling ───────────────────────────────────────────────────────────

    def _on_key(self, event):
        # Map tkinter keysym → ASCII keycode used by original select_mode()
        sym = event.keysym.lower()
        key_map = {"escape": 27, "n": 110, "k": 107, "h": 104}
        if sym in key_map:
            key = key_map[sym]
        elif sym.isdigit():
            key = ord(sym)
        else:
            return
        self.number, self.mode = select_mode(key, self.mode)
        if key == 27:
            self._quit()

    # ── Frame loop ─────────────────────────────────────────────────────────────

    def _poll_frame(self):
        if not self.running:
            return

        fps = self.cvFpsCalc.get()
        self.fps_lbl.config(text=f"FPS: {fps}")

        ret, image = self.cap.read()
        if not ret:
            self.root.after(30, self._poll_frame)
            return

        image      = cv.flip(image, 1)
        debug_image = copy.deepcopy(image)
        image       = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = self.hands.process(image)
        image.flags.writeable = True

        hand_sign_text    = ""
        finger_gesture_text = ""

        if results.multi_hand_landmarks is not None:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                   results.multi_handedness):
                brect         = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                pre_processed_landmark_list = pre_process_landmark(landmark_list)
                pre_processed_point_history_list = pre_process_point_history(
                    debug_image, self.point_history)

                logging_csv(self.number, self.mode,
                            pre_processed_landmark_list,
                            pre_processed_point_history_list)

                hand_sign_id = self.kp_clf(pre_processed_landmark_list)
                if hand_sign_id == 2:
                    self.point_history.append(landmark_list[8])
                else:
                    self.point_history.append([0, 0])

                finger_gesture_id = 0
                if len(pre_processed_point_history_list) == (self.history_length * 2):
                    finger_gesture_id = self.ph_clf(pre_processed_point_history_list)

                self.finger_gesture_history.append(finger_gesture_id)
                most_common_fg_id = Counter(self.finger_gesture_history).most_common()

                hand_sign_text    = self.kp_labels[hand_sign_id]
                finger_gesture_text = self.ph_labels[most_common_fg_id[0][0]]

                debug_image = draw_bounding_rect(self.use_brect, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image, brect, handedness,
                    hand_sign_text, finger_gesture_text)
        else:
            self.point_history.append([0, 0])

        debug_image = draw_point_history(debug_image, self.point_history)
        debug_image = draw_info(debug_image, fps, self.mode, self.number)

        # ── Update GUI labels ─────────────────────────────────────────────────
        en, hi, kn = translate(hand_sign_text or "---", TRANSLATIONS)
        self.en_lbl.config(text=en)
        self.hi_lbl.config(text=hi)
        self.kn_lbl.config(text=kn)

        mode_names = {0: "Normal", 1: "Log Key Points", 2: "Log Point History"}
        self.mode_lbl.config(text=mode_names.get(self.mode, "Normal"))

        # ── Show frame in tkinter ─────────────────────────────────────────────
        frame_rgb = cv.cvtColor(debug_image, cv.COLOR_BGR2RGB)
        # Resize to fit nicely (keep original logic untouched, just display it)
        h, w = frame_rgb.shape[:2]
        max_w = 720
        if w > max_w:
            scale  = max_w / w
            frame_rgb = cv.resize(frame_rgb, (max_w, int(h * scale)))

        img_tk = ImageTk.PhotoImage(Image.fromarray(frame_rgb))
        self.cam_lbl.config(image=img_tk)
        self.cam_lbl.image = img_tk   # keep reference

        self.root.after(10, self._poll_frame)

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def _quit(self):
        self.running = False
        self.cap.release()
        self.root.destroy()


# ──────────────────────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    app  = GestureApp(root)
    root.protocol("WM_DELETE_WINDOW", app._quit)
    root.mainloop()


if __name__ == '__main__':
    main()