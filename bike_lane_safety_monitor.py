#!/usr/bin/env python3
"""
Bike-lane safety monitor -- cyclist counting, vehicle
encroachment alerts and close-pass flags from one camera.

What it does:
    * Detection -- YOLOv8n (OpenCV DNN, no torch/ultralytics at
      run time) every 3rd frame for person, bicycle, car,
      motorcycle, bus and truck, with centroid tracking and
      persistent IDs per class.
    * Bike-lane zone -- an operator-defined polygon
      (LANE_ZONE_FRAC below, fractions of frame width/height;
      override with --lane-zone). Calibrate it to the painted
      lane (or the road-edge strip cyclists use) in your view.
    * Cyclist count -- bicycle tracks are counted, with a
      direction label from each track's net foot-point movement
      (left / right / toward camera / away from camera).
      Track counts are track segments, not distinct people: a
      cyclist missed for over ~1 s, or hidden behind a tree,
      gets a new ID.
    * Encroachment alert -- when a car, bus or truck foot point
      (bottom centre of its box) stays inside the lane zone for
      at least 1 second, an ENCROACHMENT event fires and the
      board shows a red alert while it continues. One event per
      continuous episode, not one per frame.
    * Close-pass flag -- when a vehicle box comes within a
      configurable pixel gap (--close-gap, default 60 px in the
      1280x720 working frame) of a bicycle box, a CLOSE PASS
      event fires, once per vehicle/cyclist pair episode.
    * Live board + timestamped event log, written next to the
      output video as <output>_events.log / <output>_summary.txt.

Honest limits:
    * The lane zone, the foot-point test and the pixel gap are
      IMAGE measurements, not surveyed road distances. A 60 px
      gap near the camera is a much smaller real distance than
      60 px far away. This is a monitoring aid, not evidence
      grade measurement and not a legal instrument.
    * A fixed camera is assumed. If the camera moves, the zone
      no longer lines up with the painted lane.
    * YOLOv8n sometimes labels a rider+bicycle as one box, or
      misses a partly hidden bicycle; counters report exactly
      what was detected.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a rendered street with a green bike
                lane, a cyclist and a car that veers into the
                lane and passes close is fed through the SAME
                tracker, zone and alert logic; the sim detector
                finds the figures from rendered pixels with
                colour masks -- it never reads the simulation's
                ground truth. Simulation is an internal logic
                check only, never a demo of real performance.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python bike_lane_safety_monitor.py --source pick
    python bike_lane_safety_monitor.py
    python bike_lane_safety_monitor.py --source 0
    python bike_lane_safety_monitor.py --source street.mp4 --loop --out demo.mp4
    python bike_lane_safety_monitor.py --simulate --out sim.mp4
    python bike_lane_safety_monitor.py --source street.mp4 ^
        --lane-zone "0.28,0.36;0.60,0.36;1.0,1.0;0.42,1.0" --close-gap 80

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.
    - yolov8n.onnx is included; if it is missing the script
      tries a one-time Ultralytics export.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys
import time
import urllib.request
from collections import Counter

import cv2
import numpy as np

WORK_W = 1280
WORK_H = 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
PANEL_W = WORK_W - VIDEO_W          # 320
CANVAS_H = VIDEO_H + STRIP_H        # 720

YOLO_URL = ("https://github.com/ultralytics/assets/releases/"
            "download/v8.3.0/yolov8n.pt")
# COCO class id -> label. Only road users this monitor cares about.
CLASSES = {0: "person", 1: "bicycle", 2: "car",
           3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLES = {"car", "bus", "truck", "motorcycle"}
ENCROACH_VEHICLES = {"car", "bus", "truck"}   # per spec
CONF = 0.35
NMS_THRESH = 0.45
DETECT_EVERY = 3                    # YOLO every 3rd frame (10 fps)
ROUND_DT = DETECT_EVERY / FPS
DEDUP_DIST_PX = 50
MIN_BOX_H = 24

# Bike-lane zone, (x, y) fractions of the frame, in order.
# Default calibrated to the demo clip (Mixkit 41884, two
# cyclists on a cobbled city street): the strip along the right
# road edge where the cyclists ride, over the green-painted
# lane visible in the foreground. The cars stay on the left of
# the street, outside the zone. Recalibrate per camera with
# --lane-zone.
LANE_ZONE_FRAC = [(0.28, 0.36), (0.60, 0.36),
                  (1.00, 1.00), (0.42, 1.00)]
# Simulation renders its lane as a horizontal strip, so it uses
# its own zone unless the user overrides --lane-zone.
SIM_ZONE_FRAC = [(0.0, 0.694), (1.0, 0.694),
                 (1.0, 0.889), (0.0, 0.889)]

ENCROACH_SUSTAIN_S = 1.0            # foot in zone this long = alert
CLOSE_GAP_PX = 60                   # vehicle/bicycle box gap flag
HOLD_S = 1.2                        # hold track through misses
MATCH_GATE_FRAC = 0.9

LABEL_COLOURS = {
    "bicycle": (60, 230, 120),      # green
    "person": (255, 200, 60),       # cyan-ish (BGR)
    "car": (60, 60, 240),           # red
    "motorcycle": (0, 165, 255),    # orange
    "bus": (200, 60, 200),          # purple
    "truck": (40, 40, 200),         # dark red
}

# Simulation figure colours (BGR), one saturated hue each so the
# colour-mask sim detector can find them from pixels alone.
SIM_BIKE = (0, 140, 255)            # orange bicycle
SIM_RIDER = (255, 0, 255)           # magenta rider torso
SIM_CAR = (255, 80, 0)              # blue car body


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pick_file():
    """Open a file-picker dialog so the user can choose a video."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title="Choose a video file",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return None
    return path or None


def open_source(source):
    """Return a cv2.VideoCapture for a path, webcam index or picker."""
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen. Pass --source <video file> or a "
                  "webcam index (e.g. --source 0).")
            sys.exit(1)
        source = path
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source!r}")
        sys.exit(1)
    return cap


def parse_zone(text):
    """Parse --lane-zone 'x,y;x,y;...' (frame fractions, >=3 pts)."""
    pts = []
    for part in text.split(";"):
        xs, ys = part.split(",")
        pts.append((float(xs), float(ys)))
    if len(pts) < 3:
        raise ValueError("lane zone needs at least 3 points")
    return pts


def zone_poly_px(zone_frac, w=WORK_W, h=WORK_H):
    return np.array([[x * w, y * h] for x, y in zone_frac],
                    dtype=np.float32)


def box_gap(a, b):
    """Edge-to-edge gap in px between two [x,y,w,h] boxes (0 if
    they overlap)."""
    dx = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]), 0.0)
    dy = max(b[1] - (a[1] + a[3]), a[1] - (b[1] + b[3]), 0.0)
    return math.hypot(dx, dy)


# ---------------------------------------------------------------------------
# Detection sources -- real mode (YOLOv8 via OpenCV DNN) and
# simulation (colour masks). Both return a list of
# [x, y, w, h, conf, label] in working-frame coordinates.
# ---------------------------------------------------------------------------
def ensure_weights(path):
    """Return a usable yolov8n.onnx path, exporting it if needed."""
    if os.path.exists(path):
        return path
    print(f"Weights not found at {path}; trying Ultralytics export ...")
    try:
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(path) or ".", "yolov8n.pt")
        if not os.path.exists(pt):
            print("Downloading yolov8n.pt ...")
            urllib.request.urlretrieve(YOLO_URL, pt)
        print("Exporting yolov8n.pt -> yolov8n.onnx (one-time) ...")
        YOLO(pt).export(format="onnx", imgsz=640)
        exported = os.path.join(os.path.dirname(path) or ".",
                                "yolov8n.onnx")
        if os.path.exists(exported) and exported != path:
            os.replace(exported, path)
        return path
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"Could not obtain weights: {exc}")
        print("Download yolov8n.onnx and place it next to this script, or")
        print("install ultralytics (`pip install ultralytics`) and re-run.")
        sys.exit(1)


class YoloDetector:
    """YOLOv8n road-user detection through OpenCV DNN."""

    def __init__(self, weights_path, conf=CONF):
        self.net = cv2.dnn.readNetFromONNX(ensure_weights(weights_path))
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        # YOLOv8 ONNX output is [1, 84, N]: 4 box coords + 80
        # class scores, NO objectness channel.
        out = self.net.forward()[0].T  # [8400, 84]
        scores = out[:, 4:].max(axis=1)
        classes = out[:, 4:].argmax(axis=1)
        h, w = frame.shape[:2]
        by_label = {}
        for (cx, cy, bw, bh), s, c in zip(out[:, :4], scores, classes):
            c = int(c)
            if c not in CLASSES or s < self.conf:
                continue
            box = [float((cx - bw / 2) * w / 640),
                   float((cy - bh / 2) * h / 640),
                   float(bw * w / 640), float(bh * h / 640),
                   float(s), CLASSES[c]]
            if box[3] < MIN_BOX_H or box[3] > 0.98 * h:
                continue
            by_label.setdefault(CLASSES[c], []).append(box)
        dets = []
        for label, boxes in by_label.items():
            # NMS per class: a person box and the bicycle box
            # under them overlap heavily and must not suppress
            # each other.
            idx = cv2.dnn.NMSBoxes([b[:4] for b in boxes],
                                   [b[4] for b in boxes],
                                   self.conf, NMS_THRESH)
            kept = [boxes[int(i)] for i in idx.flatten()] \
                if len(idx) else []
            # Centre-distance dedup within the class.
            kept.sort(key=lambda b: -b[4])
            deduped = []
            for b in kept:
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                if any(math.hypot(cx - (d[0] + d[2] / 2),
                                  cy - (d[1] + d[3] / 2))
                       < DEDUP_DIST_PX for d in deduped):
                    continue
                deduped.append(b)
            dets.extend(deduped)
        return dets


def _colour_boxes(hsv, bgr, label, min_area, expand):
    """Boxes around blobs of one saturated colour."""
    px = np.uint8([[bgr]])
    hue = int(cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0, 0])
    lo = np.array([max(0, hue - 9), 90, 60])
    hi = np.array([min(179, hue + 9), 255, 255])
    if hue < 9 or hue > 170:        # red wraps around hue 0/179
        mask = cv2.inRange(hsv, np.array([0, 90, 60]),
                           np.array([9, 255, 255]))
        mask |= cv2.inRange(hsv, np.array([170, 90, 60]),
                            np.array([179, 255, 255]))
    else:
        mask = cv2.inRange(hsv, lo, hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ex, ey, ew, eh = expand
        boxes.append([float(x - ex * w), float(y - ey * h),
                      float(w * ew), float(h * eh), 1.0, label])
    return boxes


def sim_detect(frame):
    """Colour-blob source for the rendered street.

    Orange = bicycle, magenta = rider (person), blue = car.
    Reads rendered pixels only -- no ground truth.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    dets = []
    dets += _colour_boxes(hsv, SIM_BIKE, "bicycle", 500,
                          (0.05, 0.05, 1.1, 1.1))
    dets += _colour_boxes(hsv, SIM_RIDER, "person", 400,
                          (0.2, 0.1, 1.4, 1.6))
    dets += _colour_boxes(hsv, SIM_CAR, "car", 3000,
                          (0.02, 0.05, 1.04, 1.1))
    # One figure can split into two colour blobs (the bicycle's
    # two wheels; the car body cut in two by the cyclist drawn
    # over it). Union same-label boxes that nearly touch, the
    # same dedup idea the real detector applies per class.
    merged = []
    for d in dets:
        for m in merged:
            if m[5] == d[5] and box_gap(m, d) < 70:
                x0 = min(m[0], d[0]); y0 = min(m[1], d[1])
                x1 = max(m[0] + m[2], d[0] + d[2])
                y1 = max(m[1] + m[3], d[1] + d[3])
                m[0], m[1], m[2], m[3] = x0, y0, x1 - x0, y1 - y0
                break
        else:
            merged.append(d)
    return merged


# ---------------------------------------------------------------------------
# Tracker + safety logic -- shared by real and simulation modes.
# ---------------------------------------------------------------------------
class SafetyTracker:
    def __init__(self, zone_frac, close_gap=CLOSE_GAP_PX):
        self.zone = zone_poly_px(zone_frac)
        self.close_gap = close_gap
        self.tracks = {}            # id -> dict (live)
        self.all_tracks = []        # every track ever created
        self.now = 0.0
        self.next_id = 1
        self.events = []            # (t, text)
        self.detection_rounds = 0
        self.detections = Counter()
        self.peak_cyclists = 0
        self.encroachments = 0
        self.close_passes = 0
        self._close_pairs = set()   # (vehicle_id, bicycle_id) active
        self.min_close_gap = None   # smallest gap that flagged

    def _log(self, t, text):
        self.events.append((t, text))

    def on_loop(self, t):
        """Video wrapped: identities cannot carry across the
        restart, so tracks reset. Cumulative counters continue."""
        self.tracks.clear()
        self._close_pairs.clear()
        self._log(t, "LOOP -- video wrapped, tracks reset")

    def _in_zone(self, foot):
        return cv2.pointPolygonTest(self.zone, foot, False) >= 0

    def update(self, dets, t):
        """One detection round."""
        self.detection_rounds += 1
        self.now = t
        for d in dets:
            self.detections[d[5]] += 1

        # Match detections to same-label tracks, nearest first.
        pairs = []
        for tr in self.tracks.values():
            for i, b in enumerate(dets):
                if b[5] != tr["label"]:
                    continue
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                gate = MATCH_GATE_FRAC * max(tr["box"][2], tr["box"][3],
                                             b[2], b[3]) + 30
                if d < gate:
                    pairs.append((d, tr["id"], i))
        pairs.sort(key=lambda p: p[0])
        used_tracks, used = set(), set()
        for _d, tid, i in pairs:
            if tid in used_tracks or i in used:
                continue
            used_tracks.add(tid)
            used.add(i)
            tr = self.tracks[tid]
            b = dets[i]
            old = tr["box"]
            new_box = [0.5 * old[j] + 0.5 * b[j] for j in range(4)]
            tr["box"] = new_box
            tr["cx"] = new_box[0] + new_box[2] / 2
            tr["cy"] = new_box[1] + new_box[3] / 2
            tr["last_seen"] = t
            tr["foot"] = (tr["cx"], new_box[1] + new_box[3])
        for i, b in enumerate(dets):
            if i in used:
                continue
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            tr = {"id": self.next_id, "label": b[5],
                  "box": b[:4], "cx": cx, "cy": cy,
                  "born": t, "last_seen": t,
                  "foot": (cx, b[1] + b[3]),
                  "first_foot": (cx, b[1] + b[3]),
                  "first_h": b[3],
                  "in_zone_since": None, "encroaching": False}
            self.tracks[self.next_id] = tr
            self.all_tracks.append(tr)
            self.next_id += 1
            if b[5] == "bicycle":
                self._log(t, f"CYCLIST #{tr['id']} entered")
        for tid in [k for k, tr in self.tracks.items()
                    if t - tr["last_seen"] > HOLD_S]:
            self.tracks.pop(tid)

        fresh = [tr for tr in self.tracks.values()
                 if t - tr["last_seen"] <= 0.31]
        self.peak_cyclists = max(
            self.peak_cyclists,
            sum(1 for tr in fresh if tr["label"] == "bicycle"))

        self._check_encroachment(fresh, t)
        self._check_close_pass(fresh, t)

    def _check_encroachment(self, fresh, t):
        for tr in fresh:
            if tr["label"] not in ENCROACH_VEHICLES:
                continue
            if self._in_zone(tr["foot"]):
                if tr["in_zone_since"] is None:
                    tr["in_zone_since"] = t
                elif (not tr["encroaching"]
                      and t - tr["in_zone_since"]
                      >= ENCROACH_SUSTAIN_S):
                    tr["encroaching"] = True
                    self.encroachments += 1
                    self._log(t, f"ENCROACHMENT -- {tr['label']} "
                                 f"#{tr['id']} in bike lane "
                                 f">= {ENCROACH_SUSTAIN_S:.0f} s")
            else:
                if tr["encroaching"]:
                    self._log(t, f"ENCROACHMENT END -- "
                                 f"{tr['label']} #{tr['id']} "
                                 f"left the lane")
                tr["in_zone_since"] = None
                tr["encroaching"] = False

    def _check_close_pass(self, fresh, t):
        bikes = [tr for tr in fresh if tr["label"] == "bicycle"]
        vehicles = [tr for tr in fresh if tr["label"] in VEHICLES]
        active = set()
        for v in vehicles:
            for b in bikes:
                gap = box_gap(v["box"], b["box"])
                key = (v["id"], b["id"])
                if gap <= self.close_gap:
                    active.add(key)
                    if key not in self._close_pairs:
                        self.close_passes += 1
                        if (self.min_close_gap is None
                                or gap < self.min_close_gap):
                            self.min_close_gap = gap
                        self._log(t, f"CLOSE PASS -- {v['label']} "
                                     f"#{v['id']} within "
                                     f"{gap:.0f} px of cyclist "
                                     f"#{b['id']}")
                elif gap <= self.close_gap * 1.5 and \
                        key in self._close_pairs:
                    active.add(key)   # hysteresis: same episode
        self._close_pairs = active

    # -- reporting helpers -------------------------------------------
    def fresh(self, label=None, window=0.31):
        out = [tr for tr in self.tracks.values()
               if self.now - tr["last_seen"] <= window]
        if label:
            out = [tr for tr in out if tr["label"] == label]
        return out

    def alert_active(self):
        return any(tr["encroaching"] for tr in self.tracks.values())

    def cyclist_tracks(self):
        return [tr for tr in self.all_tracks
                if tr["label"] == "bicycle"]

    @staticmethod
    def direction(tr):
        """Direction from net movement + box-size change.

        A cyclist riding away shrinks in the image even when a
        following camera keeps their foot point drifting down
        the frame, so toward/away is read from box height, not
        foot y. Left/right is net horizontal foot movement.
        """
        dx = tr["foot"][0] - tr["first_foot"][0]
        ratio = tr["box"][3] / max(tr["first_h"], 1.0)
        if ratio < 0.78:
            return "away"
        if ratio > 1.28:
            return "toward"
        if abs(dx) < 30:
            return "unclear"
        return "right" if dx > 0 else "left"

    def direction_counts(self):
        counts = Counter()
        for tr in self.cyclist_tracks():
            if tr["last_seen"] - tr["born"] >= 1.0:
                counts[self.direction(tr)] += 1
        return counts

    def summary(self, duration_s, frames, loop_passes):
        return {
            "frames": frames,
            "duration_s": round(duration_s, 1),
            "detection_rounds": self.detection_rounds,
            "detections": dict(self.detections),
            "cyclist_tracks": len(self.cyclist_tracks()),
            "peak_cyclists": self.peak_cyclists,
            "directions": dict(self.direction_counts()),
            "vehicle_tracks": sum(
                1 for tr in self.all_tracks
                if tr["label"] in VEHICLES),
            "encroachments": self.encroachments,
            "close_passes": self.close_passes,
            "min_close_gap": (None if self.min_close_gap is None
                              else round(self.min_close_gap)),
            "loop_passes": loop_passes,
            "events": self.events,
        }


# ---------------------------------------------------------------------------
# Simulation -- rendered street, same pixel pipeline.
# A 15 s cycle repeats: a cyclist rides left-to-right in the
# green bike lane; a faster car in the traffic lane veers down
# into the bike lane, stays there (encroachment), passes within
# a few pixels of the cyclist (close pass), then returns to its
# lane and exits. Background colours are deliberately
# desaturated so only the three figure colours pass the masks.
# ---------------------------------------------------------------------------
class StreetSim:
    CYCLE_S = 15.0
    LANE_TOP = 500                  # bike lane strip y 500..640
    LANE_BOT = 640

    def __init__(self, w=WORK_W, h=WORK_H, fps=FPS):
        self.w, self.h, self.fps = w, h, fps
        self.t = 0.0

    def _cyclist_x(self, ct):
        return 260 + 58 * ct        # left -> right, ~58 px/s

    def _car(self, ct):
        """Car centre x and foot y over the cycle."""
        x = -260 + 145 * ct
        if ct < 3.5:
            foot_y = 472            # traffic lane, above the zone
        elif ct < 5.0:              # veer into the bike lane
            foot_y = 472 + (578 - 472) * (ct - 3.5) / 1.5
        elif ct < 9.0:
            foot_y = 578            # sustained in the lane
        elif ct < 10.5:             # return to traffic lane
            foot_y = 578 - (578 - 472) * (ct - 9.0) / 1.5
        else:
            foot_y = 472
        return x, foot_y

    def frame(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:] = (150, 140, 120)                    # sky/buildings
        cv2.rectangle(img, (0, 300), (self.w, self.h),
                      (95, 95, 95), -1)             # asphalt
        # Traffic lane dashes.
        for x in range(0, self.w, 120):
            cv2.rectangle(img, (x, 392), (x + 60, 400),
                          (210, 210, 210), -1)
        # Bike lane: muted green strip with white edges.
        cv2.rectangle(img, (0, self.LANE_TOP), (self.w, self.LANE_BOT),
                      (80, 130, 80), -1)
        cv2.line(img, (0, self.LANE_TOP), (self.w, self.LANE_TOP),
                 (235, 235, 235), 4)
        cv2.line(img, (0, self.LANE_BOT), (self.w, self.LANE_BOT),
                 (235, 235, 235), 4)
        for x in range(40, self.w, 160):            # bike symbols
            cv2.circle(img, (x, 570), 16, (220, 220, 220), 3)

        ct = self.t % self.CYCLE_S
        # Car first (cyclist drawn on top when they overlap).
        car_x, car_foot = self._car(ct)
        self._draw_car(img, car_x, car_foot)
        self._draw_cyclist(img, self._cyclist_x(ct), 612)
        self.t += 1.0 / self.fps
        return img

    def _draw_car(self, img, cx, foot_y):
        cx, foot_y = int(cx), int(foot_y)
        cv2.rectangle(img, (cx - 130, foot_y - 78),
                      (cx + 130, foot_y - 18), SIM_CAR, -1)
        cv2.rectangle(img, (cx - 78, foot_y - 118),
                      (cx + 62, foot_y - 78), SIM_CAR, -1)
        cv2.rectangle(img, (cx - 66, foot_y - 110),
                      (cx + 50, foot_y - 84), (60, 60, 60), -1)
        for wx in (cx - 84, cx + 84):
            cv2.circle(img, (wx, foot_y - 16), 17, (25, 25, 25), -1)

    def _draw_cyclist(self, img, cx, foot_y):
        cx, foot_y = int(cx), int(foot_y)
        # Orange bicycle: two wheels + frame bars (thick, so the
        # colour blob is one solid contour).
        for wx in (cx - 52, cx + 52):
            cv2.circle(img, (wx, foot_y - 34), 34, SIM_BIKE, 9)
        cv2.line(img, (cx - 52, foot_y - 34), (cx - 6, foot_y - 84),
                 SIM_BIKE, 10)
        cv2.line(img, (cx + 52, foot_y - 34), (cx - 6, foot_y - 84),
                 SIM_BIKE, 10)
        cv2.line(img, (cx - 6, foot_y - 84), (cx + 38, foot_y - 88),
                 SIM_BIKE, 10)
        cv2.line(img, (cx + 38, foot_y - 88), (cx + 52, foot_y - 34),
                 SIM_BIKE, 10)
        # Magenta rider torso + dark legs/head.
        cv2.line(img, (cx - 14, foot_y - 92), (cx - 2, foot_y - 40),
                 (30, 30, 30), 13)
        cv2.line(img, (cx + 6, foot_y - 92), (cx + 16, foot_y - 44),
                 (30, 30, 30), 13)
        cv2.rectangle(img, (cx - 26, foot_y - 152),
                      (cx + 22, foot_y - 90), SIM_RIDER, -1)
        cv2.circle(img, (cx + 2, foot_y - 168), 15, (150, 190, 230), -1)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def overlay(frame, tracker, t):
    out = frame.copy()
    zone = tracker.zone.astype(np.int32)
    tint = out.copy()
    cv2.fillPoly(tint, [zone], (60, 200, 60))
    out = cv2.addWeighted(out, 0.88, tint, 0.12, 0)
    cv2.polylines(out, [zone], True,
                  (40, 40, 240) if tracker.alert_active()
                  else (60, 230, 120), 3)
    zx, zy = int(zone[:, 0].min()) + 10, int(zone[:, 1].min()) + 30
    label = "BIKE LANE -- ENCROACHMENT!" if tracker.alert_active() \
        else "BIKE LANE"
    lx, ly = max(8, zx), max(30, zy)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                  0.8, 2)
    cv2.rectangle(out, (lx - 6, ly - th - 8), (lx + tw + 6, ly + 8),
                  (15, 15, 15), -1)
    cv2.putText(out, label, (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (40, 40, 240) if tracker.alert_active()
                else (60, 230, 120), 2)
    for tr in tracker.tracks.values():
        colour = LABEL_COLOURS[tr["label"]]
        if tr["encroaching"]:
            colour = (40, 40, 255)
        x, y, bw, bh = [int(v) for v in tr["box"]]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), colour, 2)
        fx, fy = int(tr["foot"][0]), int(tr["foot"][1])
        cv2.circle(out, (fx, fy), 6, colour, -1)
        tag = f"{tr['label']} #{tr['id']}"
        if tr["encroaching"]:
            tag += " ENCROACHING"
        lx = max(5, min(x + 4, out.shape[1] - 330))
        ly = max(24, y - 8)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, 2)
        cv2.rectangle(out, (lx - 4, ly - th - 6),
                      (lx + tw + 4, ly + 6), (15, 15, 15), -1)
        cv2.putText(out, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, colour, 2)
    return out


def draw_strip(tracker, w=VIDEO_W, h=STRIP_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (24, 24, 24)
    alert = tracker.alert_active()
    status = ("!! VEHICLE IN BIKE LANE !!" if alert
              else "LANE CLEAR")
    cv2.putText(img, status, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                1.05, (50, 50, 255) if alert else (60, 230, 120), 3)
    dirs = tracker.direction_counts()
    dir_text = "  ".join(f"{k}:{dirs[k]}" for k in
                         ("right", "left", "toward", "away", "unclear")
                         if dirs.get(k)) or "none yet"
    cv2.putText(img, f"cyclist directions: {dir_text}"[:72],
                (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (220, 220, 220), 2)
    cv2.putText(img, "Zone + pixel gap are image measurements, "
                     "not surveyed metres.",
                (24, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (165, 165, 165), 1)
    if tracker.events:
        et, text = tracker.events[-1]
        cv2.putText(img, f"last: {et:.1f}s {text}"[:78],
                    (24, 164), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (190, 190, 190), 1)
    return img


def draw_panel(tracker, t, mode_label, w=PANEL_W, h=CANVAS_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)
    dirs = tracker.direction_counts()
    lines = [
        ("BIKE LANE SAFETY", 0.72, (60, 230, 120), 2),
        (mode_label, 0.55, (200, 200, 200), 1),
        (f"t = {t:5.1f} s", 0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        (f"CYCLISTS NOW: {len(tracker.fresh('bicycle', HOLD_S))}", 0.62,
         (235, 235, 235), 2),
        (f"cyclist tracks: {len(tracker.cyclist_tracks())}", 0.55,
         (200, 200, 200), 1),
        (f"peak cyclists: {tracker.peak_cyclists}", 0.55,
         (200, 200, 200), 1),
        (f"vehicles now: "
         f"{sum(len(tracker.fresh(v, HOLD_S)) for v in VEHICLES)}",
         0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        (f"ENCROACHMENTS: {tracker.encroachments}", 0.62,
         (50, 50, 255) if tracker.alert_active()
         else (235, 235, 235), 2),
        (f"CLOSE PASSES: {tracker.close_passes}", 0.62,
         (0, 180, 255), 2),
        (f"close gap <= {tracker.close_gap} px", 0.5,
         (170, 170, 170), 1),
        ("", 0.5, (0, 0, 0), 1),
        ("DIRECTIONS", 0.55, (235, 235, 235), 2),
    ]
    for k in ("right", "left", "toward", "away", "unclear"):
        if dirs.get(k):
            lines.append((f"  {k}: {dirs[k]}", 0.55,
                          (200, 200, 200), 1))
    lines.append(("", 0.5, (0, 0, 0), 1))
    lines.append(("DETECTIONS", 0.55, (235, 235, 235), 2))
    for label in ("bicycle", "person", "car", "motorcycle",
                  "bus", "truck"):
        if tracker.detections.get(label):
            lines.append((f"  {label}: "
                          f"{tracker.detections[label]}", 0.52,
                          LABEL_COLOURS[label], 1))
    y = 36
    for text, scale, colour, thick in lines:
        if text:
            cv2.putText(img, text, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                        thick)
        y += 30
    if tracker.events:
        y = max(y + 6, h - 98)
        for et, text in tracker.events[-3:]:
            cv2.putText(img, f"{et:5.1f}s {text}"[:36], (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (175, 175, 175), 1)
            y += 24
    return img


def draw_canvas(frame, tracker, t, mode_label):
    shown = overlay(frame, tracker, t)
    video = cv2.resize(shown, (VIDEO_W, VIDEO_H))
    canvas = np.zeros((CANVAS_H, WORK_W, 3), dtype=np.uint8)
    canvas[0:VIDEO_H, 0:VIDEO_W] = video
    canvas[VIDEO_H:CANVAS_H, 0:VIDEO_W] = draw_strip(tracker)
    canvas[0:CANVAS_H, VIDEO_W:WORK_W] = draw_panel(
        tracker, t, mode_label)
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Bike-lane safety monitor -- cyclist counts, "
                    "encroachment alerts, close-pass flags.")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' "
                         "(default: pick = file-picker dialog)")
    ap.add_argument("--simulate", action="store_true",
                    help="run on the rendered street instead of a "
                         "video file (internal logic check)")
    ap.add_argument("--duration", "--max-seconds", type=float,
                    default=30.0, dest="duration",
                    help="stop after this many seconds of video "
                         "(default 30)")
    ap.add_argument("--loop", action="store_true",
                    help="loop the input video until --duration; "
                         "tracks reset at each wrap")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a display window")
    ap.add_argument("--out", default="output.mp4",
                    help="output video path (default output.mp4)")
    ap.add_argument("--model", default=None,
                    help="yolov8n.onnx path (default: next to script)")
    ap.add_argument("--conf", type=float, default=CONF,
                    help="detection confidence threshold")
    ap.add_argument("--lane-zone", default=None,
                    help="bike-lane polygon as frame fractions "
                         "'x,y;x,y;x,y;...' (calibrate to your "
                         "camera)")
    ap.add_argument("--close-gap", type=int, default=CLOSE_GAP_PX,
                    help="close-pass pixel gap threshold "
                         "(default 60, working-frame px)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    weights = args.model or os.path.join(here, "yolov8n.onnx")
    stem = os.path.splitext(args.out)[0]
    events_path = stem + "_events.log"
    summary_path = stem + "_summary.txt"
    if args.lane_zone:
        zone = parse_zone(args.lane_zone)
    elif args.simulate:
        zone = SIM_ZONE_FRAC
    else:
        zone = LANE_ZONE_FRAC

    sim = StreetSim() if args.simulate else None
    cap = None
    total_frames = None
    if sim is None:
        cap = open_source(args.source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.duration * FPS)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    if not writer.isOpened():
        print(f"Could not open video writer for {args.out!r}")
        sys.exit(1)

    detector = None if args.simulate else YoloDetector(
        weights, conf=args.conf)
    tracker = SafetyTracker(zone, close_gap=args.close_gap)
    if not args.no_display:
        cv2.namedWindow("Bike-lane safety monitor",
                        cv2.WINDOW_NORMAL)

    frame_no = 0
    t = 0.0
    started = time.time()
    mode_label = "SIMULATION" if args.simulate else "REAL MODE"
    loop_passes = 0

    while frame_no < max_frames:
        if sim is not None:
            raw = sim.frame()
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loop_passes += 1
                    tracker.on_loop(t)
                    continue
                break
        frame = cv2.resize(raw, (WORK_W, WORK_H))

        if frame_no % DETECT_EVERY == 0:
            dets = sim_detect(frame) if sim is not None \
                else detector.detect(frame)
            tracker.update(dets, t)

        canvas = draw_canvas(frame, tracker, t, mode_label)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Bike-lane safety monitor", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
        frame_no += 1
        t = frame_no / FPS

    writer.release()
    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    summ = tracker.summary(t, frame_no, loop_passes)
    with open(events_path, "w", encoding="utf-8") as fh:
        for et, text in tracker.events:
            fh.write(f"{et:7.1f}s  {text}\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Bike-lane safety monitor\n")
        fh.write(f"mode: {mode_label}\n")
        fh.write(f"duration: {summ['duration_s']} s "
                 f"({summ['frames']} frames)\n")
        fh.write(f"detection rounds: {summ['detection_rounds']}\n")
        fh.write("detections by class:\n")
        for label in ("bicycle", "person", "car", "motorcycle",
                      "bus", "truck"):
            fh.write(f"  {label}: "
                     f"{summ['detections'].get(label, 0)}\n")
        fh.write(f"cyclist tracks: {summ['cyclist_tracks']} "
                 f"(track segments, not distinct people)\n")
        fh.write(f"peak cyclists in frame: "
                 f"{summ['peak_cyclists']}\n")
        fh.write(f"cyclist directions (tracks >= 1 s): "
                 f"{summ['directions']}\n")
        fh.write(f"vehicle tracks: {summ['vehicle_tracks']}\n")
        fh.write(f"encroachments (car/bus/truck foot in lane "
                 f">= {ENCROACH_SUSTAIN_S:.0f} s): "
                 f"{summ['encroachments']}\n")
        fh.write(f"close passes (vehicle box within "
                 f"{args.close_gap} px of a bicycle box): "
                 f"{summ['close_passes']}")
        if summ["min_close_gap"] is not None:
            fh.write(f"  (smallest flagged gap "
                     f"{summ['min_close_gap']} px)")
        fh.write("\n")
        fh.write(f"loop passes: {summ['loop_passes']} "
                 f"(tracks reset at each wrap)\n")
        fh.write("events:\n")
        for et, text in tracker.events:
            fh.write(f"  {et:7.1f}s  {text}\n")

    wall = time.time() - started
    print(f"Done: {frame_no} frames in {t:.1f} s of video "
          f"({wall:.0f} s wall time)")
    print(f"  rounds: {summ['detection_rounds']} | detections: "
          f"{summ['detections']}")
    print(f"  cyclist tracks: {summ['cyclist_tracks']} | peak: "
          f"{summ['peak_cyclists']} | directions: "
          f"{summ['directions']}")
    print(f"  encroachments: {summ['encroachments']} | "
          f"close passes: {summ['close_passes']} | "
          f"loops: {summ['loop_passes']}")
    print(f"  video: {args.out}")
    print(f"  events: {events_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
