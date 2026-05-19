import cv2
import numpy as np
import time
from collections import defaultdict
from inference import ONNXPredictor

# ─────────────────────────────────────────────
# EdgeTraj — Live Camera Prediction
# 
# What this does:
# 1. Opens webcam (or video file)
# 2. Detects moving people using background subtraction
# 3. Tracks each person across frames
# 4. Once 8 positions collected → runs ONNX model
# 5. Draws predicted future path on the frame
# 6. Shows everything live on screen
# ─────────────────────────────────────────────

CONFIG = {
    "onnx_path"     : "edgetraj.onnx",
    "source"        : 1,          # 1 = laptop webcam (was 0, which used iPhone)
    "obs_len"       : 8,          # past frames needed before predicting
    "pred_len"      : 12,         # future frames to predict
    "scale"         : 0.05,       # pixel to metre conversion
    "min_area"      : 500,        # minimum blob area to count as a person
    "max_tracks"    : 10,         # max people to track simultaneously
    "history_len"   : 8,          # how many past positions to keep per person
    "show_fps"      : True,
}


# ─────────────────────────────────────────────
# SIMPLE TRACKER
# Matches detected blobs to existing tracks
# using nearest-neighbour matching
# No deep learning needed — pure geometry
# ─────────────────────────────────────────────
class SimpleTracker:
    def __init__(self, max_tracks=10, history_len=8):
        self.tracks      = {}          # track_id → list of (x,y) positions
        self.next_id     = 0
        self.max_tracks  = max_tracks
        self.history_len = history_len
        self.missing     = {}          # track_id → frames missing

    def update(self, detections):
        # detections: list of (cx, cy) centre points of detected blobs

        if not detections:
            # Mark all tracks as missing
            for tid in list(self.tracks.keys()):
                self.missing[tid] = self.missing.get(tid, 0) + 1
                if self.missing[tid] > 15:   # remove after 15 missing frames
                    del self.tracks[tid]
                    del self.missing[tid]
            return self.tracks

        if not self.tracks:
            # No existing tracks — create one for each detection
            for cx, cy in detections[:self.max_tracks]:
                self.tracks[self.next_id] = [(cx, cy)]
                self.missing[self.next_id] = 0
                self.next_id += 1
            return self.tracks

        # Match detections to existing tracks by nearest distance
        track_ids  = list(self.tracks.keys())
        track_pts  = [self.tracks[tid][-1] for tid in track_ids]
        used_dets  = set()

        for i, tid in enumerate(track_ids):
            tx, ty = track_pts[i]
            best_dist = float("inf")
            best_det  = None
            best_j    = -1

            for j, (cx, cy) in enumerate(detections):
                if j in used_dets:
                    continue
                dist = np.sqrt((tx - cx)**2 + (ty - cy)**2)
                if dist < best_dist and dist < 80:   # 80px max match distance
                    best_dist = dist
                    best_det  = (cx, cy)
                    best_j    = j

            if best_det is not None:
                self.tracks[tid].append(best_det)
                # Keep only last history_len positions
                self.tracks[tid] = self.tracks[tid][-self.history_len:]
                self.missing[tid] = 0
                used_dets.add(best_j)
            else:
                self.missing[tid] = self.missing.get(tid, 0) + 1
                if self.missing[tid] > 15:
                    del self.tracks[tid]
                    self.missing.pop(tid, None)

        # Create new tracks for unmatched detections
        for j, (cx, cy) in enumerate(detections):
            if j not in used_dets and len(self.tracks) < self.max_tracks:
                self.tracks[self.next_id] = [(cx, cy)]
                self.missing[self.next_id] = 0
                self.next_id += 1

        return self.tracks


# ─────────────────────────────────────────────
# DRAWING FUNCTIONS
# ─────────────────────────────────────────────
def draw_track_history(frame, positions, color=(255, 200, 0)):
    # Draw the observed past path as solid dots connected by lines
    for i in range(1, len(positions)):
        pt1 = (int(positions[i-1][0]), int(positions[i-1][1]))
        pt2 = (int(positions[i][0]),   int(positions[i][1]))
        cv2.line(frame, pt1, pt2, color, 2)
        cv2.circle(frame, pt2, 4, color, -1)


def draw_prediction(frame, last_pos, predicted_pixels, color=(0, 0, 255)):
    # Draw predicted future path as dashed red line with circles
    pts = [(int(last_pos[0]), int(last_pos[1]))] + \
          [(int(p[0]), int(p[1])) for p in predicted_pixels]

    for i in range(1, len(pts)):
        pt1 = pts[i-1]
        pt2 = pts[i]
        # Dashed line effect — draw alternating segments
        if i % 2 == 0:
            cv2.line(frame, pt1, pt2, color, 2)
        cv2.circle(frame, pt2, 3, color, -1)

    # Draw a cone/fan at the end to indicate uncertainty
    if len(pts) > 1:
        cv2.circle(frame, pts[-1], 8, color, 2)


def draw_detection_box(frame, cx, cy, label, color=(0, 255, 0)):
    # Draw bounding circle and label around detected person
    cv2.circle(frame, (int(cx), int(cy)), 20, color, 2)
    cv2.putText(frame, label,
                (int(cx) - 15, int(cy) - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_ui(frame, n_tracks, fps, latency_ms):
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(frame, "EdgeTraj — Predictive Navigation",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Stats on right side
    stats = f"Tracks: {n_tracks}  |  FPS: {fps:.1f}  |  Latency: {latency_ms:.1f}ms"
    cv2.putText(frame, stats,
                (w - 420, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Legend at bottom
    cv2.rectangle(frame, (0, h-40), (w, h), (20, 20, 20), -1)
    cv2.circle(frame,  (20, h-20), 6, (255, 200, 0), -1)
    cv2.putText(frame, "Observed path",
                (32, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    cv2.circle(frame,  (170, h-20), 6, (0, 255, 0), -1)
    cv2.putText(frame, "Detected person",
                (182, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    cv2.circle(frame,  (340, h-20), 6, (0, 0, 255), -1)
    cv2.putText(frame, "Predicted future path",
                (352, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────
def run():
    # ── Load model ────────────────────────────────────────────
    predictor = ONNXPredictor(CONFIG["onnx_path"])
    tracker   = SimpleTracker(CONFIG["max_tracks"], CONFIG["history_len"])

    # ── Background subtractor for motion detection ────────────
    # MOG2 = Mixture of Gaussians — learns what is background
    # and highlights anything that moves as foreground
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=200,        # frames to build background model
        varThreshold=50,    # sensitivity — lower = more sensitive
        detectShadows=False
    )

    # ── Open camera or video ──────────────────────────────────
    cap = cv2.VideoCapture(CONFIG["source"])
    if not cap.isOpened():
        print(f"ERROR: Could not open source: {CONFIG['source']}")
        print("Try changing CONFIG['source'] to 0, 1, or a video file path")
        return

    print("Camera opened. Press Q to quit.")
    print("Stand in front of the camera and move around.")
    print("After 8 frames of tracking, predictions will appear.")

    fps_timer  = time.time()
    frame_count = 0
    fps = 0
    last_latency = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or camera error")
            break

        frame_count += 1

        # ── FPS calculation ───────────────────────────────────
        if frame_count % 15 == 0:
            fps = 15 / (time.time() - fps_timer)
            fps_timer = time.time()

        # ── Motion detection ──────────────────────────────────
        # Apply background subtraction to get moving regions
        fg_mask = bg_subtractor.apply(frame)

        # Clean up noise with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        # Find contours = outlines of moving blobs
        cnts = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = cnts[0] if len(cnts) == 2 else cnts[1]

        # Filter small contours, keep large ones (= people)
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < CONFIG["min_area"]:
                continue
            # Get centre of the blob
            M  = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            detections.append((cx, cy))

        # ── Update tracker ────────────────────────────────────
        tracks = tracker.update(detections)

        # ── For each track: draw history + run prediction ─────
        for tid, positions in tracks.items():
            if len(positions) < 2:
                continue

            # Draw observed past path (yellow/orange)
            draw_track_history(frame, positions, color=(255, 200, 0))

            # Draw detection circle at current position
            cx, cy = positions[-1]
            draw_detection_box(frame, cx, cy,
                               f"P{tid}", color=(0, 255, 0))

            # Only predict if we have enough history (8 frames)
            if len(positions) >= CONFIG["obs_len"]:
                t0 = time.perf_counter()

                # Convert pixel positions to metres for the model
                scale = CONFIG["scale"]
                obs_metres = np.array(
                    [[p[0] * scale, p[1] * scale] for p in positions[-CONFIG["obs_len"]:]]
                , dtype=np.float32)

                # Run ONNX inference
                pred_metres = predictor.predict(obs_metres)  # (12, 2) in metres

                last_latency = (time.perf_counter() - t0) * 1000

                # Convert predictions back to pixels for drawing
                pred_pixels = [(p[0] / scale, p[1] / scale) for p in pred_metres]

                # Draw predicted future path (red dashed)
                draw_prediction(frame, positions[-1], pred_pixels,
                                color=(0, 0, 255))

        # ── Draw UI overlay ───────────────────────────────────
        draw_ui(frame, len(tracks), fps, last_latency)

        # ── Show frame ────────────────────────────────────────
        cv2.imshow("EdgeTraj — Predictive Navigation", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    run()
