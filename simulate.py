import cv2
import numpy as np
import time
from inference import ONNXPredictor

CONFIG = {
    "onnx_path" : "edgetraj.onnx",
    "width"     : 500,
    "height"    : 500,
    "n_peds"    : 6,
    "obs_len"   : 8,
    "pred_len"  : 12,
    "fps"       : 30,
    "scale"     : 0.05,
}

W = CONFIG["width"]
H = CONFIG["height"]


class Pedestrian:
    def __init__(self, x, y, color):
        self.x       = float(x)
        self.y       = float(y)
        self.color   = color
        self.vx      = np.random.uniform(-3, 3)
        self.vy      = np.random.uniform(-3, 3)
        self.history = []
        self.counter = 0

    def update(self):
        self.counter += 1
        if self.counter > np.random.randint(20, 60):
            self.vx = np.clip(self.vx + np.random.uniform(-1, 1), -4, 4)
            self.vy = np.clip(self.vy + np.random.uniform(-1, 1), -4, 4)
            self.counter = 0

        self.x += self.vx
        self.y += self.vy

        if self.x < 20 or self.x > W - 20: self.vx *= -1
        if self.y < 60 or self.y > H - 20: self.vy *= -1

        self.x = np.clip(self.x, 20, W - 20)
        self.y = np.clip(self.y, 60, H - 20)

        self.history.append((self.x, self.y))
        if len(self.history) > CONFIG["obs_len"]:
            self.history = self.history[-CONFIG["obs_len"]:]

    def draw(self, frame):
        for i in range(1, len(self.history)):
            pt1 = (int(self.history[i-1][0]), int(self.history[i-1][1]))
            pt2 = (int(self.history[i][0]),   int(self.history[i][1]))
            cv2.line(frame, pt1, pt2, self.color, 1)
        cv2.circle(frame, (int(self.x), int(self.y)), 10, self.color, -1)
        cv2.circle(frame, (int(self.x), int(self.y)), 10, (255, 255, 255), 1)


class Robot:
    def __init__(self, x, y, goal_x, goal_y):
        self.x          = float(x)
        self.y          = float(y)
        self.goal_x     = float(goal_x)
        self.goal_y     = float(goal_y)
        self.speed      = 2.5
        self.collisions = 0
        self.path       = []

    def move(self, avoid_pts=[]):
        dx = self.goal_x - self.x
        dy = self.goal_y - self.y
        dist = np.sqrt(dx**2 + dy**2)

        if dist < 10:
            self.x = W // 2
            self.y = H - 50
            return

        dx /= dist
        dy /= dist

        for ax, ay in avoid_pts:
            adx = self.x - ax
            ady = self.y - ay
            adist = np.sqrt(adx**2 + ady**2) + 1e-6
            if adist < 80:
                strength = (80 - adist) / 80 * 3
                dx += (adx / adist) * strength
                dy += (ady / adist) * strength

        mag = np.sqrt(dx**2 + dy**2) + 1e-6
        self.x += (dx / mag) * self.speed
        self.y += (dy / mag) * self.speed

        self.path.append((self.x, self.y))
        if len(self.path) > 30:
            self.path = self.path[-30:]

    def check_collision(self, pedestrians):
        for ped in pedestrians:
            if np.sqrt((self.x - ped.x)**2 + (self.y - ped.y)**2) < 20:
                self.collisions += 1
                return True
        return False

    def draw(self, frame):
        for i in range(1, len(self.path)):
            cv2.line(frame,
                     (int(self.path[i-1][0]), int(self.path[i-1][1])),
                     (int(self.path[i][0]),   int(self.path[i][1])),
                     (150, 80, 200), 1)
        cx, cy = int(self.x), int(self.y)
        cv2.rectangle(frame, (cx-12, cy-12), (cx+12, cy+12), (200, 100, 255), -1)
        cv2.rectangle(frame, (cx-12, cy-12), (cx+12, cy+12), (255, 255, 255), 1)
        cv2.putText(frame, "R", (cx-5, cy+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.drawMarker(frame,
                       (int(self.goal_x), int(self.goal_y)),
                       (0, 255, 150), cv2.MARKER_STAR, 20, 2)


def get_predicted_pts(predictor, pedestrians, scale):
    pts = []
    for ped in pedestrians:
        if len(ped.history) < CONFIG["obs_len"]:
            continue
        obs = np.array([[p[0]*scale, p[1]*scale]
                        for p in ped.history[-CONFIG["obs_len"]:]], dtype=np.float32)
        pred = predictor.predict(obs)
        for p in pred:
            pts.append((p[0]/scale, p[1]/scale))
    return pts


def draw_predictions(frame, predictor, pedestrians, scale):
    for ped in pedestrians:
        if len(ped.history) < CONFIG["obs_len"]:
            continue
        obs = np.array([[p[0]*scale, p[1]*scale]
                        for p in ped.history[-CONFIG["obs_len"]:]], dtype=np.float32)
        pred = predictor.predict(obs)
        pred_px = [(p[0]/scale, p[1]/scale) for p in pred]
        pts = [ped.history[-1]] + pred_px
        for i in range(1, len(pts)):
            if i % 2 == 0:
                cv2.line(frame,
                         (int(pts[i-1][0]), int(pts[i-1][1])),
                         (int(pts[i][0]),   int(pts[i][1])),
                         (0, 80, 255), 2)
            cv2.circle(frame, (int(pts[i][0]), int(pts[i][1])), 2, (0, 80, 255), -1)


def draw_panel(canvas, x_offset, title, subtitle, color,
               robot, pedestrians, predictor, show_pred, collided):
    panel = canvas[:, x_offset:x_offset + W]
    panel[:] = (30, 30, 30)

    # Grid
    for x in range(0, W, 50):
        cv2.line(panel, (x, 55), (x, H), (45, 45, 45), 1)
    for y in range(55, H, 50):
        cv2.line(panel, (0, y), (W, y), (45, 45, 45), 1)

    # Draw pedestrians
    for ped in pedestrians:
        ped.draw(panel)

    # Draw predictions on right panel
    if show_pred:
        draw_predictions(panel, predictor, pedestrians, CONFIG["scale"])

    # Draw robot
    robot.draw(panel)

    # Title bar
    bar_color = (60, 60, 160) if not show_pred else (40, 120, 40)
    if collided:
        bar_color = (0, 0, 160)
    cv2.rectangle(panel, (0, 0), (W, 55), bar_color, -1)
    cv2.putText(panel, title,
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, subtitle,
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)

    # Collision counter
    col_color = (0, 0, 255) if robot.collisions > 0 else (0, 255, 100)
    cv2.putText(panel, f"Collisions: {robot.collisions}",
                (W - 160, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col_color, 2)

    # Legend
    cv2.circle(panel, (10, H-30), 5, (255, 200, 0), -1)
    cv2.putText(panel, "Pedestrian history",
                (20, H-26), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180,180,180), 1)
    if show_pred:
        cv2.circle(panel, (10, H-48), 5, (0, 80, 255), -1)
        cv2.putText(panel, "Predicted future path",
                    (20, H-44), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180,180,180), 1)


def run():
    predictor = ONNXPredictor(CONFIG["onnx_path"])

    colors = [(255,165,0), (0,200,255), (255,100,200), (100,255,150)]
    pedestrians = [
        Pedestrian(np.random.randint(50, W-50),
                   np.random.randint(80, H-50),
                   colors[i % len(colors)])
        for i in range(CONFIG["n_peds"])
    ]

    reactive_robot   = Robot(W//2, H-60, W//2, 80)
    predictive_robot = Robot(W//2, H-60, W//2, 80)

    canvas = np.zeros((H, W*2+4, 3), dtype=np.uint8)
    delay  = int(1000 / CONFIG["fps"])

    print("EdgeTraj Simulation")
    print("LEFT  = Reactive robot (crashes into pedestrians)")
    print("RIGHT = Predictive robot (avoids using EdgeTraj model)")
    print("Press S to save screenshot | Q to quit")

    frame_num = 0

    while True:
        frame_num += 1

        for ped in pedestrians:
            ped.update()

        # Reactive — only avoids pedestrians already nearby
        reactive_avoid = [
            (ped.x, ped.y) for ped in pedestrians
            if np.sqrt((reactive_robot.x-ped.x)**2 +
                       (reactive_robot.y-ped.y)**2) < 25
        ]
        reactive_robot.move(avoid_pts=reactive_avoid)
        reactive_collided = reactive_robot.check_collision(pedestrians)

        # Predictive — avoids predicted future positions
        predicted_pts = get_predicted_pts(predictor, pedestrians, CONFIG["scale"])
        predictive_robot.move(avoid_pts=predicted_pts)
        predictive_collided = predictive_robot.check_collision(pedestrians)

        # Draw left panel — reactive
        draw_panel(canvas, 0,
                   "Reactive Navigation",
                   "Avoids only when pedestrian is ALREADY close",
                   (60, 60, 160),
                   reactive_robot, pedestrians,
                   predictor, False, reactive_collided)

        # Divider
        canvas[:, W:W+4] = (80, 80, 80)

        # Draw right panel — predictive
        draw_panel(canvas, W+4,
                   "Predictive Navigation  [EdgeTraj]",
                   "Avoids predicted future positions of pedestrians",
                   (40, 120, 40),
                   predictive_robot, pedestrians,
                   predictor, True, predictive_collided)

        # Frame number
        cv2.putText(canvas, f"Frame {frame_num}",
                    (W-60, H-5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (80,80,80), 1)

        cv2.imshow("EdgeTraj — Reactive vs Predictive Navigation", canvas)

        key = cv2.waitKey(delay) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            fname = f"edgetraj_screenshot_{frame_num}.png"
            cv2.imwrite(fname, canvas)
            print(f"Screenshot saved: {fname}")

    cv2.destroyAllWindows()
    print(f"\nResults:")
    print(f"  Reactive robot   collisions: {reactive_robot.collisions}")
    print(f"  Predictive robot collisions: {predictive_robot.collisions}")


if __name__ == "__main__":
    run()
