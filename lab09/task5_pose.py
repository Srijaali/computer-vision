"""Task 5: real-time pose estimation + elbow angle.
Install:  pip install mediapipe opencv-python numpy
Uses MediaPipe's legacy mp.solutions.pose API (as in your lab handout)."""
import cv2, numpy as np
import mediapipe as mp

mp_pose, mp_draw = mp.solutions.pose, mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False,       # False = video mode (tracks between frames)
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

def angle(a, b, c):
    """Angle at joint b (degrees) formed by points a-b-c."""
    a, b, c = map(np.array, (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)                      # mirror view feels natural
    h, w = frame.shape[:2]
    res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if res.pose_landmarks:
        mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        lm = res.pose_landmarks.landmark
        P = mp_pose.PoseLandmark
        # landmarks are normalised (0..1) -> multiply by width/height for pixels
        pt = lambda j: (lm[j].x * w, lm[j].y * h)
        sh, el, wr = pt(P.LEFT_SHOULDER), pt(P.LEFT_ELBOW), pt(P.LEFT_WRIST)

        ang = angle(sh, el, wr)
        cv2.putText(frame, f"Left elbow: {ang:.0f} deg", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        print(f"L-elbow px=({el[0]:.0f},{el[1]:.0f})  angle={ang:.0f}")  # real-time coordinates

    cv2.imshow("Pose", frame)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release(); cv2.destroyAllWindows()
