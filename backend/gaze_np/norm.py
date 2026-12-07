import numpy as np

FOCAL_NORM = 960.0
DISTANCE_NORM = 600.0
ROI_SIZE = 224

FACE_MODEL_ROWS = [20, 23, 26, 29, 15, 19]
LANDMARK_IDX = [36, 39, 42, 45, 31, 35]

_CV_TO_FLAME = np.diag([1.0, -1.0, -1.0])


def dummy_camera(w, h):
    f = 4.0 * w
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], np.float64)


def estimate_head_pose(landmarks6, face_pts6, K):
    import cv2
    lm = np.asarray(landmarks6, np.float64).reshape(-1, 1, 2)
    fp = np.asarray(face_pts6, np.float64).reshape(-1, 1, 3)
    dist = np.zeros((4, 1))
    ok, rvec, tvec = cv2.solvePnP(fp, lm, K, dist, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(fp, lm, K, dist, rvec, tvec, True)
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def face_center(R_head, t, face_pts6):
    Fc = R_head @ np.asarray(face_pts6, np.float64).T + t.reshape(3, 1)
    eye = Fc[:, 0:4].mean(axis=1)
    nose = Fc[:, 4:6].mean(axis=1)
    return 0.5 * (eye + nose)


def normalization_rotation(center, R_head):
    forward = np.asarray(center, np.float64) / np.linalg.norm(center)
    down = np.cross(forward, R_head[:, 0])
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    right /= np.linalg.norm(right)
    return np.stack([right, down, forward])


def normalize_face(img, K, R_head, center, focal_norm=FOCAL_NORM,
                   distance_norm=DISTANCE_NORM, roi=ROI_SIZE):
    import cv2
    R = normalization_rotation(center, R_head)
    S = np.diag([1.0, 1.0, distance_norm / np.linalg.norm(center)])
    K_norm = np.array([[focal_norm, 0, roi / 2.0], [0, focal_norm, roi / 2.0], [0, 0, 1.0]])
    W = K_norm @ S @ R @ np.linalg.inv(K)
    return cv2.warpPerspective(img, W, (roi, roi)), R


def pitchyaw_to_vector(py):
    p, y = float(py[0]), float(py[1])
    return np.array([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)])


def gaze_in_camera(pred_pitchyaw, R_n):
    g_norm = -pitchyaw_to_vector(pred_pitchyaw)
    g = R_n.T @ g_norm
    return g / np.linalg.norm(g)


def gaze_relative_to_head(g_cam_cv, R_head_flame):
    g = R_head_flame.T @ (_CV_TO_FLAME @ np.asarray(g_cam_cv, np.float64))
    return g / np.linalg.norm(g)


def gaze_angles(g_head):
    gx, gy, gz = g_head
    return float(np.arcsin(np.clip(gy, -1.0, 1.0))), float(np.arctan2(gx, gz))


def eyeball_axis_angle(g_head):
    import cv2
    phi, theta = gaze_angles(g_head)
    a = -phi
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
    return cv2.Rodrigues(Ry @ Rx)[0].reshape(3)
