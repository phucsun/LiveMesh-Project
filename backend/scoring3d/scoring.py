import numpy as np

from .flame_np import rodrigues
from .regions import REGION_NAMES

_CURVE_LEN = 32
_DTW_BAND = 4
_POSE_TOL_RAD = np.pi / 4


def _savgol(x, win, poly=2):
    n = x.shape[0]
    win = min(win, n if n % 2 == 1 else n - 1)
    if win < poly + 2:
        return x
    try:
        from scipy.signal import savgol_filter
        return savgol_filter(x, window_length=win, polyorder=poly, axis=0)
    except Exception:
        k = np.ones(win, dtype=np.float32) / win
        pad = win // 2
        xp = np.pad(x, ((pad, pad),) + ((0, 0),) * (x.ndim - 1), mode="edge")
        flat = xp.reshape(xp.shape[0], -1)
        res = np.empty((n, flat.shape[1]), dtype=np.float32)
        for c in range(flat.shape[1]):
            res[:, c] = np.convolve(flat[:, c], k, mode="valid")[:n]
        return res.reshape(x.shape).astype(np.float32)


def _resample(x, length=_CURVE_LEN):
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if n == 0:
        return np.zeros(length, np.float32)
    if n == 1:
        return np.full(length, float(x[0]), np.float32)
    return np.interp(
        np.linspace(0.0, 1.0, length), np.linspace(0.0, 1.0, n), x
    ).astype(np.float32)


def _resample_idx(n, length=_CURVE_LEN):
    if n <= 1:
        return np.zeros(length, dtype=np.int64)
    return np.clip(np.round(np.linspace(0, n - 1, length)).astype(np.int64), 0, n - 1)


def _dtw_mean_dev(a, b, band=_DTW_BAND):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    n, m = a.shape[0], b.shape[0]
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - band) if band else 1
        hi = min(m, i + band) if band else m
        for j in range(lo, hi + 1):
            cost = abs(float(a[i - 1]) - float(b[j - 1]))
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    total = float(D[n, m])
    if not np.isfinite(total):
        return 1.0
    return total / float(n + m)


def so3_log(R):
    R = np.asarray(R, dtype=np.float64)
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    th = np.arccos(cos)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                  R[..., 1, 0] - R[..., 0, 1]], axis=-1)
    s = np.sin(th)
    k = np.where(s > 1e-8, th / (2.0 * np.maximum(s, 1e-8)), 0.5)
    return (w * k[..., None]).astype(np.float32)


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def sec_to_idx(sec, fps, n_frames):
    i = int(round(float(sec) * float(fps)))
    return int(min(max(i, 0), max(n_frames - 1, 0)))


class Clip:

    def __init__(self, verts, head_rot, fps, iod, regions, label=""):
        self.verts = verts
        self.head_rot = head_rot
        self.fps = float(fps)
        self.iod = float(iod)
        self.regions = regions
        self.label = label

    @property
    def n_frames(self):
        return self.verts.shape[0]

    def idx(self, sec):
        return sec_to_idx(sec, self.fps, self.n_frames)

    def displacement(self, i_from, i_to):
        return (self.verts[i_to] - self.verts[i_from]) / self.iod

    def region_intensity(self, i_from, i_to):
        d = self.displacement(i_from, i_to)
        mag = np.linalg.norm(d, axis=1)
        return {r: float(mag[idx].mean()) if idx.size else 0.0
                for r, idx in self.regions.items()}

    def intensity_curve(self, i_from, i_lo, i_hi, weights):
        out = []
        for t in range(i_lo, i_hi + 1):
            a = self.region_intensity(i_from, t)
            out.append(sum(weights.get(r, 0.0) * a[r] for r in a))
        return np.asarray(out, dtype=np.float32)


def build_clip(flame, regions, codes, label="", smooth_sec=0.2):
    exp = np.asarray(codes["exp"], dtype=np.float32)
    pose = np.asarray(codes["pose"], dtype=np.float32)
    shape = np.asarray(codes["shape"], dtype=np.float32)
    fps = float(codes.get("fps", 25.0))

    if exp.ndim != 2 or pose.ndim != 2 or exp.shape[0] == 0:
        raise ValueError(f"codes của '{label}' rỗng hoặc sai chiều")

    win = int(round(smooth_sec * fps))
    if win % 2 == 0:
        win += 1
    head_rot = rodrigues(pose[:, 0:3])
    if win >= 5:
        exp = _savgol(exp, win)
        pose = np.concatenate([pose[:, 0:3], _savgol(pose[:, 3:6], win)], axis=1)
        r_ref = rodrigues(pose[:, 0:3].mean(axis=0))
        local = so3_log(np.einsum("ji,njk->nik", r_ref, head_rot))
        head_rot = np.einsum("ij,njk->nik", r_ref, rodrigues(_savgol(local, win)))

    verts = flame.decode(shape, exp, pose, zero_global=True)
    iod = flame.interocular(flame.neutral(shape))
    return Clip(verts, head_rot, fps, iod, regions, label=label)


def refine_apex_3d(clip, i_onset, i_offset, weights, conf=None):
    if i_offset <= i_onset:
        return i_onset

    amp = clip.intensity_curve(i_onset, i_onset, i_offset, weights)
    amax = float(amp.max())
    amp_n = amp / amax if amax > 1e-9 else np.zeros_like(amp)

    speed = np.zeros_like(amp)
    if amp.shape[0] > 2:
        speed[1:-1] = np.abs(amp[2:] - amp[:-2]) * 0.5
        speed[0], speed[-1] = speed[1], speed[-2]
    smax = float(speed.max())
    speed_n = speed / smax if smax > 1e-9 else np.zeros_like(speed)

    score = (amp_n ** 0.6) * ((1.0 - speed_n) ** 0.4)
    if conf is not None and len(conf) == len(score):
        score = score * (np.asarray(conf, dtype=np.float32) ** 0.5)
    return i_onset + int(score.argmax())


def axis_direction(d_teacher, d_student, regions, weights):
    per_region, total = {}, 0.0
    for r in REGION_NAMES:
        idx = regions[r]
        if idx.size == 0:
            per_region[r] = None
            continue
        a = d_teacher[idx].reshape(-1)
        b = d_student[idx].reshape(-1)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            per_region[r] = None
            continue
        cos = float(np.dot(a, b) / (na * nb))
        per_region[r] = round(cos, 4)
        total += weights.get(r, 0.0) * max(0.0, cos)
    return _clip01(total), per_region


def axis_intensity(a_teacher, a_student):
    st = sum(a_teacher.values())
    ss = sum(a_student.values())
    if st < 1e-9 or ss < 1e-9:
        return 0.0, {}, {}
    pt = {r: a_teacher[r] / st for r in REGION_NAMES}
    ps = {r: a_student[r] / ss for r in REGION_NAMES}
    tv = 0.5 * sum(abs(pt[r] - ps[r]) for r in REGION_NAMES)
    return _clip01(1.0 - tv), pt, ps


def axis_dynamics(curve_teacher, curve_student):
    def _norm(c):
        c = np.asarray(c, dtype=np.float32)
        m = float(c.max()) if c.size else 0.0
        return c / m if m > 1e-9 else np.zeros_like(c)

    a = _resample(_norm(curve_teacher))
    b = _resample(_norm(curve_student))
    return _clip01(1.0 - _dtw_mean_dev(a, b))


def axis_head_pose(rot_teacher, rot_student):
    if rot_teacher.shape[0] == 0 or rot_student.shape[0] == 0:
        return 0.0, None
    angs = []
    for Rt, Rs in zip(rot_teacher, rot_student):
        M = Rt @ Rs.T
        cos = (float(np.trace(M)) - 1.0) * 0.5
        angs.append(float(np.arccos(min(1.0, max(-1.0, cos)))))
    mean_ang = float(np.mean(angs))
    return _clip01(1.0 - mean_ang / _POSE_TOL_RAD), round(np.degrees(mean_ang), 2)


def combine_scores(direction, intensity, dynamics, pose):
    rest = (intensity + dynamics + pose) / 3.0
    return round(direction * rest, 4)


def score_segment_pair(t_clip, s_clip, t_seg, s_seg, regions, use_3d_apex=True):
    def _bounds(clip, seg):
        i0 = clip.idx(seg.get("start_sec", 0.0))
        i1 = clip.idx(seg.get("end_sec", 0.0))
        ia = clip.idx(seg.get("apex_sec", (seg.get("start_sec", 0.0) + seg.get("end_sec", 0.0)) / 2))
        if i1 <= i0:
            i1 = min(i0 + 1, clip.n_frames - 1)
        ia = int(min(max(ia, i0), i1))
        return i0, ia, i1

    t_on, t_ap, t_off = _bounds(t_clip, t_seg)
    s_on, s_ap, s_off = _bounds(s_clip, s_seg)

    if t_off <= t_on or s_off <= s_on:
        return {"error": "đoạn quá ngắn để chấm trên 3D"}

    def _weights_at(apex):
        a = t_clip.region_intensity(t_on, apex)
        tot = sum(a.values())
        if tot <= 1e-9:
            return {r: 1.0 / len(REGION_NAMES) for r in REGION_NAMES}
        return {r: a[r] / tot for r in REGION_NAMES}

    weights = _weights_at(t_ap)

    if use_3d_apex:
        t_ap = refine_apex_3d(t_clip, t_on, t_off, weights)
        s_ap = refine_apex_3d(s_clip, s_on, s_off, weights)
        weights = _weights_at(t_ap)

    d_t = t_clip.displacement(t_on, t_ap)
    d_s = s_clip.displacement(s_on, s_ap)
    a_t = t_clip.region_intensity(t_on, t_ap)
    a_s = s_clip.region_intensity(s_on, s_ap)

    direction, cos_per_region = axis_direction(d_t, d_s, regions, weights)
    intensity, prof_t, prof_s = axis_intensity(a_t, a_s)
    dynamics = axis_dynamics(
        t_clip.intensity_curve(t_on, t_on, t_off, weights),
        s_clip.intensity_curve(s_on, s_on, s_off, weights),
    )

    ti = t_on + _resample_idx(t_off - t_on + 1)
    si = s_on + _resample_idx(s_off - s_on + 1)
    rt = np.einsum("nij,jk->nik", t_clip.head_rot[ti], t_clip.head_rot[t_on].T)
    rs = np.einsum("nij,jk->nik", s_clip.head_rot[si], s_clip.head_rot[s_on].T)
    pose_score, pose_deg = axis_head_pose(rt, rs)

    overall = combine_scores(direction, intensity, dynamics, pose_score)

    return {
        "scores": {
            "direction": round(direction, 4),
            "intensity": round(intensity, 4),
            "dynamics": round(dynamics, 4),
            "head_pose": round(pose_score, 4),
            "overall_3d": overall,
        },
        "region_cosine": cos_per_region,
        "region_profile": {
            "teacher": {r: round(prof_t.get(r, 0.0), 4) for r in REGION_NAMES},
            "student": {r: round(prof_s.get(r, 0.0), 4) for r in REGION_NAMES},
        },
        "region_amplitude": {
            "teacher": {r: round(a_t[r], 5) for r in REGION_NAMES},
            "student": {r: round(a_s[r], 5) for r in REGION_NAMES},
        },
        "region_weights": {r: round(weights[r], 4) for r in REGION_NAMES},
        "apex_3d_sec": {
            "teacher": round(t_ap / t_clip.fps, 3),
            "student": round(s_ap / s_clip.fps, 3),
        },
        "apex_2d_sec": {
            "teacher": round(t_seg.get("apex_sec", 0.0), 3),
            "student": round(s_seg.get("apex_sec", 0.0), 3),
        },
        "head_pose_delta_deg": pose_deg,
        "duration_sec": {
            "teacher": round((t_off - t_on) / t_clip.fps, 3),
            "student": round((s_off - s_on) / s_clip.fps, 3),
        },
        "feedback": build_feedback(direction, intensity, dynamics, pose_score,
                                   cos_per_region, prof_t, prof_s),
    }


def build_feedback(direction, intensity, dynamics, pose, cos_per_region, prof_t, prof_s):
    msgs = []
    if direction < 0.4:
        worst = [r for r, c in cos_per_region.items() if c is not None and c < 0.3]
        msgs.append(
            "Biểu cảm khác hẳn mẫu"
            + (f" (lệch rõ ở: {', '.join(worst)})" if worst else "")
            + " — nhiều khả năng đang dùng sai nhóm cơ."
        )
    elif direction < 0.7:
        msgs.append("Đúng hướng biểu cảm nhưng chưa khớp hẳn với mẫu.")
    else:
        msgs.append("Hướng biểu cảm khớp tốt với mẫu.")

    if prof_t and prof_s:
        deltas = sorted(
            ((r, prof_s.get(r, 0.0) - prof_t.get(r, 0.0)) for r in REGION_NAMES),
            key=lambda kv: abs(kv[1]), reverse=True,
        )
        named = 0
        for r, d in deltas:
            if abs(d) < 0.05 or named >= 2:
                break
            pt, ps = prof_t.get(r, 0.0) * 100, prof_s.get(r, 0.0) * 100
            if d < 0:
                msgs.append(
                    f"Vùng '{r}' tham gia ít hơn mẫu "
                    f"({ps:.0f}% so với {pt:.0f}% tổng biểu cảm)."
                )
            else:
                msgs.append(
                    f"Vùng '{r}' chiếm phần lớn hơn so với mẫu "
                    f"({ps:.0f}% so với {pt:.0f}% tổng biểu cảm)."
                )
            named += 1

    if dynamics < 0.5:
        msgs.append("Nhịp lên/giữ/xuống lệch so với mẫu — chú ý tốc độ vào và giữ biểu cảm.")
    if pose < 0.5:
        msgs.append("Chuyển động đầu khác mẫu (độ cúi/nghiêng/quay).")
    return " ".join(msgs)
