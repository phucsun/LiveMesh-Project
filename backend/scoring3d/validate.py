import json

import numpy as np

from .flame_np import FlameNumpy
from .regions import REGION_NAMES, build_regions
from .scoring import _savgol, build_clip

DEFAULT_BINS = (10.0, 25.0)
DEFAULT_SPEED_BINS = (0.5, 1.5)


def motion_curves_3d(clip):
    V = clip.verts
    T = V.shape[0]
    out = {r: np.zeros(T, dtype=np.float32) for r in REGION_NAMES}
    if T < 2:
        return out

    step = np.linalg.norm(V[1:] - V[:-1], axis=2) / clip.iod
    for r in REGION_NAMES:
        idx = clip.regions[r]
        if idx.size:
            out[r][1:] = step[:, idx].mean(axis=1)
    return out


def head_angles(clip, reference="median"):
    R = clip.head_rot
    T = R.shape[0]
    if T == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)

    if reference == "median":
        M = np.median(R, axis=0)
        U, _, Vt = np.linalg.svd(M)
        R_ref = U @ Vt
        if np.linalg.det(R_ref) < 0:
            U[:, -1] *= -1
            R_ref = U @ Vt
    else:
        R_ref = np.eye(3, dtype=np.float32)

    def _geo(Ra, Rb):
        M = Ra @ Rb.T
        c = (np.trace(M) - 1.0) * 0.5
        return float(np.degrees(np.arccos(min(1.0, max(-1.0, c)))))

    ang = np.array([_geo(R[t], R_ref) for t in range(T)], dtype=np.float32)

    spd = np.zeros(T, dtype=np.float32)
    if T > 1:
        spd[1:] = np.array([_geo(R[t], R[t - 1]) for t in range(1, T)], dtype=np.float32)
    return ang, spd


def _rank(x):
    x = np.asarray(x, dtype=np.float64)
    order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def _pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    da, db = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
    if da < 1e-12 or db < 1e-12:
        return float("nan")
    return float((a * b).sum() / (da * db))


def spearman(a, b):
    return _pearson(_rank(a), _rank(b))


def partial_spearman(a, b, c):
    ra, rb, rc = _rank(a), _rank(b), _rank(c)
    rab, rac, rbc = _pearson(ra, rb), _pearson(ra, rc), _pearson(rb, rc)
    if any(np.isnan(v) for v in (rab, rac, rbc)):
        return float("nan")
    den = np.sqrt(max(1e-12, (1 - rac ** 2) * (1 - rbc ** 2)))
    return float((rab - rac * rbc) / den)


def align_by_time(curves_2d, curves_3d, fps_2d, fps_3d, n2, n3):
    warn = None
    if fps_2d <= 0 or fps_3d <= 0:
        n = min(n2, n3)
        warn = "Thiếu fps ở một phía → đành ghép theo chỉ số frame."
        return ({k: np.asarray(v[:n], np.float32) for k, v in curves_2d.items()},
                {k: np.asarray(v[:n], np.float32) for k, v in curves_3d.items()},
                n, warn)

    dur = min((n2 - 1) / fps_2d, (n3 - 1) / fps_3d)
    n = int(np.floor(dur * fps_3d)) + 1
    n = max(2, min(n, n3))

    idx3 = np.arange(n)
    idx2 = np.clip(np.round(idx3 * fps_2d / fps_3d).astype(int), 0, n2 - 1)

    ratio = fps_2d / fps_3d
    if ratio > 1.05:
        warn = (f"Phía 3D bị lấy mẫu thưa (~mỗi {ratio:.1f} frame): 2D {n2}f @ "
                f"{fps_2d:.1f}fps, 3D {n3}f @ {fps_3d:.1f}fps. Đã căn theo thời "
                f"gian nên không sai lệch, nhưng độ phân giải thời gian giảm — "
                f"chạy lại run_deca_codes với max_frames=0 để có kết quả tốt nhất.")

    return ({k: np.asarray(v, np.float32)[idx2] for k, v in curves_2d.items()},
            {k: np.asarray(v, np.float32)[idx3] for k, v in curves_3d.items()},
            n, warn)


def correlate(curves_2d, curves_3d, angles, ang_speed, bins=DEFAULT_BINS,
              speed_bins=DEFAULT_SPEED_BINS, smooth_win=5, min_frames=30):
    names = [r for r in REGION_NAMES if r in curves_2d and r in curves_3d]

    sm = {}
    for r in names:
        a = curves_2d[r].reshape(-1, 1)
        b = curves_3d[r].reshape(-1, 1)
        sm[r] = (_savgol(a, smooth_win).ravel(), _savgol(b, smooth_win).ravel())

    lo, hi = bins
    slo, shi = speed_bins
    strata = {
        "clean": (angles < lo) & (ang_speed < slo),
        f"theta<{lo:.0f}": angles < lo,
        f"{lo:.0f}<=theta<{hi:.0f}": (angles >= lo) & (angles < hi),
        f"theta>={hi:.0f}": angles >= hi,
        f"omega<{slo:g}": ang_speed < slo,
        f"{slo:g}<=omega<{shi:g}": (ang_speed >= slo) & (ang_speed < shi),
        f"omega>={shi:g}": ang_speed >= shi,
        "all": np.ones_like(angles, dtype=bool),
    }
    valid = np.ones_like(angles, dtype=bool)
    valid[0] = False

    out = {}
    for sname, mask in strata.items():
        m = mask & valid
        n = int(m.sum())
        entry = {"n_frames": n}
        if n < min_frames:
            entry["note"] = f"quá ít frame ({n} < {min_frames}) — bỏ qua"
            out[sname] = entry
            continue

        per_region, pooled_2d, pooled_3d = {}, [], []
        for r in names:
            f2, f3 = sm[r][0][m], sm[r][1][m]
            per_region[r] = {
                "spearman": round(spearman(f2, f3), 4),
                "pearson": round(_pearson(f2, f3), 4),
                "mean_2d": round(float(f2.mean()), 5),
                "mean_3d": round(float(f3.mean()), 6),
            }
            pooled_2d.append(f2)
            pooled_3d.append(f3)

        entry["per_region"] = per_region
        entry["pooled_spearman"] = round(
            spearman(np.concatenate(pooled_2d), np.concatenate(pooled_3d)), 4
        )
        entry["mean_head_angle_deg"] = round(float(angles[m].mean()), 2)
        entry["mean_head_speed_deg"] = round(float(ang_speed[m].mean()), 3)
        out[sname] = entry

    m = valid
    partial = {}
    for r in names:
        partial[r] = round(partial_spearman(sm[r][0][m], sm[r][1][m], ang_speed[m]), 4)
    out["partial_controlling_head_speed"] = partial

    return out


def contamination_curve(curves_2d, curves_3d, angles, n_bins=6, axis_name="angle"):
    names = [r for r in REGION_NAMES if r in curves_2d and r in curves_3d]
    valid = np.ones_like(angles, dtype=bool)
    valid[0] = False

    amax = float(angles[valid].max()) if valid.any() else 1.0
    edges = np.linspace(0.0, max(amax, 1e-6), n_bins + 1)

    rows = []
    for i in range(n_bins):
        m = valid & (angles >= edges[i]) & (
            angles < edges[i + 1] if i < n_bins - 1 else angles <= edges[i + 1]
        )
        if m.sum() < 5:
            continue
        row = {
            "axis": axis_name,
            "lo": round(float(edges[i]), 3),
            "hi": round(float(edges[i + 1]), 3),
            "n_frames": int(m.sum()),
        }
        for r in names:
            g2, g3 = curves_2d[r], curves_3d[r]
            n2 = float(g2[valid].mean()) or 1.0
            n3 = float(g3[valid].mean()) or 1.0
            row[f"{r}_2d"] = round(float(g2[m].mean()) / n2, 4)
            row[f"{r}_3d"] = round(float(g3[m].mean()) / n3, 4)
        rows.append(row)
    return rows


def validate_2d_vs_3d(flame_npz_path, codes, flow_payload, bins=DEFAULT_BINS):
    if not codes or not flow_payload:
        return {"error": "thiếu DECA codes hoặc đường cong flow 2D"}

    curves_2d_raw = flow_payload.get("region_flow") or {}
    if not curves_2d_raw:
        return {"error": "flow_payload không có region_flow"}

    flame = FlameNumpy(flame_npz_path)
    regions = build_regions(flame)
    clip = build_clip(flame, regions, codes, label="validate", smooth_sec=0.0)

    curves_3d = motion_curves_3d(clip)
    angles, ang_speed = head_angles(clip)

    n2 = int(flow_payload.get("n_frames") or len(next(iter(curves_2d_raw.values()))))
    fps_2d = float(flow_payload.get("fps") or 0.0)
    c2, c3, n, warn = align_by_time(
        curves_2d_raw, curves_3d, fps_2d, clip.fps, n2, clip.n_frames
    )
    angles, ang_speed = angles[:n], ang_speed[:n]

    result = {
        "n_frames": n,
        "fps_2d": flow_payload.get("fps"),
        "fps_3d": clip.fps,
        "head_angle_deg": {
            "mean": round(float(angles[1:].mean()), 2) if n > 1 else 0.0,
            "p90": round(float(np.percentile(angles[1:], 90)), 2) if n > 1 else 0.0,
            "max": round(float(angles[1:].max()), 2) if n > 1 else 0.0,
        },
        "head_speed_deg_per_frame": {
            "mean": round(float(ang_speed[1:].mean()), 3) if n > 1 else 0.0,
            "p90": round(float(np.percentile(ang_speed[1:], 90)), 3) if n > 1 else 0.0,
            "max": round(float(ang_speed[1:].max()), 3) if n > 1 else 0.0,
        },
        "correlation": correlate(c2, c3, angles, ang_speed, bins=bins),
        "contamination_by_angle": contamination_curve(c2, c3, angles, axis_name="angle"),
        "contamination_by_speed": contamination_curve(c2, c3, ang_speed, axis_name="speed"),
        "note": {
            "measure_2d": "độ lớn Farneback trung bình trong DẢI NGANG của khung mặt",
            "measure_3d": "tốc độ đỉnh 3D trung bình trong VÙNG GIẢI PHẪU, đã khử xoay đầu",
            "regions_differ": "Hai hệ phân vùng không trùng nhau — dải ngang 'cheek' 2D "
                              "gồm cả mũi và một phần miệng. Phải nêu rõ khi báo cáo.",
            "statistic": "Spearman (tương quan hạng): hai phía khác đơn vị và quan hệ "
                         "không tuyến tính do phối cảnh, nên chỉ so thứ tự.",
        },
    }
    if warn:
        result["warning"] = warn

    clean = result["correlation"].get("clean", {})
    if "pooled_spearman" in clean:
        result["headline"] = {
            "stratum": f"clean (theta<{bins[0]:.0f}° và omega<{DEFAULT_SPEED_BINS[0]:g}°/frame)",
            "pooled_spearman": clean["pooled_spearman"],
            "per_region": {r: v["spearman"] for r, v in clean.get("per_region", {}).items()},
            "n_frames": clean["n_frames"],
            "reading": "Tương quan ở khúc đầu vừa hướng thẳng vừa đứng yên — nơi "
                       "optical flow 2D vốn đáng tin. Đây là con số chứng minh chỉ "
                       "số 3D đo đúng chuyển động mặt có thật, không phải nhiễu số học.",
            "caveat": "Chỉ chứng minh hai phép đo ĐỒNG THUẬN, không chứng minh bốn "
                      "trục chấm điểm khớp với đánh giá của giảng viên — đó là mệnh "
                      "đề khác, cần dữ liệu người chấm tay.",
        }
    return result


def _main(argv):
    if len(argv) < 4:
        print("Dùng: python -m scoring3d.validate <flame.npz> <codes.json> <flow.json>")
        print("  codes.json : codes của HỌC SINH  ← GET /codes/{job_id} → .student")
        print("  flow.json  : run_emotion_detection(..., return_flow=True) cùng video")
        return 1
    codes = json.load(open(argv[2]))
    codes = codes.get("student", codes)
    flow = json.load(open(argv[3]))
    print(json.dumps(validate_2d_vs_3d(argv[1], codes, flow),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
