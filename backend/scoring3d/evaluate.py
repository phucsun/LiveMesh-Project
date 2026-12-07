import json

import numpy as np

from .flame_np import FlameNumpy
from .regions import REGION_NAMES, build_regions, region_summary
from .scoring import build_clip, score_segment_pair

MAX_TIME_DELTA = 3.0


def match_segments(teacher_segs, student_segs, max_delta=MAX_TIME_DELTA):
    matched, unmatched_teacher, used = [], [], set()

    for ti, t_seg in enumerate(teacher_segs):
        t_apex = t_seg.get(
            "apex_sec", (t_seg.get("start_sec", 0.0) + t_seg.get("end_sec", 0.0)) / 2
        )
        best, best_score = None, float("inf")
        for j, s_seg in enumerate(student_segs):
            if j in used:
                continue
            s_apex = s_seg.get(
                "apex_sec", (s_seg.get("start_sec", 0.0) + s_seg.get("end_sec", 0.0)) / 2
            )
            dt = abs(s_apex - t_apex)
            if dt > max_delta:
                continue
            same = t_seg.get("emotion") == s_seg.get("emotion")
            score = dt - (1.0 if same else 0.0)
            if score < best_score:
                best_score, best = score, (j, s_seg, dt, same)
        if best is None:
            unmatched_teacher.append(ti)
        else:
            j, s_seg, dt, same = best
            used.add(j)
            matched.append({"t_idx": ti, "s_idx": j, "dt": dt, "same_emotion": same})

    unmatched_student = [j for j in range(len(student_segs)) if j not in used]
    return matched, unmatched_teacher, unmatched_student


def score_performance_3d(
    flame_npz_path,
    teacher_codes,
    student_codes,
    teacher_segs,
    student_segs,
    use_3d_apex=True,
):
    if not teacher_codes or not student_codes:
        return {"error": "thiếu DECA codes của giảng viên hoặc học sinh"}
    if not teacher_segs or not student_segs:
        return {"error": "thiếu đoạn cảm xúc của giảng viên hoặc học sinh"}

    flame = FlameNumpy(flame_npz_path)
    regions = build_regions(flame)
    print(f"[3D] Vùng: {region_summary(regions, flame.n_verts)}")

    t_clip = build_clip(flame, regions, teacher_codes, label="teacher")
    s_clip = build_clip(flame, regions, student_codes, label="student")
    print(f"[3D] Giảng viên {t_clip.n_frames}f @ {t_clip.fps:.1f}fps | "
          f"Học sinh {s_clip.n_frames}f @ {s_clip.fps:.1f}fps")

    matched, unmatched_t, unmatched_s = match_segments(teacher_segs, student_segs)

    segments, per_axis = [], {k: [] for k in
                              ("direction", "intensity", "dynamics", "head_pose", "overall_3d")}

    for m in matched:
        t_seg = teacher_segs[m["t_idx"]]
        s_seg = student_segs[m["s_idx"]]
        try:
            res = score_segment_pair(t_clip, s_clip, t_seg, s_seg, regions,
                                     use_3d_apex=use_3d_apex)
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {e}"}

        entry = {
            "teacher_emotion": t_seg.get("emotion"),
            "student_emotion": s_seg.get("emotion"),
            "emotion_match": bool(m["same_emotion"]),
            "time_delta_sec": round(m["dt"], 2),
            "teacher_window_sec": [t_seg.get("start_sec"), t_seg.get("end_sec")],
            "student_window_sec": [s_seg.get("start_sec"), s_seg.get("end_sec")],
        }
        entry.update(res)
        segments.append(entry)

        if "scores" in res:
            for k in per_axis:
                per_axis[k].append(res["scores"][k])

    n_t = len(teacher_segs)
    n_scored = len(per_axis["overall_3d"])
    coverage = (len(matched) / n_t) if n_t else 0.0

    summary = {
        "n_teacher_segments": n_t,
        "n_student_segments": len(student_segs),
        "n_matched": len(matched),
        "n_scored": n_scored,
        "n_unmatched_teacher": len(unmatched_t),
        "n_unmatched_student": len(unmatched_s),
        "coverage": round(coverage, 3),
    }
    for k, vals in per_axis.items():
        summary[f"avg_{k}"] = round(float(np.mean(vals)), 4) if vals else 0.0

    summary["final_score"] = round(summary["avg_overall_3d"] * coverage, 4)

    return {
        "summary": summary,
        "segments": segments,
        "region_names": list(REGION_NAMES),
        "method": {
            "baseline": "apex − onset của chính đoạn (khử thiên lệch hằng số)",
            "head_pose": "khử khỏi mesh, chấm riêng ở trục 4",
            "normalisation": "chia cho khoảng cách hai khoé mắt",
            "combination": "nhân: direction × trung bình(intensity, dynamics, head_pose)",
            "weights": "đều — chưa có dữ liệu giảng viên chấm tay để học trọng số",
        },
    }


def _main(argv):
    if len(argv) < 4:
        print(__doc__)
        print("Dùng: python -m scoring3d.evaluate <flame.npz> <codes.json> <emotions.json>")
        print("  codes.json    : {teacher: {...}, student: {...}}  ← GET /codes/{job_id}")
        print("  emotions.json : {teacher: [...], student: [...]}  ← đoạn cảm xúc MA3D")
        return 1

    npz_path, codes_path, emo_path = argv[1], argv[2], argv[3]
    codes = json.load(open(codes_path))
    emo = json.load(open(emo_path))

    out = score_performance_3d(
        npz_path,
        codes.get("teacher", {}),
        codes.get("student", {}),
        emo.get("teacher", []),
        emo.get("student", []),
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
