import io
import json
import struct
import uuid
from pathlib import Path

import modal
from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response


app = modal.App("livemesh-pipeline")

weights_vol = modal.Volume.from_name("livemesh-weights", create_if_missing=True)
WEIGHTS_DIR = Path("/weights")

jobs     = modal.Dict.from_name("livemesh-jobs",     create_if_missing=True)
results  = modal.Dict.from_name("livemesh-results",  create_if_missing=True)
emotions    = modal.Dict.from_name("livemesh-emotions",    create_if_missing=True)
evaluations = modal.Dict.from_name("livemesh-evaluations", create_if_missing=True)
codes       = modal.Dict.from_name("livemesh-codes",       create_if_missing=True)


base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(["fastapi[standard]", "python-multipart", "numpy"])
)

downloader_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(["gdown", "huggingface_hub", "fastapi[standard]", "python-multipart"])
)

lp_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install([
        "git", "ffmpeg", "libgl1-mesa-glx",
        "libglib2.0-0", "libsm6", "libxext6",
    ])
    .pip_install(
        "torch==2.1.0+cu118",
        "torchvision==0.16.0+cu118",
        extra_index_url="https://download.pytorch.org/whl/cu118",
    )
    .pip_install([
        "numpy==1.26.4",
        "pyyaml==6.0.1",
        "opencv-python-headless==4.10.0.84",
        "scipy==1.13.1",
        "imageio==2.34.2",
        "imageio-ffmpeg==0.5.1",
        "lmdb==1.4.1",
        "tqdm==4.66.4",
        "rich==13.7.1",
        "ffmpeg-python==0.2.0",
        "onnx==1.16.1",
        "scikit-image==0.24.0",
        "albumentations==1.4.10",
        "matplotlib==3.9.0",
        "tyro==0.8.5",
        "pykalman==0.9.7",
        "pillow>=10.2.0",
        "onnxruntime-gpu==1.18.0",
        "transformers==4.38.0",
        "huggingface_hub",
        "fastapi[standard]",
        "python-multipart",
    ])
    .run_commands([
        "git clone https://github.com/KwaiVGI/LivePortrait.git /LivePortrait",
    ])
)

deca_image = (
    modal.Image.from_registry("pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel")
    .env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "UTC"})
    .run_commands([
        "rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list",
    ])
    .apt_install([
        "git", "build-essential", "ninja-build",
        "libgl1-mesa-glx", "libglib2.0-0", "libsm6", "libxext6",
    ])
    .run_commands([
        "pip install --upgrade pip 'setuptools<70' wheel",
        "git clone https://github.com/phucsun/DECAplus.git /DECAplus",
        """python3 << 'PYEOF'
f = '/DECAplus/decalib/utils/renderer.py'
c = open(f).read()
c = c.replace('c++14', 'c++17')
i = c.find('-ccbin=')
if i >= 0:
    q = c[i-1]
    start = c.rfind(',', 0, i-1)
    end = c.find(q, i) + 1
    c = c[:start] + c[end:]
open(f, 'w').write(c)
print('Done, ccbin present:', '-ccbin=' in c)
PYEOF""",
        "pip install --no-build-isolation git+https://github.com/mattloper/chumpy",
        "pip install gdown",
        "sed -i 's/LandmarksType._2D/LandmarksType.TWO_D/g' /DECAplus/decalib/datasets/detectors.py",
        """python3 << 'PYEOF'
import urllib.request, time

url = 'https://raw.githubusercontent.com/HoangViet252006/Adapted-DECA/main/data/head_template.obj'
dst = '/DECAplus/data/head_template.obj'
for attempt in range(3):
    try:
        urllib.request.urlretrieve(url, dst)
        print('Downloaded head_template.obj')
        break
    except Exception as e:
        print(f'Attempt {attempt+1} failed: {e}')
        if attempt < 2:
            time.sleep(3)
else:
    raise RuntimeError('Failed to download head_template.obj after 3 attempts')

with open('/DECAplus/data/template.mtl', 'w') as f:
    f.write('newmtl FaceTexture' + chr(10))
print('Created template.mtl')
PYEOF""",
    ])
    .pip_install([
        "setuptools<70",
        "numpy==1.26.4",
        "scipy",
        "scikit-image",
        "opencv-python-headless==4.10.0.84",
        "PyYAML",
        "face-alignment",
        "yacs",
        "kornia",
        "fvcore",
        "trimesh",
        "imageio",
        "tqdm",
        "pillow",
        "tensorflow-cpu==2.15.0",
        "fastapi",
        "python-multipart",
    ])
    .run_commands([
        "mkdir -p /root/.cache/torch/hub/checkpoints",
        *[
            f"for i in 1 2 3 4 5 6; do python3 -c \"import urllib.request; urllib.request.urlretrieve("
            f"'https://www.adrianbulat.com/downloads/python-fan/{f}', "
            f"'/root/.cache/torch/hub/checkpoints/{f}')\" && break; echo retry {f}; sleep 15; done; "
            f"test -s /root/.cache/torch/hub/checkpoints/{f}"
            for f in ("s3fd-619a316812.pth", "2DFAN4-cd938726ad.zip", "2DFAN4-11f355bf06.pth.tar")
        ],
    ])
)

video_util_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["ffmpeg"])
    .pip_install(["fastapi[standard]", "python-multipart"])
)

VIDEO_CHUNK_SECONDS = 12
VIDEO_CHUNK_PARALLELISM = 2

_MA3D_LOCAL = Path(__file__).parent / "ma3d_src"
ma3d_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(["git", "libgl1-mesa-glx", "libglib2.0-0", "libsm6", "libxext6", "ffmpeg"])
    .pip_install(
        "torch==2.1.0+cu118",
        "torchvision==0.16.0+cu118",
        extra_index_url="https://download.pytorch.org/whl/cu118",
    )
    .pip_install([
        "numpy==1.26.4",
        "opencv-python-headless==4.10.0.84",
        "Pillow>=10.2.0",
        "scipy==1.13.1",
        "einops",
        "matplotlib",
        "tqdm",
        "fastapi[standard]",
        "python-multipart",
    ])
    .add_local_dir(str(_MA3D_LOCAL), remote_path="/MA3D-Net",
                   ignore=["checkpoints/*.pth", "checkpoints/*.tar"])
)

_SCORING3D_LOCAL = Path(__file__).parent / "scoring3d"

scoring_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(["numpy", "scipy", "fastapi[standard]", "python-multipart"])
    .add_local_dir(str(_SCORING3D_LOCAL), remote_path="/pkg/scoring3d")
)

_GAZE_NP_LOCAL = Path(__file__).parent / "gaze_np"
UNIGAZE_MODEL = "unigaze_h14_joint"

gaze_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(["git", "curl", "libgl1-mesa-glx", "libglib2.0-0", "libsm6", "libxext6"])
    .pip_install(
        "torch==2.0.1", "torchvision==0.15.2",
        index_url="https://download.pytorch.org/whl/cu118",
    )
    .pip_install([
        "timm==0.3.2", "unigaze",
        "numpy==1.26.4", "opencv-python-headless==4.10.0.84",
        "face-alignment", "tensorflow-cpu==2.15.0", "huggingface_hub",
        "fastapi", "python-multipart",
    ])
    .run_commands([
        "sed -i 's/from torch._six import container_abcs/import collections.abc as container_abcs/' "
        "$(python -c 'import os, timm; print(os.path.dirname(timm.__file__))')/models/layers/helpers.py || true",
        "git clone --depth 1 https://github.com/phucsun/DECAplus.git /DECAplus",
        "mkdir -p /opt/unigaze && curl -fsSL -o /opt/unigaze/face_model.txt "
        "https://raw.githubusercontent.com/ut-vision/UniGaze/main/gazedata_preparation/face_model.txt",
        "test -s /opt/unigaze/face_model.txt && test -s /DECAplus/data/iris_weights/RFB-320.tflite",
    ])
    .add_local_dir(str(_GAZE_NP_LOCAL), remote_path="/pkg/gaze_np")
)

identity_image = (
    lp_image
    .pip_install(["insightface>=0.7.3"])
)


@app.function(
    image=downloader_image,
    volumes={WEIGHTS_DIR: weights_vol},
    timeout=60,
)
def check_weights():
    import os
    for root, dirs, files in os.walk(str(WEIGHTS_DIR)):
        level = root.replace(str(WEIGHTS_DIR), "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        for f in sorted(files):
            size_mb = os.path.getsize(os.path.join(root, f)) / 1e6
            print(f"{indent}  {f}  ({size_mb:.1f} MB)")


@app.function(
    image=downloader_image,
    volumes={WEIGHTS_DIR: weights_vol},
    timeout=900,
)
def download_weights():
    import gdown, zipfile
    from huggingface_hub import snapshot_download

    dst_deca = WEIGHTS_DIR / "deca"
    dst_deca.mkdir(parents=True, exist_ok=True)

    if not (dst_deca / "deca_model.tar").exists():
        print("Downloading deca_model.tar (434 MB)...")
        gdown.download(id="1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje", output=str(dst_deca / "deca_model.tar"))

        print("Downloading FLAME2020.zip (154 MB)...")
        gdown.download(id="1x7nArrgyalkWhVchay98ts24bwTnJVBf", output=str(dst_deca / "FLAME2020.zip"))

        print("Extracting FLAME2020.zip...")
        with zipfile.ZipFile(str(dst_deca / "FLAME2020.zip")) as z:
            z.extractall(str(dst_deca))
    else:
        print("DECA weights already in volume, skipping.")

    if not (dst_deca / "FLAME_albedo_from_BFM.npz").exists():
        print("Downloading FLAME_albedo_from_BFM.npz (1.26 GB)...")
        try:
            gdown.download(id="1poa4GTzjyArYJ7LhbQN1Gqp2U2zjwiD7", output=str(dst_deca / "FLAME_albedo_from_BFM.npz"))
            print("Albedo model downloaded.")
        except Exception as exc:
            print(f"Albedo download failed, skipping: {exc}")
            print("  Upload manually: modal volume put livemesh-weights "
                  "FLAME_albedo_from_BFM.npz deca/FLAME_albedo_from_BFM.npz")

    dst_lp = WEIGHTS_DIR / "liveportrait"
    if not dst_lp.exists():
        print("Downloading LivePortrait weights from HuggingFace (~1 GB)...")
        snapshot_download(
            repo_id="KwaiVGI/LivePortrait",
            local_dir=str(dst_lp),
            ignore_patterns=["*.git*"],
        )
    else:
        print("LivePortrait weights already in volume, skipping.")

    dst_ma3d = WEIGHTS_DIR / "ma3d"
    dst_ma3d.mkdir(parents=True, exist_ok=True)
    for fname in ["raf_MA3D.pth", "ferplus_MA3D.pth", "caers_MA3D.pth", "cheofamo_MA3D.pth"]:
        status = "✓" if (dst_ma3d / fname).exists() else "✗ MISSING"
        print(f"  MA3D weight {fname}: {status}")

    weights_vol.commit()
    print("Done. All weights saved to volume 'livemesh-weights'.")


@app.function(
    image=lp_image,
    gpu="A10G",
    timeout=300,
    volumes={WEIGHTS_DIR: weights_vol},
)
def run_liveportrait(source_bytes: bytes, driving_bytes: bytes,
                     skip_leading_frames: int = 0) -> tuple:
    import os, subprocess, tempfile, zipfile, sys, shutil
    sys.path.insert(0, "/LivePortrait")
    os.chdir("/LivePortrait")

    lp_weights_dst = Path("/LivePortrait/pretrained_weights")
    lp_vol_dir = WEIGHTS_DIR / "liveportrait"

    print(f"Volume liveportrait dir exists: {lp_vol_dir.exists()}")
    if lp_vol_dir.exists():
        top = list(lp_vol_dir.iterdir())
        print(f"Volume liveportrait contents: {[p.name for p in top]}")

    expected_pth = lp_weights_dst / "liveportrait" / "base_models" / "appearance_feature_extractor.pth"
    if not expected_pth.exists() and lp_vol_dir.exists():
        print("Copying LivePortrait weights from volume...")
        lp_weights_dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(str(lp_vol_dir), str(lp_weights_dst), dirs_exist_ok=True)
        print(f"Weights copied. Contents: {[p.name for p in lp_weights_dst.iterdir()]}")
    else:
        print(f"LivePortrait weights ready: {expected_pth.exists()}")

    drv_magic = driving_bytes[:4]
    drv_is_image = (
        drv_magic[:2] == b'\xff\xd8' or
        drv_magic[:4] == b'\x89PNG'
    )
    print(f"Driving input type: {'image' if drv_is_image else 'video'}")

    with tempfile.TemporaryDirectory() as tmp:
        src_magic = source_bytes[:4]
        is_png = src_magic[:2] == b'\x89P' or src_magic[:4] == b'\x89PNG'
        src_ext  = ".png" if is_png else ".jpg"
        src_path = os.path.join(tmp, f"source{src_ext}")
        out_dir  = os.path.join(tmp, "output")
        frm_dir  = os.path.join(tmp, "frames")
        os.makedirs(frm_dir)
        Path(src_path).write_bytes(source_bytes)

        try:
            import cv2
            img = cv2.imread(src_path, cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                side = int(round(max(h, w) * 1.3))
                top, left = (side - h) // 2, (side - w) // 2
                img = cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left,
                                         cv2.BORDER_REPLICATE)
                src_path = os.path.join(tmp, "source_padded.png")
                cv2.imwrite(src_path, img)
                print(f"Portrait padded {w}x{h} → {side}x{side} for LivePortrait")
        except Exception as exc:
            print(f"Portrait padding skipped: {exc}")

        if drv_is_image:
            drv_ext  = ".png" if drv_magic[:4] == b'\x89PNG' else ".jpg"
            drv_path = os.path.join(tmp, f"driving{drv_ext}")
            Path(drv_path).write_bytes(driving_bytes)

            r = subprocess.run(
                ["python", "inference.py",
                 "-s", src_path, "-d", drv_path, "-o", out_dir,
                 "--no-flag_pasteback",
                 "--driving_option",     "expression-friendly",
                 "--driving_multiplier", "1.0",
                 "--no-flag_normalize_lip",
                 ],
                capture_output=True, text=True, timeout=120,
            )
            if r.returncode != 0:
                raise RuntimeError(f"LivePortrait (image) failed:\n{r.stderr[-3000:]}")

            out_imgs = (
                [p for p in Path(out_dir).rglob("*.png") if "concat" not in p.name.lower()] or
                [p for p in Path(out_dir).rglob("*.jpg") if "concat" not in p.name.lower()]
            )
            if not out_imgs:
                raise RuntimeError("LivePortrait (image) produced no output image")

            frame_path = os.path.join(frm_dir, "frame_00001.jpg")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(out_imgs[0]), "-q:v", "2", frame_path],
                check=True, capture_output=True,
            )
            print(f"LivePortrait (image mode) done — 1 frame")

            preview_path = os.path.join(tmp, "lp_preview.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-loop", "1", "-i", frame_path,
                 "-t", "1", "-c:v", "libx264", "-crf", "28", "-preset", "fast",
                 "-movflags", "+faststart", preview_path],
                check=True, capture_output=True,
            )

        else:
            drv_path = os.path.join(tmp, "driving.mp4")
            Path(drv_path).write_bytes(driving_bytes)

            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", drv_path],
                capture_output=True, text=True,
            )
            try:
                drv_duration = float(probe.stdout.strip())
            except ValueError:
                drv_duration = 0.0
            max_frames = int(drv_duration * 25) if drv_duration > 0 else 9999
            print(f"Driving video duration: {drv_duration:.2f}s → max {max_frames} frames @ 25fps")

            r = subprocess.run(
                ["python", "inference.py",
                 "-s", src_path, "-d", drv_path, "-o", out_dir,
                 "--no-flag_pasteback",
                 "--driving_option",     "expression-friendly",
                 "--driving_multiplier", "1.0",
                 "--no-flag_normalize_lip",
                 ],
                capture_output=True, text=True, timeout=240,
            )
            if r.returncode != 0:
                raise RuntimeError(f"LivePortrait failed:\n{r.stderr[-3000:]}")

            videos = [v for v in Path(out_dir).glob("*.mp4") if "concat" not in v.name.lower()]
            if not videos:
                videos = list(Path(out_dir).glob("*.mp4"))
            if not videos:
                raise RuntimeError("LivePortrait produced no output video")

            subprocess.run(
                ["ffmpeg", "-i", str(videos[0]), "-q:v", "2", "-vf", "fps=25",
                 os.path.join(frm_dir, "frame_%05d.jpg")],
                check=True, capture_output=True,
            )

            all_frames = sorted(os.listdir(frm_dir))
            for f in all_frames[max_frames:]:
                os.remove(os.path.join(frm_dir, f))

            if skip_leading_frames > 0:
                kept = sorted(os.listdir(frm_dir))
                for f in kept[:skip_leading_frames]:
                    os.remove(os.path.join(frm_dir, f))
                for i, f in enumerate(sorted(os.listdir(frm_dir)), start=1):
                    os.rename(os.path.join(frm_dir, f), os.path.join(frm_dir, f"tmp_{i:05d}.jpg"))
                for f in sorted(os.listdir(frm_dir)):
                    os.rename(os.path.join(frm_dir, f), os.path.join(frm_dir, f.replace("tmp_", "frame_")))
                print(f"Dropped {skip_leading_frames} anchor frame(s)")

            n_frames = len(os.listdir(frm_dir))
            print(f"LivePortrait done — {n_frames} frames extracted (trimmed from {len(all_frames)})")

            preview_path = os.path.join(tmp, "lp_preview.mp4")
            subprocess.run(
                ["ffmpeg", "-y",
                 "-framerate", "25",
                 "-i", os.path.join(frm_dir, "frame_%05d.jpg"),
                 "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                 "-g", "25", "-keyint_min", "25", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", preview_path],
                check=True, capture_output=True,
            )

        video_bytes = Path(preview_path).read_bytes()
        print(f"LP preview video: {len(video_bytes)//1024} KB")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(os.listdir(frm_dir)):
                zf.write(os.path.join(frm_dir, f), f)
        return buf.getvalue(), video_bytes


@app.function(image=gaze_image, gpu="A10G", timeout=1200, volumes={WEIGHTS_DIR: weights_vol})
def run_gaze(frames_zip: bytes = b"", video_bytes: bytes = b"") -> str:
    import io, json, os, sys, tempfile, zipfile
    import cv2
    import numpy as np
    import torch

    sys.path.insert(0, "/pkg")
    sys.path.insert(0, "/DECAplus")
    os.environ.setdefault("HF_HOME", str(WEIGHTS_DIR / "hf"))
    from gaze_np import (FACE_MODEL_ROWS, LANDMARK_IDX, dummy_camera, estimate_head_pose,
                         face_center, gaze_in_camera, normalize_face)
    from decalib.iris.TFLiteFaceDetector import UltraLightFaceDetecion
    import face_alignment
    import unigaze

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = UltraLightFaceDetecion("/DECAplus/data/iris_weights/RFB-320.tflite", conf_threshold=0.88)
    fan = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device=device)
    model = unigaze.load(UNIGAZE_MODEL, device=device)
    model.eval()
    try:
        weights_vol.commit()
    except Exception:
        pass
    face_pts = np.loadtxt("/opt/unigaze/face_model.txt")[FACE_MODEL_ROWS]
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    out, batch = {}, []

    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
        with torch.no_grad():
            pred = model(x)["pred_gaze"].detach().cpu().numpy()
        for (name, _, Rn), py in zip(batch, pred):
            out[name] = [round(float(v), 6) for v in gaze_in_camera(py, Rn)]
        batch.clear()

    def frames(tmp):
        if video_bytes:
            vpath = os.path.join(tmp, "in.mp4")
            with open(vpath, "wb") as fh:
                fh.write(video_bytes)
            cap = cv2.VideoCapture(vpath)
            i = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                yield f"{i:06d}", img
                i += 1
            cap.release()
            return
        with zipfile.ZipFile(io.BytesIO(frames_zip)) as zf:
            zf.extractall(tmp)
        paths = sorted(os.path.join(r, f) for r, _, fs in os.walk(tmp) for f in fs
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for path in paths:
            yield os.path.splitext(os.path.basename(path))[0], cv2.imread(path)

    with tempfile.TemporaryDirectory() as tmp:
        for name, img in frames(tmp):
            out[name] = None
            if img is None:
                continue
            boxes, _ = detector.inference(img)
            if len(boxes) == 0:
                continue
            x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            lms = fan.get_landmarks(img[:, :, ::-1], detected_faces=[[x0, y0, x1, y1]])
            if not lms:
                continue
            lm = np.asarray(lms[0], np.float64)
            cx, cy = lm.mean(axis=0)
            half = max(np.ptp(lm[:, 0]), np.ptp(lm[:, 1]))
            H, W = img.shape[:2]
            a0, b0 = int(max(0, cx - half)), int(max(0, cy - half))
            a1, b1 = int(min(W, cx + half)), int(min(H, cy + half))
            crop = img[b0:b1, a0:a1]
            if crop.size == 0:
                continue
            K = dummy_camera(crop.shape[1], crop.shape[0])
            lm_c = lm - [a0, b0]
            try:
                R_head, t_head = estimate_head_pose(lm_c[LANDMARK_IDX], face_pts, K)
                centre = face_center(R_head, t_head, face_pts)
                face, Rn = normalize_face(crop, K, R_head, centre)
            except Exception:
                continue
            rgb = face[:, :, ::-1].astype(np.float32) / 255.0
            batch.append((name, ((rgb - mean) / std).transpose(2, 0, 1).copy(), Rn))
            if len(batch) >= 32:
                flush()
        flush()
    n_ok = sum(v is not None for v in out.values())
    print(f"[Gaze] UniGaze ({UNIGAZE_MODEL}) on {len(out)} frames, face found in {n_ok}")
    return json.dumps(out)


@app.function(
    image=deca_image,
    gpu="A10G",
    timeout=600,
    volumes={WEIGHTS_DIR: weights_vol},
)
def run_deca(frames_zip: bytes, source_bytes: bytes = b"", return_expcode: bool = False, return_codes: bool = False,
             gaze_json: str = ""):
    import json, os, subprocess, sys, tempfile, zipfile, shutil
    import numpy as np
    sys.path.insert(0, "/DECAplus")

    src_w = WEIGHTS_DIR / "deca"
    dst_w = Path("/DECAplus/data")
    if not (dst_w / "deca_model.tar").exists():
        print("Copying weights from volume...")
        shutil.copytree(str(src_w), str(dst_w), dirs_exist_ok=True)
    albedo_dst = dst_w / "FLAME_albedo_from_BFM.npz"
    albedo_src = src_w / "FLAME_albedo_from_BFM.npz"
    if not albedo_dst.exists() and albedo_src.exists():
        shutil.copy2(str(albedo_src), str(albedo_dst))
        print("Copied FLAME_albedo_from_BFM.npz")

    with tempfile.TemporaryDirectory() as tmp:
        frm_dir = os.path.join(tmp, "frames")
        obj_dir = os.path.join(tmp, "obj_results")
        src_dir = os.path.join(tmp, "source")
        os.makedirs(frm_dir)
        os.makedirs(src_dir)

        with zipfile.ZipFile(io.BytesIO(frames_zip)) as zf:
            zf.extractall(frm_dir)

        n = len(os.listdir(frm_dir))
        print(f"Running DECAplus + iris tracking on {n} frames...")

        src_img_path = ""
        if source_bytes:
            src_magic = source_bytes[:4]
            src_ext = ".png" if (src_magic[:2] == b'\x89P') else ".jpg"
            src_img_path = os.path.join(src_dir, f"source{src_ext}")
            Path(src_img_path).write_bytes(source_bytes)

        eye_script = os.path.join(tmp, "run_eye.py")
        Path(eye_script).write_text(
            "import sys, os, cv2, torch, json as _json\n"
            "import numpy as _np\n"
            "sys.path.insert(0, '/DECAplus')\n"
            "os.chdir('/DECAplus')\n"
            "from decalib.deca import DECA\n"
            "from decalib.datasets import datasets\n"
            "from decalib.utils.config import cfg as deca_cfg\n"
            "from decalib.utils import util as deca_util\n"
            "frm_dir, obj_dir, src_img_path = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "os.makedirs(obj_dir, exist_ok=True)\n"
            "def _bfm_albedo_ok(p):\n"
            "    try:\n"
            "        z = _np.load(p)\n"
            "        return 'PC' in z.files and z['MU'].size == 512 * 512 * 3\n"
            "    except Exception:\n"
            "        return False\n"
            "deca_cfg.model.use_tex = _bfm_albedo_ok(deca_cfg.model.tex_path)\n"
            "print('DECA use_tex =', deca_cfg.model.use_tex)\n"
            "deca_cfg.rasterizer_type = 'standard'\n"
            "deca_cfg.model.extract_tex = True\n"
            "deca = DECA(config=deca_cfg, device='cuda')\n"
            "with open(os.path.join(obj_dir, 'center.json'), 'w') as _cf:\n"
            "    _json.dump(deca.flame.v_template.detach().cpu().numpy().mean(0).tolist(), _cf)\n"
            "testdata = datasets.TestData(frm_dir, iscrop=True, face_detector='fan', sample_step=1)\n"
            "first = cv2.imread(testdata.imagepath_list[0])\n"
            "H, W = (first.shape[:2] if first is not None else (480, 640))\n"
            "_gaze = _json.load(open(sys.argv[5])) if len(sys.argv) > 5 and os.path.isfile(sys.argv[5]) else {}\n"
            "def _eye_pose(name, codedict):\n"
            "    g = _gaze.get(name)\n"
            "    if g is None:\n"
            "        return None\n"
            "    Rh = cv2.Rodrigues(codedict['pose'][0, :3].detach().cpu().numpy().astype(_np.float64).reshape(3, 1))[0]\n"
            "    gh = Rh.T @ (_np.diag([1.0, -1.0, -1.0]) @ _np.asarray(g, _np.float64))\n"
            "    gh = gh / _np.linalg.norm(gh)\n"
            "    phi, theta = _np.arcsin(_np.clip(gh[1], -1, 1)), _np.arctan2(gh[0], gh[2])\n"
            "    a = -phi\n"
            "    Rx = _np.array([[1, 0, 0], [0, _np.cos(a), -_np.sin(a)], [0, _np.sin(a), _np.cos(a)]])\n"
            "    Ry = _np.array([[_np.cos(theta), 0, _np.sin(theta)], [0, 1, 0], [-_np.sin(theta), 0, _np.cos(theta)]])\n"
            "    ev = cv2.Rodrigues(Ry @ Rx)[0].reshape(3).tolist()\n"
            "    return torch.tensor([ev + ev], dtype=torch.float32, device='cuda')\n"
            "source_tex = None\n"
            "if src_img_path and os.path.isfile(src_img_path):\n"
            "    src_td = datasets.TestData(os.path.dirname(src_img_path), iscrop=True, face_detector='fan', sample_step=1)\n"
            "    if len(src_td) > 0:\n"
            "        src_imgs = src_td[0]['image'].to('cuda')[None, ...]\n"
            "        with torch.no_grad():\n"
            "            src_code = deca.encode(src_imgs)\n"
            "            src_op, _ = deca.decode(src_code)\n"
            "        source_tex = src_op['uv_texture_gt'].clone()\n"
            "        import numpy as _np\n"
            "        _face_np  = (deca.uv_face_eye_mask[0,0].cpu().numpy() * 255).astype(_np.uint8)\n"
            "        _tex_bgr  = deca_util.tensor2image(source_tex[0])\n"
            "        _nl, _lb, _st, _ = cv2.connectedComponentsWithStats(_face_np)\n"
            "        _mlabel   = 1 + int(_np.argmax(_st[1:, cv2.CC_STAT_AREA]))\n"
            "        _main_np  = (_lb == _mlabel).astype(_np.uint8) * 255\n"
            "        _kern  = _np.ones((31, 31), _np.uint8)\n"
            "        _inner = cv2.erode(_main_np, _kern)\n"
            "        _bzone = cv2.subtract(_main_np, _inner)\n"
            "        _gray  = cv2.cvtColor(_tex_bgr, cv2.COLOR_BGR2GRAY)\n"
            "        _dark  = ((_gray < 70).astype(_np.uint8) * 255) & _bzone\n"
            "        _dark  = (_dark > 0).astype(_np.uint8)\n"
            "        if int(_dark.sum()) > 100:\n"
            "            _tex_bgr = cv2.inpaint(_tex_bgr, _dark, 20, cv2.INPAINT_NS)\n"
            "        _hsv0 = cv2.cvtColor(_tex_bgr, cv2.COLOR_BGR2HSV)\n"
            "        _skin_sel = ((_inner > 0) & (_hsv0[:,:,1] > 18) & (_hsv0[:,:,1] < 175) &\n"
            "                     (_hsv0[:,:,2] > 55) & (_hsv0[:,:,2] < 235))\n"
            "        if int(_skin_sel.sum()) < 300:\n"
            "            _skin_sel = (_inner > 0) & (_gray > 55) & (_gray < 225)\n"
            "        _skin_bgr = _np.median(_tex_bgr[_skin_sel], axis=0) if int(_skin_sel.sum()) else _np.array([125,145,175])\n"
            "        _hh, _ww = _main_np.shape\n"
            "        _yy, _xx = _np.ogrid[:_hh, :_ww]\n"
            "        _ellipse = (((_xx - 0.50*_ww)/(0.315*_ww))**2 +\n"
            "                    ((_yy - 0.515*_hh)/(0.425*_hh))**2 <= 1.0)\n"
            "        _reliable = ((_main_np > 0) & _ellipse).astype(_np.uint8) * 255\n"
            "        _wall = None\n"
            "        try:\n"
            "            _oimg = (src_td[0]['original_image'].numpy().transpose(1, 2, 0)[:, :, ::-1] * 255).astype(_np.float32)\n"
            "            _bh, _bw = max(2, _oimg.shape[0] // 20), max(2, _oimg.shape[1] // 20)\n"
            "            _border = _np.concatenate([_oimg[:_bh].reshape(-1, 3), _oimg[:, :_bw].reshape(-1, 3), _oimg[:, -_bw:].reshape(-1, 3)])\n"
            "            _wall = _np.median(_border, axis=0)\n"
            "        except Exception as _e:\n"
            "            print('wall colour skipped:', _e)\n"
            "        def _wall_mask(_img):\n"
            "            _H2, _W2 = _img.shape[:2]\n"
            "            if _wall is None:\n"
            "                return _np.zeros((_H2, _W2), bool)\n"
            "            _y2, _x2 = _np.ogrid[:_H2, :_W2]\n"
            "            _inner = (((_x2 - 0.50*_W2)/(0.26*_W2))**2 + ((_y2 - 0.515*_H2)/(0.36*_H2))**2) <= 1.0\n"
            "            _dist = _np.abs(_img.astype(_np.float32) - _wall[None, None, :]).sum(-1)\n"
            "            _sat = cv2.cvtColor(_img, cv2.COLOR_BGR2HSV)[:, :, 1]\n"
            "            return (_dist < 40) & (_sat < 40) & ~_inner\n"
            "        _wm = cv2.dilate(_wall_mask(_tex_bgr).astype(_np.uint8), _np.ones((3, 3), _np.uint8)) > 0\n"
            "        _reliable[_wm] = 0\n"
            "        print(f'[tex] wall colour {None if _wall is None else _wall.round().tolist()}, {int(_wm.sum())} rim texels dropped')\n"
            "        _rng = _np.random.default_rng(20261016)\n"
            "        _noise = _rng.normal(0, 1, (12, 12)).astype(_np.float32)\n"
            "        _noise = cv2.resize(_noise, (_ww, _hh), interpolation=cv2.INTER_CUBIC)\n"
            "        _shade = _np.linspace(0.98, 1.02, _hh, dtype=_np.float32)[:,None] + _noise * 0.008\n"
            "        _skin_bg = _np.clip(_skin_bgr[None,None,:] * _shade[:,:,None], 0, 255).astype(_np.uint8)\n"
            "        _low_luma = cv2.GaussianBlur(_gray.astype(_np.float32), (0, 0), 14)\n"
            "        _skin_luma = float(_np.median(_gray[_skin_sel])) if int(_skin_sel.sum()) else 145.0\n"
            "        _luma_delta = _np.clip(_low_luma - _skin_luma, -7, 7)[:,:,None]\n"
            "        _skin_bg = _np.clip(_skin_bg.astype(_np.float32) + _luma_delta, 0, 255).astype(_np.uint8)\n"
            "        _hair_sel = ((_main_np > 0) & (_yy < 0.52*_hh) & (_gray > 12) & (_gray < 92))\n"
            "        _hair_bgr = _np.median(_tex_bgr[_hair_sel], axis=0) if int(_hair_sel.sum()) > 80 else _skin_bgr * 0.38\n"
            "        _hair_shade = _np.clip(0.92 + _noise*0.025, 0.84, 1.02)\n"
            "        _hair_bg = _np.clip(_hair_bgr[None,None,:] * _hair_shade[:,:,None], 0, 255).astype(_np.uint8)\n"
            "        _scalp = ((_yy < 0.46*_hh) & (_reliable == 0))\n"
            "        _background = _np.where(_scalp[:,:,None], _hair_bg, _skin_bg)\n"
            "        _gauss_f  = cv2.GaussianBlur(_reliable.astype(_np.float32) / 255.0, (0, 0), 5)\n"
            "        _feather3 = _gauss_f[:, :, None]\n"
            "        _soft     = cv2.GaussianBlur(_tex_bgr, (0, 0), 0.85)\n"
            "        _detail   = cv2.addWeighted(_tex_bgr, 1.22, _soft, -0.22, 0)\n"
            "        _dhsv = cv2.cvtColor(_detail, cv2.COLOR_BGR2HSV).astype(_np.float32)\n"
            "        _dhsv[:,:,1] = _np.clip(_dhsv[:,:,1] * 1.01, 0, 255)\n"
            "        _dhsv[:,:,2] = _np.clip(_dhsv[:,:,2] * 1.04, 0, 255)\n"
            "        _detail = cv2.cvtColor(_dhsv.astype(_np.uint8), cv2.COLOR_HSV2BGR)\n"
            "        _detail   = _np.where(_main_np[:, :, None] > 0, _detail, _tex_bgr)\n"
            "        _result   = (_detail.astype(_np.float32) * _feather3 +\n"
            "                     _background.astype(_np.float32) * (1.0 - _feather3))\n"
            "        _result   = _np.clip(_result, 0, 255).astype(_np.uint8)\n"
            "        _eye_np  = _np.clip(_face_np.astype(_np.int16) - _main_np.astype(_np.int16), 0, 255).astype(_np.uint8)\n"
            "        _en, _el, _es, _ = cv2.connectedComponentsWithStats((_eye_np > 0).astype(_np.uint8))\n"
            "        _keep = _np.zeros_like(_eye_np)\n"
            "        for _k in range(1, _en):\n"
            "            _x, _y, _w2, _h2 = _es[_k, :4]\n"
            "            if _y + _h2 <= 0.25 * _hh and (_x + _w2 <= 0.25 * _ww or _x >= 0.75 * _ww):\n"
            "                _keep[_el == _k] = 255\n"
            "        print(f'[tex] eye patches: kept {int((_keep > 0).sum())} of {int((_eye_np > 0).sum())} texels')\n"
            "        _eye_np = _keep\n"
            "        if _eye_np.max() > 0:\n"
            "            _eye3   = _np.stack([_eye_np]*3, axis=-1)\n"
            "            _result = _np.where(_eye3 > 0, _tex_bgr, _result)\n"
            "        _result_rgb = _result[:, :, ::-1].copy()\n"
            "        source_tex  = (torch.from_numpy(_result_rgb).float().permute(2, 0, 1)[None] / 255.0).to(source_tex.device)\n"
            "        src_tex_np = deca_util.tensor2image(source_tex[0])\n"
            "        _out_tex = src_tex_np\n"
            "        try:\n"
            "            from decalib.utils.renderer import SRenderY as _SR\n"
            "            from decalib.utils.tensor_cropper import transform_points as _tp\n"
            "            import torch.nn.functional as _F\n"
            "            _HI = 1024\n"
            "            _d0 = src_td[0]\n"
            "            _tform = torch.inverse(_d0['tform'][None, ...]).transpose(1, 2).to('cuda')\n"
            "            _orig = _d0['original_image'][None, ...].to('cuda')\n"
            "            _oh, _ow = _orig.shape[2], _orig.shape[3]\n"
            "            with torch.no_grad():\n"
            "                _tv = _tp(src_op['trans_verts'], _tform, [deca.image_size, deca.image_size], [_oh, _ow])\n"
            "                _rhi = _SR(deca.image_size, obj_filename=deca_cfg.model.topology_path, uv_size=_HI, rasterizer_type='standard').to('cuda')\n"
            "                _uvp = _rhi.world2uv(_tv)\n"
            "                _hi = _F.grid_sample(_orig, _uvp.permute(0, 2, 3, 1)[:, :, :, :2], mode='bilinear', align_corners=False)\n"
            "            _hi_bgr = deca_util.tensor2image(_hi[0])\n"
            "            _hh2 = cv2.cvtColor(_hi_bgr, cv2.COLOR_BGR2HSV).astype(_np.float32)\n"
            "            _hh2[:,:,1] = _np.clip(_hh2[:,:,1] * 1.01, 0, 255)\n"
            "            _hh2[:,:,2] = _np.clip(_hh2[:,:,2] * 1.04, 0, 255)\n"
            "            _hi_bgr = cv2.cvtColor(_hh2.astype(_np.uint8), cv2.COLOR_HSV2BGR)\n"
            "            _base = cv2.resize(src_tex_np, (_HI, _HI), interpolation=cv2.INTER_CUBIC)\n"
            "            _fm = cv2.resize(_gauss_f, (_HI, _HI), interpolation=cv2.INTER_LINEAR)\n"
            "            _whi = cv2.dilate(_wall_mask(_hi_bgr).astype(_np.uint8), _np.ones((5, 5), _np.uint8)).astype(_np.float32)\n"
            "            _fm = (_fm * (1.0 - cv2.GaussianBlur(_whi, (0, 0), 3)))[:, :, None]\n"
            "            _out = _hi_bgr.astype(_np.float32) * _fm + _base.astype(_np.float32) * (1.0 - _fm)\n"
            "            if _eye_np.max() > 0:\n"
            "                _em = cv2.resize(_eye_np, (_HI, _HI), interpolation=cv2.INTER_NEAREST)[:, :, None] > 0\n"
            "                _out = _np.where(_em, _hi_bgr.astype(_np.float32), _out)\n"
            "            _out_tex = _np.clip(_out, 0, 255).astype(_np.uint8)\n"
            "            print(f'[hi-res tex] {_HI}x{_HI} from {_ow}x{_oh} portrait')\n"
            "        except Exception as _e:\n"
            "            print(f'[hi-res tex] skipped, keeping 256: {type(_e).__name__}: {_e}')\n"
            "        cv2.imwrite(os.path.join(obj_dir, 'source_texture.png'), _out_tex)\n"
            "        print(f'[2x-decode] source_tex {source_tex.shape}')\n"
            "_names, _exp_list, _pose_list, _shape_list = [], [], [], []\n"
            "for i in range(len(testdata)):\n"
            "    name = testdata[i]['imagename']\n"
            "    images = testdata[i]['image'].to('cuda')[None, ...]\n"
            "    with torch.no_grad():\n"
            "        codedict = deca.encode(images)\n"
            "    _exp_key = 'exp' if 'exp' in codedict else 'expcode'\n"
            "    _names.append(name)\n"
            "    _exp_list.append(codedict[_exp_key][0].detach().cpu().numpy().tolist())\n"
            "    _pose_list.append(codedict['pose'][0].detach().cpu().numpy().tolist())\n"
            "    _shape_list.append(codedict['shape'][0].detach().cpu().numpy().tolist())\n"
            "    eye_pose = _eye_pose(name, codedict)\n"
            "    with torch.no_grad():\n"
            "        if source_tex is not None:\n"
            "            opdict = deca.decode(codedict, eye_pose_params=eye_pose, return_vis=False)\n"
            "            opdict['uv_texture_gt'] = source_tex\n"
            "        else:\n"
            "            opdict, _ = deca.decode(codedict, eye_pose_params=eye_pose)\n"
            "    out_path = os.path.join(obj_dir, name, name + '.obj')\n"
            "    os.makedirs(os.path.dirname(out_path), exist_ok=True)\n"
            "    deca.save_obj(out_path, opdict)\n"
            "    eye_str = str(eye_pose[0,:2].tolist()) if eye_pose is not None else 'None'\n"
            "    print(f'[{i+1}/{len(testdata)}] {name}  eye={eye_str}')\n"
            "print('Done.')\n"
            "_shape_med = _np.median(_np.array(_shape_list), axis=0).tolist()\n"
            "_codes = {\n"
            "    'names': _names,\n"
            "    'shape': [round(float(x), 6) for x in _shape_med],\n"
            "    'exp': [[round(float(x), 6) for x in exp] for exp in _exp_list],\n"
            "    'pose': [[round(float(x), 6) for x in pose] for pose in _pose_list],\n"
            "}\n"
            "with open(sys.argv[4], 'w') as _f: _json.dump(_codes, _f)\n"
            "print(f'[codes] {len(_names)} frames | exp={len(_exp_list[0]) if _exp_list else 0}d pose={len(_pose_list[0]) if _pose_list else 0}d shape={len(_shape_med)}d')\n"
        )

        codes_json_path = os.path.join(tmp, "codes.json")
        gaze_path = os.path.join(tmp, "gaze.json")
        Path(gaze_path).write_text(gaze_json or "{}")
        r = subprocess.run(
            ["python", eye_script, frm_dir, obj_dir, src_img_path, codes_json_path, gaze_path],
            capture_output=True, text=True,
            cwd="/DECAplus", timeout=540,
        )
        print(r.stdout[-1500:])
        if r.returncode != 0:
            raise RuntimeError(f"DECAplus failed:\n{r.stderr[-3000:]}")

        source_tex_png = Path(obj_dir) / "source_texture.png"
        if not source_tex_png.exists():
            source_tex_png = None
            print("source_texture.png not found — will use first-frame texture fallback")

        print("DECAplus done, converting to binary...")
        bin_data = _objs_to_bin(obj_dir, fps=25.0, source_tex_path=source_tex_png)

        if return_codes or return_expcode:
            codes = {}
            if Path(codes_json_path).exists():
                codes = json.loads(Path(codes_json_path).read_text())

            if return_codes:
                codes["fps"] = 25.0
                return bin_data, json.dumps(codes)

            legacy = dict(zip(codes.get("names", []), codes.get("exp", [])))
            return bin_data, json.dumps(legacy)
        return bin_data


@app.function(image=deca_image, timeout=600, volumes={WEIGHTS_DIR: weights_vol})
def export_flame_npz(force: bool = False) -> str:
    import pickle, shutil, sys
    import numpy as np

    out_path = WEIGHTS_DIR / "deca" / "flame_numpy.npz"
    if out_path.exists() and not force:
        print(f"Đã có {out_path} — bỏ qua (dùng force=True để ghi đè).")
        return str(out_path)

    src_w = WEIGHTS_DIR / "deca"
    dst_w = Path("/DECAplus/data")
    if not (dst_w / "generic_model.pkl").exists():
        shutil.copytree(str(src_w), str(dst_w), dirs_exist_ok=True)

    n_shape, n_exp = 100, 50
    try:
        sys.path.insert(0, "/DECAplus")
        from decalib.utils.config import cfg as deca_cfg
        n_shape = int(deca_cfg.model.n_shape)
        n_exp = int(deca_cfg.model.n_exp)
    except Exception as e:
        print(f"Không đọc được deca_cfg ({e}) — dùng mặc định n_shape=100 n_exp=50")
    print(f"n_shape={n_shape} n_exp={n_exp}")

    with open(str(dst_w / "generic_model.pkl"), "rb") as f:
        m = pickle.load(f, encoding="latin1")

    def arr(x, dtype=np.float32):
        return np.array(x, dtype=dtype)

    v_template = arr(m["v_template"])
    shapedirs = arr(m["shapedirs"])
    V = v_template.shape[0]

    n_total = shapedirs.shape[2]
    if n_total < 300 + n_exp:
        raise RuntimeError(
            f"shapedirs chỉ có {n_total} thành phần, cần ít nhất {300 + n_exp}. "
            "File generic_model.pkl có vẻ không phải FLAME2020."
        )
    shapedirs_id = shapedirs[:, :, :n_shape]
    shapedirs_exp = shapedirs[:, :, 300:300 + n_exp]

    posedirs_raw = arr(m["posedirs"])
    n_pose_basis = posedirs_raw.shape[-1]
    posedirs = np.reshape(posedirs_raw, [-1, n_pose_basis]).T

    jr = m["J_regressor"]
    if "scipy.sparse" in str(type(jr)) or hasattr(jr, "todense"):
        jr = jr.todense()
    J_regressor = np.asarray(jr, dtype=np.float32)

    lbs_weights = arr(m["weights"])
    parents = arr(m["kintree_table"], dtype=np.int64)[0].copy()
    parents[0] = -1
    faces = arr(m["f"], dtype=np.int64)

    extra = {}
    lmk_path = dst_w / "landmark_embedding.npy"
    if lmk_path.exists():
        lmk = np.load(str(lmk_path), allow_pickle=True, encoding="latin1")[()]
        fi = np.asarray(lmk["full_lmk_faces_idx"]).reshape(-1).astype(np.int64)
        bc = np.asarray(lmk["full_lmk_bary_coords"]).reshape(-1, 3).astype(np.float32)
        extra["lmk_faces_idx"] = fi
        extra["lmk_bary"] = bc
        print(f"Đã nhúng {fi.shape[0]} mốc mặt")
    else:
        print("CẢNH BÁO: thiếu landmark_embedding.npy — phân vùng sẽ không chạy được")

    np.savez_compressed(
        str(out_path),
        v_template=v_template,
        shapedirs_id=shapedirs_id.astype(np.float32),
        shapedirs_exp=shapedirs_exp.astype(np.float32),
        posedirs=posedirs.astype(np.float32),
        J_regressor=J_regressor,
        lbs_weights=lbs_weights.astype(np.float32),
        parents=parents,
        faces=faces,
        **extra,
    )
    weights_vol.commit()
    size_mb = out_path.stat().st_size / 1e6
    print(f"Đã ghi {out_path} ({size_mb:.1f} MB) | V={V} K={parents.shape[0]} "
          f"pose_basis={n_pose_basis}")
    return str(out_path)


@app.function(
    image=deca_image,
    gpu="A10G",
    timeout=1800,
    volumes={WEIGHTS_DIR: weights_vol},
)
def run_deca_codes(video_bytes: bytes, max_frames: int = 2400) -> str:
    import json, os, subprocess, sys, tempfile, shutil
    import cv2
    import numpy as np
    sys.path.insert(0, "/DECAplus")

    src_w = WEIGHTS_DIR / "deca"
    dst_w = Path("/DECAplus/data")
    if not (dst_w / "deca_model.tar").exists():
        print("Copying weights from volume...")
        shutil.copytree(str(src_w), str(dst_w), dirs_exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        frm_dir = os.path.join(tmp, "frames")
        os.makedirs(frm_dir)

        vid_path = os.path.join(tmp, "input.mp4")
        Path(vid_path).write_bytes(video_bytes)
        cap = cv2.VideoCapture(vid_path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (1.0 < fps < 240.0):
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(np.floor(fps / 25.0 + 0.5)))
        if max_frames and total > max_frames * stride:
            stride = int(np.ceil(total / float(max_frames)))
        if stride > 1:
            print(f"[codes] {total} frames @ {fps:.2f} fps → lấy mẫu mỗi {stride} frame")
        MAX_SIDE = 1280

        n, read_i = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if read_i % stride == 0:
                h, w = frame.shape[:2]
                if max(h, w) > MAX_SIDE:
                    s = MAX_SIDE / float(max(h, w))
                    frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))),
                                       interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(frm_dir, f"f{n:05d}.jpg"), frame)
                n += 1
            read_i += 1
        cap.release()
        if n == 0:
            raise RuntimeError("Không đọc được frame nào từ video")

        eff_fps = fps / float(stride)
        print(f"[codes] Extracted {n}/{read_i} frames @ {eff_fps:.2f} fps "
              f"(gốc {fps:.2f} fps, bước {stride})")

        enc_script = os.path.join(tmp, "run_encode.py")
        Path(enc_script).write_text(
            "import sys, os, torch, json as _json\n"
            "import numpy as _np\n"
            "sys.path.insert(0, '/DECAplus')\n"
            "os.chdir('/DECAplus')\n"
            "from decalib.deca import DECA\n"
            "from decalib.datasets import datasets\n"
            "from decalib.utils.config import cfg as deca_cfg\n"
            "frm_dir, out_path = sys.argv[1], sys.argv[2]\n"
            "deca_cfg.model.use_tex = False\n"
            "deca_cfg.rasterizer_type = 'standard'\n"
            "deca = DECA(config=deca_cfg, device='cuda')\n"
            "testdata = datasets.TestData(frm_dir, iscrop=True, face_detector='fan', sample_step=1)\n"
            "_names, _exp_list, _pose_list, _shape_list = [], [], [], []\n"
            "for i in range(len(testdata)):\n"
            "    name = testdata[i]['imagename']\n"
            "    images = testdata[i]['image'].to('cuda')[None, ...]\n"
            "    with torch.no_grad():\n"
            "        codedict = deca.encode(images)\n"
            "    _exp_key = 'exp' if 'exp' in codedict else 'expcode'\n"
            "    _names.append(name)\n"
            "    _exp_list.append(codedict[_exp_key][0].detach().cpu().numpy().tolist())\n"
            "    _pose_list.append(codedict['pose'][0].detach().cpu().numpy().tolist())\n"
            "    _shape_list.append(codedict['shape'][0].detach().cpu().numpy().tolist())\n"
            "    if (i + 1) % 25 == 0:\n"
            "        print(f'[encode] {i+1}/{len(testdata)}')\n"
            "_shape_med = _np.median(_np.array(_shape_list), axis=0).tolist()\n"
            "_codes = {\n"
            "    'names': _names,\n"
            "    'shape': [round(float(x), 6) for x in _shape_med],\n"
            "    'exp': [[round(float(x), 6) for x in exp] for exp in _exp_list],\n"
            "    'pose': [[round(float(x), 6) for x in pose] for pose in _pose_list],\n"
            "}\n"
            "with open(out_path, 'w') as _f: _json.dump(_codes, _f)\n"
            "print(f'[codes] {len(_names)} frames | exp={len(_exp_list[0]) if _exp_list else 0}d "
            "pose={len(_pose_list[0]) if _pose_list else 0}d shape={len(_shape_med)}d')\n"
        )

        out_json = os.path.join(tmp, "codes.json")
        r = subprocess.run(
            ["python", enc_script, frm_dir, out_json],
            capture_output=True, text=True,
            cwd="/DECAplus", timeout=1740,
        )
        print(r.stdout[-1500:])
        if r.returncode != 0:
            raise RuntimeError(f"DECA encode failed:\n{r.stderr[-3000:]}")

        result = json.loads(Path(out_json).read_text())
        result["fps"] = eff_fps
        return json.dumps(result)


_HAIR_STATS = {
    "short":    ( 0.005439, -0.006356,  1.908200,  0.185200),
    "emma":     (-0.002956,  0.004127,  1.927700,  0.206300),
    "longhair": ( 0.001982,  0.001455,  1.888700,  0.220300),
    "cate":     (-0.005756,  0.000272,  1.896500,  0.223800),
}
_HAIR_Y_CAL  = 0.08
_HAIR_SC_CAL = 0.05


_TEETH_ENABLED = False

_EMOTION_USE_3DMM  = True

DEFAULT_SEG_PARAMS = {
    "min_conf": 0.40,
    "lookahead_sec": 0.50,
    "apex_w_conf": 0.60,
    "split_runs": 1,
    "split_min_sec": 1.0,
    "split_prominence": 0.10,
}
_SEG_RANGE = {"min_conf": (0.15, 0.95), "lookahead_sec": (0.0, 2.0),
              "apex_w_conf": (0.0, 1.0),
              "split_runs": (0, 1), "split_min_sec": (0.2, 10.0), "split_prominence": (0.0, 1.0)}


def _resolve_seg_params(p=None):
    out = dict(DEFAULT_SEG_PARAMS)
    for k, v in (p or {}).items():
        if k not in out or v is None or v == "":
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        lo, hi = _SEG_RANGE[k]
        out[k] = min(hi, max(lo, v))
    out["split_runs"] = int(round(out["split_runs"]))
    return out


def _split_label_runs(segments, frame_conf, region_norm, region_w, region_order, fps,
                      sp, w_conf, labels):
    import numpy as np
    from scipy.signal import find_peaks, savgol_filter

    if not sp.get("split_runs") or not segments:
        return segments
    T = len(frame_conf)
    min_len = sp["split_min_sec"] * fps
    win = max(5, int(round(min_len)) | 1)
    if T <= win:
        return segments
    conf_s = savgol_filter(frame_conf, win, 2)
    w_still = 1.0 - w_conf
    out = []
    for seg in segments:
        eid = seg["emotion_id"]
        w = region_w.get(eid, region_w[6])
        fw = np.zeros(T, np.float32)
        for i, r in enumerate(region_order):
            fw += region_norm[r] * w[i]
        fw_s = savgol_filter(fw, win, 2)
        scale = float(np.percentile(fw_s, 95) - np.percentile(fw_s, 5)) or 1.0
        i0, i1 = seg["start"], seg["end"]
        cuts = []
        if i1 - i0 + 1 >= 2 * min_len:
            mins, _ = find_peaks(-fw_s[i0:i1 + 1], prominence=sp["split_prominence"] * scale,
                                 distance=max(1, int(min_len)))
            cmed = float(np.median(conf_s[i0:i1 + 1]))
            last = i0
            for m in mins:
                c = i0 + int(m)
                if conf_s[c] < cmed and c - last >= min_len and i1 - c >= min_len:
                    cuts.append(c)
                    last = c
        if not cuts:
            out.append(seg)
            continue
        bounds = [i0] + cuts + [i1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            sc = frame_conf[a:b + 1]
            wf = fw[a:b + 1]
            score = sc ** w_conf * np.clip(1.0 - wf, 0.0, 1.0) ** w_still
            al = int(score.argmax())
            peak = float(sc.max())
            fa = float(wf[al])
            quality = ("ok" if peak >= 0.60 and fa <= 0.35 else
                       "uncertain" if peak >= 0.60 else "low_conf")
            out.append({
                "start": int(a), "end": int(b), "apex": int(a + al),
                "emotion_id": eid, "emotion": labels[eid],
                "confidence": float(round(peak, 4)),
                "apex_conf": float(round(float(frame_conf[a + al]), 4)),
                "apex_flow": float(round(fa, 4)), "quality_flag": quality,
                "split_from_run": True,
            })
    return out


def _split_params(params):
    params = params or {}
    seg = params.get("segmentation") or {}
    sc = params.get("scoring") or {}
    return seg, (json.dumps(sc) if sc else "")
_EMOTION_3DMM_NORM = "clip"

_MA3D_VIDEO_CKPT    = "video_best_dfew_uniform_pos_freq_best_uar.pth"
_MA3D_VIDEO_FRAMES  = 16
_MA3D_VIDEO_WIN_SEC = 2.4
_MA3D_VIDEO_HOP_SEC = 0.32
_EMOTION_VIDEO_TRACK = True

_LIP_UPPER_IDS = [1713, 1715, 1716, 1735, 1696, 1694, 1657, 3543, 2774, 2811, 2813, 2850, 2833, 2832, 2830]
_LIP_LOWER_IDS = [1576, 1577, 1773, 1774, 1795, 1802, 1865, 3503, 2948, 2905, 2898, 2881, 2880, 2713, 2712]

_TEETH_FACES_UPPER = [
    [0,31,30],[0,1,31],[1,32,31],[1,2,32],[2,33,32],[2,3,33],[3,34,33],[3,4,34],
    [4,35,34],[4,5,35],[5,36,35],[5,6,36],[6,37,36],[6,7,37],[7,8,37],[8,38,37],
    [8,9,38],[9,39,38],[9,10,39],[10,40,39],[10,11,40],[11,41,40],[11,12,41],[12,42,41],
    [12,13,42],[13,43,42],[13,14,43],[14,44,43],
    [60,75,76],[60,76,61],[61,76,77],[61,77,62],[62,77,78],[62,78,63],[63,78,79],[63,79,64],
    [64,79,80],[64,80,65],[65,80,81],[65,81,66],[66,81,82],[66,82,67],[67,82,68],[68,82,83],
    [68,83,69],[69,83,84],[69,84,70],[70,84,85],[70,85,71],[71,85,86],[71,86,72],[72,86,87],
    [72,87,73],[73,87,88],[73,88,74],[74,88,89],
    [75,30,76],[76,30,31],[76,31,77],[77,31,32],[77,32,78],[78,32,33],[78,33,79],[79,33,34],
    [79,34,80],[80,34,35],[80,35,81],[81,35,36],[81,36,82],[82,36,37],[82,37,38],[82,38,83],
    [83,38,39],[83,39,84],[84,39,40],[84,40,85],[85,40,41],[85,41,86],[86,41,42],[86,42,87],
    [87,42,43],[87,43,88],[88,43,44],[88,44,89],
]
_TEETH_FACES_LOWER = [
    [45,46,15],[46,16,15],[46,47,16],[47,17,16],[47,48,17],[48,18,17],[48,49,18],[49,19,18],
    [49,50,19],[50,20,19],[50,51,20],[51,21,20],[51,52,21],[52,22,21],[52,23,22],[52,53,23],
    [53,24,23],[53,54,24],[54,25,24],[54,55,25],[55,26,25],[55,56,26],[56,27,26],[56,57,27],
    [57,28,27],[57,58,28],[58,29,28],[58,59,29],
    [90,106,105],[90,91,106],[91,107,106],[91,92,107],[92,108,107],[92,93,108],[93,109,108],[93,94,109],
    [94,110,109],[94,95,110],[95,111,110],[95,96,111],[96,112,111],[96,97,112],[97,98,112],[98,113,112],
    [98,99,113],[99,114,113],[99,100,114],[100,115,114],[100,101,115],[101,116,115],[101,102,116],[102,117,116],
    [102,103,117],[103,118,117],[103,104,118],[104,119,118],
    [105,106,45],[106,46,45],[106,107,46],[107,47,46],[107,108,47],[108,48,47],[108,109,48],[109,49,48],
    [109,110,49],[110,50,49],[110,111,50],[111,51,50],[111,112,51],[112,52,51],[112,53,52],[112,113,53],
    [113,54,53],[113,114,54],[114,55,54],[114,115,55],[115,56,55],[115,116,56],[116,57,56],[116,117,57],
    [117,58,57],[117,118,58],[118,59,58],[118,119,59],
]


def _teeth_verts(v):
    import numpy as np
    v = np.asarray(v, np.float32)
    vu = v[_LIP_UPPER_IDS]
    vl = v[_LIP_LOWER_IDS]
    mean_dist = float(np.linalg.norm(vu - vl, axis=-1).mean())

    v_mid = (vu + vl) / 2.0
    v_mid[:, 1] = float(v_mid[:, 1].mean())
    v_mid[:, 2] -= mean_dist * 1.5

    up  = np.array([0.0, mean_dist, 0.0], np.float32)
    fwd = np.array([0.0, 0.0, mean_dist], np.float32)
    thickness = mean_dist * 1.0

    upper_edge = v_mid + up * 0.1
    upper_root = upper_edge + up * 2.0
    lower_edge = (v_mid - up * 0.1) - fwd * 0.4
    lower_root = lower_edge - up * 2.0

    upper_root_back = upper_root.copy(); upper_root_back[:, 2] -= thickness
    upper_edge_back = upper_edge.copy(); upper_edge_back[:, 2] -= thickness
    lower_root_back = lower_root.copy(); lower_root_back[:, 2] -= thickness
    lower_edge_back = lower_edge.copy(); lower_edge_back[:, 2] -= thickness

    return np.concatenate([
        upper_root, lower_root, upper_edge, lower_edge,
        upper_root_back, upper_edge_back, lower_root_back, lower_edge_back,
    ], axis=0).astype(np.float32)


def _inject_teeth(raw_v0, raw_uvs, faces_v, faces_vt):
    t = _teeth_verts(raw_v0)
    num_v_orig  = len(raw_v0)
    num_uv_orig = len(raw_uvs)
    raw_v0 = raw_v0 + [(float(p[0]), float(p[1]), float(p[2])) for p in t]

    if num_uv_orig > 0:
        raw_uvs = raw_uvs + [(0.5, 0.5)]
        dummy_vt = num_uv_orig
    else:
        dummy_vt = 0

    for tri in _TEETH_FACES_UPPER + _TEETH_FACES_LOWER:
        faces_v.append([tri[0] + num_v_orig, tri[1] + num_v_orig, tri[2] + num_v_orig])
        faces_vt.append([dummy_vt, dummy_vt, dummy_vt])

    return raw_v0, raw_uvs, faces_v, faces_vt, len(_TEETH_FACES_UPPER) + len(_TEETH_FACES_LOWER)


def _objs_to_bin(obj_dir: str, fps: float, source_tex_path=None) -> bytes:
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    paths = sorted(p for p in Path(obj_dir).rglob("*.obj") if "_detail" not in p.name)
    if not paths:
        raise RuntimeError(f"No .obj files found in {obj_dir}")

    def _parse_raw(p):
        verts, uvs, faces_v, faces_vt = [], [], [], []
        for line in open(p):
            if line.startswith("v "):
                c = line.split()
                verts.append((float(c[1]), float(c[2]), float(c[3])))
            elif line.startswith("vt "):
                c = line.split()
                uvs.append((float(c[1]), float(c[2])))
            elif line.startswith("f "):
                c = line.split()[1:]
                vi, vti = [], []
                for x in c:
                    parts = x.split("/")
                    vi.append(int(parts[0]) - 1)
                    vti.append(int(parts[1]) - 1 if len(parts) > 1 and parts[1] else 0)
                if len(vi) == 3:
                    faces_v.append(vi)
                    faces_vt.append(vti)
        return verts, uvs, faces_v, faces_vt

    def _expand(verts, uvs, faces_v, faces_vt):
        has_uv = len(uvs) > 0
        key_to_new = {}
        exp_pos, exp_uv, orig_map, exp_faces = [], [], [], []
        for fi in range(len(faces_v)):
            tri = []
            for j in range(3):
                vi  = faces_v[fi][j]
                vti = faces_vt[fi][j] if has_uv else 0
                key = (vi, vti)
                if key not in key_to_new:
                    new_i = len(exp_pos)
                    key_to_new[key] = new_i
                    exp_pos.append(verts[vi])
                    if has_uv and vti < len(uvs):
                        exp_uv.append(uvs[vti])
                    else:
                        exp_uv.append((0.0, 0.0))
                    orig_map.append(vi)
                tri.append(key_to_new[key])
            exp_faces.append(tri)
        return (
            np.array(exp_pos,   np.float32),
            np.array(exp_uv,    np.float32) if has_uv else None,
            np.array(exp_faces, np.uint32),
            np.array(orig_map,  np.int32),
        )

    raw_v0, raw_uvs, faces_v, faces_vt = _parse_raw(paths[0])

    n_parse = len(raw_v0)

    teeth_face_count = 0
    if _TEETH_ENABLED and n_parse == 5023:
        try:
            raw_v0, raw_uvs, faces_v, faces_vt, teeth_face_count = _inject_teeth(
                raw_v0, raw_uvs, faces_v, faces_vt)
            print(f"Teeth: +{len(raw_v0) - n_parse} verts, +{teeth_face_count} faces")
        except Exception as e:
            teeth_face_count = 0
            print(f"Teeth injection skipped: {e}")

    exp_v0, exp_uvs, faces, orig_map = _expand(raw_v0, raw_uvs, faces_v, faces_vt)

    mouth_upper_exp, mouth_lower_exp = [], []
    if n_parse == 5023:
        try:
            exp_of_orig = {}
            for exp_i, o in enumerate(orig_map):
                oi = int(o)
                if oi not in exp_of_orig:
                    exp_of_orig[oi] = exp_i
            mu = [exp_of_orig[i] for i in _LIP_UPPER_IDS if i in exp_of_orig]
            ml = [exp_of_orig[i] for i in _LIP_LOWER_IDS if i in exp_of_orig]
            if len(mu) == 15 and len(ml) == 15:
                mouth_upper_exp, mouth_lower_exp = mu, ml
                print(f"Mouth anchor: 15 upper + 15 lower lip indices mapped")
            else:
                print(f"Mouth anchor incomplete ({len(mu)}u/{len(ml)}l) — skipped")
        except Exception as e:
            print(f"Mouth anchor skipped: {e}")

    n_orig  = len(raw_v0)
    nv_exp  = len(exp_v0)
    nf      = len(faces)
    nfr     = len(paths)
    print(f"Vertices: {n_parse} raw → {nv_exp} expanded | faces: {nf} | frames: {nfr}")

    all_v = np.zeros((nfr, nv_exp, 3), np.float32)
    all_v[0] = exp_v0
    for i, p in enumerate(paths[1:], 1):
        rv = []
        for line in open(p):
            if line.startswith("v "):
                c = line.split()
                rv.append((float(c[1]), float(c[2]), float(c[3])))
        if len(rv) == n_parse:
            rv_np = np.array(rv, np.float32)
            if teeth_face_count:
                rv_np = np.vstack([rv_np, _teeth_verts(rv_np)])
            all_v[i] = rv_np[orig_map]
        else:
            all_v[i] = all_v[i - 1]

    if nfr > 4:
        all_v = gaussian_filter1d(all_v, sigma=1.5, axis=0).astype(np.float32)

    center_offset = all_v[0].mean(axis=0)
    _cj = Path(obj_dir) / "center.json"
    if _cj.exists():
        try:
            center_offset = np.asarray(json.loads(_cj.read_text()), dtype=all_v.dtype)
            print(f"Centre: FLAME template centroid {center_offset.round(4).tolist()}")
        except Exception as exc:
            print(f"center.json unreadable, using first-frame centroid: {exc}")
    all_v -= center_offset

    tex_bytes = None
    if source_tex_path is not None and Path(source_tex_path).exists():
        tex_bytes = Path(source_tex_path).read_bytes()
        print(f"Using source image texture: {Path(source_tex_path).name} ({len(tex_bytes)} bytes)")
    else:
        first_obj = paths[0]
        tex_candidates = [
            first_obj.with_suffix(".png"),
            first_obj.parent / (first_obj.stem + "_texture.png"),
            first_obj.parent / (first_obj.stem + "_albedo.png"),
            first_obj.with_suffix(".jpg"),
        ] + [
            p for p in sorted(first_obj.parent.glob("*.png"))
            if "_normal" not in p.name and "_depth" not in p.name
        ]
        for cand in tex_candidates:
            if cand.exists():
                tex_bytes = cand.read_bytes()
                print(f"Texture (fallback): {cand.name} ({len(tex_bytes)} bytes)")
                break
    if not tex_bytes:
        print("No texture image found — geometry only")

    has_tex = 1 if (exp_uvs is not None and tex_bytes is not None) else 0

    hair_styles = []
    try:
        v0 = np.array(raw_v0, np.float32)
        n0 = len(v0)
        top5 = v0[np.argsort(v0[:, 1])[-max(1, int(n0 * 0.05)):]]
        mean_x_head    = float(top5[:, 0].mean())
        mean_z_head    = float(top5[:, 2].mean())
        highest_y_head = float(top5[:, 1].max())
        lv = v0[3039]; rv = v0[806]
        width_head = float(np.linalg.norm(lv - rv))

        for style, (mx_h, mz_h, hy_h, w_h) in _HAIR_STATS.items():
            tx = (mean_x_head - mx_h)                 - center_offset[0]
            ty = (highest_y_head - hy_h + _HAIR_Y_CAL) - center_offset[1]
            tz = (mean_z_head - mz_h)                  - center_offset[2]
            sc = float(width_head / w_h) + _HAIR_SC_CAL if w_h > 0 else 1.0
            hair_styles.append((style, tx, ty, tz, sc))
        print(f"Hair alignment: {len(hair_styles)} styles, head_width={width_head:.4f}")
    except Exception as e:
        print(f"Hair alignment skipped: {e}")

    buf = io.BytesIO()
    buf.write(struct.pack("<IIIf", nfr, nv_exp, nf, fps))
    buf.write(faces.flatten().astype(np.uint32).tobytes())
    buf.write(all_v.flatten().astype(np.float32).tobytes())

    buf.write(struct.pack("<I", has_tex))
    if has_tex:
        buf.write(exp_uvs.flatten().astype(np.float32).tobytes())
        buf.write(struct.pack("<I", len(tex_bytes)))
        buf.write(tex_bytes)

    buf.write(struct.pack("<I", 1 if hair_styles else 0))
    if hair_styles:
        buf.write(struct.pack("<I", len(hair_styles)))
        for (name, tx, ty, tz, sc) in hair_styles:
            nb = name.encode("ascii")
            buf.write(struct.pack("<I", len(nb)))
            buf.write(nb)
            buf.write(struct.pack("<ffffff", tx, ty, tz, sc, sc, sc))

    buf.write(struct.pack("<I", 1 if teeth_face_count else 0))
    if teeth_face_count:
        buf.write(struct.pack("<I", teeth_face_count))

    has_mouth = 1 if (mouth_upper_exp and mouth_lower_exp) else 0
    buf.write(struct.pack("<I", has_mouth))
    if has_mouth:
        for idx in mouth_upper_exp + mouth_lower_exp:
            buf.write(struct.pack("<I", int(idx)))

    return buf.getvalue()


EMOTION_LABELS = {
    0: "Surprise", 1: "Fear",      2: "Disgust",
    3: "Happiness", 4: "Sadness",  5: "Anger", 6: "Neutral",
}

_DECA_ENCODE_SCRIPT = """
import sys, os, json as _json
import numpy as _np, torch
sys.path.insert(0, '/DECAplus')
os.chdir('/DECAplus')
from decalib.deca import DECA
from decalib.datasets import datasets
from decalib.utils.config import cfg as deca_cfg

frm_dir, out_path = sys.argv[1], sys.argv[2]
deca_cfg.model.use_tex = False
deca_cfg.rasterizer_type = 'standard'
deca = DECA(config=deca_cfg, device='cuda')
td = datasets.TestData(frm_dir, iscrop=True, face_detector='fan', sample_step=1)

_KEYS = [('exp', 50), ('detail', 128), ('pose', 6), ('shape', 100), ('tex', 50)]

out = {}
for i in range(len(td)):
    name = td[i]['imagename']
    img = td[i]['image'].to('cuda')[None, ...]
    with torch.no_grad():
        cd = deca.encode(img)
    parts = []
    for k, dim in _KEYS:
        v = cd.get(k, cd.get(k + 'code'))
        v = _np.zeros(dim, _np.float32) if v is None else v[0].detach().cpu().numpy().ravel()
        if v.shape[0] < dim:
            v = _np.pad(v, (0, dim - v.shape[0]))
        parts.append(v[:dim].astype(_np.float32))
    out[name] = _np.concatenate(parts).tolist()
    if i % 40 == 0:
        print('[deca-encode] %d/%d' % (i + 1, len(td)), flush=True)

with open(out_path, 'w') as f:
    _json.dump(out, f)
print('[deca-encode] encoded %d of %d frames' % (len(out), len(td)))
"""

@app.function(
    image=deca_image,
    gpu="A10G",
    timeout=900,
    volumes={WEIGHTS_DIR: weights_vol},
)
def run_deca_encode(video_bytes: bytes) -> bytes:
    import io, os, shutil, subprocess, tempfile
    import cv2
    import numpy as np

    src_w = WEIGHTS_DIR / "deca"
    dst_w = Path("/DECAplus/data")
    if not (dst_w / "deca_model.tar").exists():
        print("Copying DECA weights from volume...")
        shutil.copytree(str(src_w), str(dst_w), dirs_exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        frm_dir = os.path.join(tmp, "frames")
        os.makedirs(frm_dir)

        buf_path = os.path.join(tmp, "driving.mp4")
        Path(buf_path).write_bytes(video_bytes)
        cap = cv2.VideoCapture(buf_path)
        n = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            cv2.imwrite(os.path.join(frm_dir, "f%06d.png" % n), bgr)
            n += 1
        cap.release()
        print(f"[deca-encode] {n} frames extracted")
        if n == 0:
            return b""

        script = os.path.join(tmp, "encode_only.py")
        Path(script).write_text(_DECA_ENCODE_SCRIPT)

        json_path = os.path.join(tmp, "codes.json")
        r = subprocess.run(["python", script, frm_dir, json_path],
                           capture_output=True, text=True)
        print(r.stdout[-3000:])
        if r.returncode != 0:
            print("[deca-encode] FAILED:", r.stderr[-3000:])
            return b""

        import json as _json
        raw = _json.loads(Path(json_path).read_text())
        if not raw:
            return b""

        arr = np.zeros((n, 334), np.float32)
        seen = np.zeros(n, bool)
        for name, vec in raw.items():
            try:
                idx = int(str(name).lstrip("f"))
            except ValueError:
                continue
            if 0 <= idx < n:
                arr[idx] = np.asarray(vec, np.float32)[:334]
                seen[idx] = True
        if not seen.any():
            return b""
        idx = np.where(seen, np.arange(n), 0)
        np.maximum.accumulate(idx, out=idx)
        first = int(np.argmax(seen))
        idx[:first] = first
        arr = arr[idx]
        print(f"[deca-encode] {int(seen.sum())}/{n} frames detected, gaps filled")

        out = io.BytesIO()
        np.save(out, arr)
        return out.getvalue()


@app.function(
    image=ma3d_image,
    gpu="A10G",
    timeout=600,
    volumes={WEIGHTS_DIR: weights_vol},
)
def run_emotion_detection(driving_bytes: bytes, params_npy: bytes = b"", norm: str = "clip",
                          ckpt: str = "", win_sec: float = 0.0, return_flow: bool = False,
                          seg_params: dict = None, return_frames: bool = False):
    import io, os, sys, shutil, tempfile
    import numpy as np
    import torch
    import torch.nn.functional as F
    import cv2
    from PIL import Image
    from torchvision import transforms
    from scipy.signal import savgol_filter

    ma3d_ckpt_dir = Path("/MA3D-Net/checkpoints")
    ma3d_ckpt_dir.mkdir(parents=True, exist_ok=True)

    CKPT_NAMES = ["raf_MA3D.pth", "ferplus_MA3D.pth", "caers_MA3D.pth", "cheofamo_MA3D.pth",
                  _MA3D_VIDEO_CKPT]
    if ckpt:
        CKPT_NAMES = [ckpt]
    chosen_ckpt = None
    for fname in CKPT_NAMES:
        src = WEIGHTS_DIR / "ma3d" / fname
        dst = ma3d_ckpt_dir / fname
        if src.exists():
            if not dst.exists():
                shutil.copy2(str(src), str(dst))
                print(f"Copied {fname}")
            chosen_ckpt = dst
            print(f"Using MA3D checkpoint: {fname}")
            break

    if chosen_ckpt is None:
        print("WARNING: No MA3D checkpoint found in volume. Returning empty emotion tags.")
        return json.dumps([])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sys.path.insert(0, "/MA3D-Net")
    os.chdir("/MA3D-Net")
    state = torch.load(str(chosen_ckpt), map_location=device)
    sd = state["model"] if "model" in state else state
    is_video = any(k.startswith("temporal.") for k in sd)
    if is_video:
        from models.MA3D_Video import MA3D_Video
        model = MA3D_Video(num_classes=7, use_3dmm=True,
                           temporal_module="transformer", freeze_backbone=True).to(device)
    else:
        from models.MA3D import MA3D
        model = MA3D(num_classes=7).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[Emotion] load_state_dict: {len(missing)} missing, {len(unexpected)} unexpected")
    model.eval()
    print(f"Loaded MA3D {'VIDEO' if is_video else 'per-frame'} checkpoint.")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    with tempfile.TemporaryDirectory() as tmp:
        drv_path = os.path.join(tmp, "driving.mp4")
        Path(drv_path).write_bytes(driving_bytes)

        cap = cv2.VideoCapture(drv_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        raw_frames = []
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            raw_frames.append(bgr)
        cap.release()

    T = len(raw_frames)
    print(f"[Emotion] {T} frames @ {fps:.1f} fps")
    if T == 0:
        return json.dumps([])

    FLOW_W, FLOW_H = 320, 240

    def _detect_face_bbox_flow():
        try:
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            rawH, rawW = raw_frames[0].shape[:2]
            sample_idx = np.linspace(0, T - 1, min(T, 20)).astype(int)
            boxes = []
            for si in sample_idx:
                gray = cv2.cvtColor(raw_frames[si], cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
                if len(faces):
                    boxes.append(max(faces, key=lambda b: b[2] * b[3]))
            if boxes:
                arr = np.array(boxes, dtype=np.float32)
                bx, by, bw, bh = np.median(arr, axis=0)
                sx, sy = FLOW_W / rawW, FLOW_H / rawH
                return (int(bx * sx), int(by * sy),
                        int((bx + bw) * sx), int((by + bh) * sy))
        except Exception as e:
            print(f"[Emotion] Face bbox detection failed, using center crop: {e}")
        return (int(FLOW_W * 0.20), int(FLOW_H * 0.10),
                int(FLOW_W * 0.80), int(FLOW_H * 0.95))

    fx0, fy0, fx1, fy1 = _detect_face_bbox_flow()
    fx0, fx1 = max(0, fx0), min(FLOW_W, fx1)
    fy0, fy1 = max(0, fy0), min(FLOW_H, fy1)
    fh = max(1, fy1 - fy0)
    _BANDS = {
        "brow":  (0.00, 0.22),
        "eye":   (0.22, 0.40),
        "nose":  (0.40, 0.58),
        "cheek": (0.58, 0.72),
        "mouth": (0.72, 1.00),
    }
    _band_rows = {
        name: (fy0 + int(t * fh), fy0 + int(b * fh))
        for name, (t, b) in _BANDS.items()
    }
    _REGION_ORDER = ["brow", "eye", "nose", "cheek", "mouth"]
    _EMO_REGION_W = {
        0: [0.148, 0.626, 0.039, 0.039, 0.148],
        1: [0.042, 0.042, 0.042, 0.042, 0.832],
        2: [0.040, 0.024, 0.024, 0.024, 0.888],
        3: [0.055, 0.022, 0.022, 0.359, 0.542],
        4: [0.034, 0.027, 0.027, 0.434, 0.478],
        5: [0.060, 0.025, 0.025, 0.025, 0.865],
        6: [0.200, 0.200, 0.200, 0.200, 0.200],
    }
    _SCORE_BANDS = ["mouth", "cheek", "brow", "eye"]
    print(f"[Emotion] Face bbox (flow space): x[{fx0}:{fx1}] y[{fy0}:{fy1}]")

    print("[Emotion] Computing optical flow...")
    flow_magnitudes = np.zeros(T, dtype=np.float32)
    region_flow = {name: np.zeros(T, dtype=np.float32) for name in _BANDS}
    for i in range(1, T):
        prev = cv2.resize(raw_frames[i - 1], (FLOW_W, FLOW_H))
        curr = cv2.resize(raw_frames[i],     (FLOW_W, FLOW_H))
        prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        if fy1 > fy0 and fx1 > fx0:
            flow_magnitudes[i] = float(mag[fy0:fy1, fx0:fx1].mean())
        else:
            flow_magnitudes[i] = float(mag.mean())
        for name, (ry0, ry1) in _band_rows.items():
            if ry1 > ry0 and fx1 > fx0:
                region_flow[name][i] = float(mag[ry0:ry1, fx0:fx1].mean())
    flow_magnitudes[0] = flow_magnitudes[1] if T > 1 else 0.0
    for name in _BANDS:
        if T > 1:
            region_flow[name][0] = region_flow[name][1]

    _region_norm = {}
    for name in _BANDS:
        _rmax = float(region_flow[name].max()) or 1.0
        _region_norm[name] = region_flow[name] / _rmax

    _region_global_max = max(
        float(region_flow[name].max()) for name in _SCORE_BANDS
    ) or 1.0

    sg_window = min(11, T if T % 2 == 1 else T - 1)
    sg_window = max(sg_window, 5)
    if T >= sg_window:
        flow_smooth = savgol_filter(flow_magnitudes, window_length=sg_window, polyorder=2)
        flow_smooth = np.clip(flow_smooth, 0, None).astype(np.float32)
    else:
        flow_smooth = flow_magnitudes.copy()

    flow_max  = float(flow_smooth.max())
    print(f"[Emotion] Flow range: 0 – {flow_max:.3f} px/frame (mean {flow_smooth.mean():.3f})")

    x3d_all = None
    if params_npy:
        try:
            arr = np.load(io.BytesIO(params_npy))
            if arr.ndim == 2 and arr.shape[1] == 334:
                if arr.shape[0] != T:
                    src = np.linspace(0, 1, arr.shape[0])
                    dst = np.linspace(0, 1, T)
                    arr = np.stack([np.interp(dst, src, arr[:, c]) for c in range(334)], 1)
                arr = arr.astype(np.float32)
                if norm == "clip":
                    mu, sd = arr.mean(0, keepdims=True), arr.std(0, keepdims=True)
                    arr = (arr - mu) / np.maximum(sd, 1e-6)
                elif norm not in ("none", ""):
                    st = np.load(norm)
                    arr = (arr - st["mean"].astype(np.float32)) / np.maximum(st["std"].astype(np.float32), 1e-6)
                x3d_all = torch.from_numpy(arr).to(device)
                print(f"[Emotion] 3DMM branch ON ({arr.shape}, norm={norm})")
            else:
                print(f"[Emotion] ignoring params of shape {arr.shape}; expected (T, 334)")
        except Exception as e:
            print(f"[Emotion] could not read 3DMM params ({e}); falling back to zeros")
    if x3d_all is None:
        print("[Emotion] 3DMM branch OFF (zeros) — FiLM modulation is constant")

    BATCH = 16
    all_probs = np.zeros((T, 7), dtype=np.float32)

    def _imgs(lo, hi):
        batch = [transform(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)))
                 for b in raw_frames[lo:hi]]
        return torch.stack(batch).to(device)

    def _x3d(lo, hi, n):
        return x3d_all[lo:hi] if x3d_all is not None else torch.zeros(n, 334, device=device)

    with torch.no_grad():
        if not is_video:
            for start in range(0, T, BATCH):
                end = min(start + BATCH, T)
                imgs_t = _imgs(start, end)
                logits, _, _ = model(imgs_t, _x3d(start, end, imgs_t.shape[0]))
                all_probs[start:end] = F.softmax(logits, dim=1).cpu().numpy()
        else:
            feats = torch.empty(T, 512, device=device)
            for start in range(0, T, BATCH):
                end = min(start + BATCH, T)
                imgs_t = _imgs(start, end)
                _, f, _ = model.backbone(imgs_t, _x3d(start, end, imgs_t.shape[0]))
                feats[start:end] = f

            _win = win_sec or _MA3D_VIDEO_WIN_SEC
            W = min(T, max(_MA3D_VIDEO_FRAMES, int(round(_win * fps))))
            H = max(1, int(round(_MA3D_VIDEO_HOP_SEC * fps)))
            starts = list(range(0, max(1, T - W + 1), H))
            if T > W and starts[-1] != T - W:
                starts.append(T - W)

            tri = 1.0 - np.abs(np.arange(W, dtype=np.float32) - (W - 1) / 2.0) / ((W - 1) / 2.0 + 1e-6)
            tri = np.maximum(tri, 0.05)[:, None]

            acc  = np.zeros((T, 7), np.float32)
            wsum = np.zeros((T, 1), np.float32)
            for st in starts:
                sel = np.clip(np.linspace(st, st + W - 1, _MA3D_VIDEO_FRAMES).astype(int), 0, T - 1)
                win = feats[torch.from_numpy(sel).to(device)][None]
                logits = model.head(model.temporal(win, None))
                p = F.softmax(logits, dim=1).cpu().numpy()[0]
                acc[st:st + W]  += p[None, :] * tri
                wsum[st:st + W] += tri
            all_probs = acc / np.maximum(wsum, 1e-6)
            print(f"[Emotion] video model: {len(starts)} windows of {W} frames, hop {H}")

    if T >= sg_window:
        smooth_probs = np.stack([
            savgol_filter(all_probs[:, c], window_length=sg_window, polyorder=3)
            for c in range(7)
        ], axis=1).clip(0, 1)
    else:
        smooth_probs = all_probs.copy()

    row_sums = smooth_probs.sum(axis=1, keepdims=True).clip(1e-8)
    smooth_probs = smooth_probs / row_sums

    frame_emotion = smooth_probs.argmax(axis=1)
    frame_conf    = smooth_probs.max(axis=1)

    NEUTRAL_ID  = 6
    _sp = _resolve_seg_params(seg_params)
    MIN_CONF    = _sp["min_conf"]
    EXPAND      = int(round(fps * _sp["lookahead_sec"]))
    W_CONF      = _sp["apex_w_conf"]
    W_STILL     = 1.0 - W_CONF
    print(f"[Emotion] segment params: {_sp}")

    segments = []
    t = 0
    while t < T:
        eid = int(frame_emotion[t])
        if eid == NEUTRAL_ID or frame_conf[t] <= MIN_CONF:
            t += 1
            continue

        end = t
        while end < T and frame_emotion[end] == eid and frame_conf[end] > MIN_CONF:
            end += 1

        if end > t:
            flow_median = float(np.median(flow_smooth))

            onset = t
            for k in range(1, min(EXPAND, t) + 1):
                if flow_smooth[t - k] > flow_median:
                    onset = t - k
                else:
                    break

            offset = end - 1
            for k in range(1, min(EXPAND, T - end) + 1):
                if flow_smooth[end - 1 + k] > flow_median:
                    offset = end - 1 + k
                else:
                    break

            seg_conf = frame_conf[onset:offset + 1]

            _w = _EMO_REGION_W.get(eid, _EMO_REGION_W[6])
            seg_wflow = np.zeros(offset + 1 - onset, dtype=np.float32)
            for _ri, _rn in enumerate(_REGION_ORDER):
                seg_wflow += _region_norm[_rn][onset:offset + 1] * _w[_ri]

            apex_score = seg_conf ** W_CONF * np.clip(1.0 - seg_wflow, 0.0, 1.0) ** W_STILL
            apex_local = int(apex_score.argmax())
            apex       = onset + apex_local

            conf_at_apex = float(frame_conf[apex])
            flow_at_apex = float(seg_wflow[apex_local])
            peak_conf    = float(seg_conf.max())

            if peak_conf >= 0.60 and flow_at_apex <= 0.35:
                quality = "ok"
            elif peak_conf >= 0.60:
                quality = "uncertain"
            else:
                quality = "low_conf"

            segments.append({
                "start":        onset,
                "end":          offset,
                "apex":         apex,
                "emotion_id":   eid,
                "emotion":      EMOTION_LABELS[eid],
                "confidence":   float(round(peak_conf, 4)),
                "apex_conf":    float(round(conf_at_apex, 4)),
                "apex_flow":    float(round(flow_at_apex, 4)),
                "quality_flag": quality,
            })

        t = end

    MERGE_GAP = int(fps * 0.5)
    merged = []
    for seg in segments:
        if (merged
                and merged[-1]["emotion_id"] == seg["emotion_id"]
                and seg["start"] - merged[-1]["end"] <= MERGE_GAP):
            prev = merged[-1]
            prev_score = prev["apex_conf"] ** W_CONF * max(0.0, 1.0 - prev["apex_flow"]) ** W_STILL
            curr_score = seg["apex_conf"]  ** W_CONF * max(0.0, 1.0 - seg["apex_flow"])  ** W_STILL
            if curr_score > prev_score:
                prev["apex"]      = seg["apex"]
                prev["apex_conf"] = seg["apex_conf"]
                prev["apex_flow"] = seg["apex_flow"]
            prev["end"]        = seg["end"]
            prev["confidence"] = max(prev["confidence"], seg["confidence"])
            if prev["confidence"] >= 0.60 and prev["apex_flow"] <= 0.35:
                prev["quality_flag"] = "ok"
            elif prev["confidence"] >= 0.60:
                prev["quality_flag"] = "uncertain"
            else:
                prev["quality_flag"] = "low_conf"
        else:
            merged.append(seg)
    segments = merged

    _n_before = len(segments)
    segments = _split_label_runs(segments, frame_conf, _region_norm, _EMO_REGION_W,
                                 _REGION_ORDER, fps, _sp, W_CONF, EMOTION_LABELS)
    if len(segments) != _n_before:
        print(f"[Emotion] motion-based split: {_n_before} → {len(segments)} segments")

    for s in segments:
        s["start_sec"] = round(s["start"] / fps, 4)
        s["end_sec"]   = round(s["end"]   / fps, 4)
        s["apex_sec"]  = round(s["apex"]  / fps, 4)
        lo, hi = s["start"], s["end"] + 1
        s["region_motion"] = {
            name: round(float(region_flow[name][lo:hi].mean()) / _region_global_max * 100.0, 1)
            for name in _SCORE_BANDS
        }

    print(f"[Emotion] Found {len(segments)} segments after merge (driving fps={fps:.1f})")
    for s in segments:
        print(f"  [{s['start']:4d}-{s['end']:4d}]  "
              f"{s['start_sec']:.2f}s–{s['end_sec']:.2f}s  "
              f"{s['emotion']:10s} {s['confidence']:.2f}  [{s['quality_flag']}]")

    if return_frames:
        return json.dumps({
            "fps": float(fps), "n_frames": int(T), "segments": segments,
            "smooth_probs": [[round(float(x), 5) for x in row] for row in smooth_probs],
            "flow_smooth": [round(float(x), 6) for x in flow_smooth],
            "region_norm": {k: [round(float(x), 5) for x in v] for k, v in _region_norm.items()},
            "region_weights": {str(k): list(v) for k, v in _EMO_REGION_W.items()},
            "region_order": list(_REGION_ORDER),
        })

    if return_flow:
        flow_payload = {
            "fps": float(fps),
            "n_frames": int(T),
            "bands": {k: list(v) for k, v in _BANDS.items()},
            "region_flow": {
                name: [round(float(x), 5) for x in region_flow[name]]
                for name in _BANDS
            },
        }
        print(f"[Emotion] Xuất kèm đường cong flow 2D: {T} frame × {len(_BANDS)} dải")
        return json.dumps(segments), json.dumps(flow_payload)

    return json.dumps(segments)


@app.function(image=base_image, timeout=120)
def run_performance_scoring(
    teacher_segments_json: str,
    student_segments_json: str,
    teacher_expcode_json: str = "{}",
) -> str:
    import json
    import numpy as np

    teacher_segs   = json.loads(teacher_segments_json)
    student_segs   = json.loads(student_segments_json)
    teacher_expcode = json.loads(teacher_expcode_json) if teacher_expcode_json else {}

    MAX_TIME_DELTA = 3.0

    def _region_scores(expcode_dict):
        if not expcode_dict:
            return None
        arr = np.array(list(expcode_dict.values()), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 12:
            return None
        return {
            "mouth": round(float(np.linalg.norm(arr[:, 0:3].mean(axis=0))), 4),
            "cheek": round(float(np.linalg.norm(arr[:, 3:6].mean(axis=0))), 4),
            "brow":  round(float(np.linalg.norm(arr[:, 6:9].mean(axis=0))), 4),
            "eye":   round(float(np.linalg.norm(arr[:, 9:12].mean(axis=0))), 4),
        }

    matched            = []
    unmatched_teacher  = []
    used_student       = set()

    for t_seg in teacher_segs:
        t_apex = t_seg.get("apex_sec", (t_seg["start_sec"] + t_seg["end_sec"]) / 2)
        best       = None
        best_score = float("inf")

        for j, s_seg in enumerate(student_segs):
            if j in used_student:
                continue
            s_apex   = s_seg.get("apex_sec", (s_seg["start_sec"] + s_seg["end_sec"]) / 2)
            dt       = abs(s_apex - t_apex)
            if dt > MAX_TIME_DELTA:
                continue
            same_emo = t_seg.get("emotion") == s_seg.get("emotion")
            score    = dt - (1.0 if same_emo else 0.0)
            if score < best_score:
                best_score = score
                best = (j, s_seg, dt, same_emo)

        if best:
            j, s_seg, dt, same_emo = best
            used_student.add(j)
            timing   = round(max(0.0, 1.0 - dt / MAX_TIME_DELTA), 3)
            emo_sc   = 1.0 if same_emo else 0.0
            combined = round(0.6 * emo_sc + 0.4 * timing, 3)
            t_rm = t_seg.get("region_motion")
            s_rm = s_seg.get("region_motion")
            region_compare = None
            if t_rm and s_rm:
                region_compare = {
                    r: {"teacher": t_rm.get(r, 0.0), "student": s_rm.get(r, 0.0)}
                    for r in ("mouth", "cheek", "brow", "eye")
                }
            matched.append({
                "teacher_seg":   t_seg,
                "student_seg":   s_seg,
                "emotion_match": same_emo,
                "time_delta_sec": round(dt, 2),
                "timing_score":  timing,
                "emotion_score": emo_sc,
                "combined_score": combined,
                "region_compare": region_compare,
                "feedback": (
                    "Good match — expression and timing aligned."
                    if same_emo and timing >= 0.7
                    else (
                        f"Emotion mismatch (teacher={t_seg.get('emotion')}, student={s_seg.get('emotion')}), timing offset {dt:.1f}s."
                        if not same_emo
                        else f"Emotion matched but timing offset {dt:.1f}s."
                    )
                ),
            })
        else:
            unmatched_teacher.append(t_seg)

    unmatched_student = [s for j, s in enumerate(student_segs) if j not in used_student]

    n_t      = len(teacher_segs)
    n_m      = len(matched)
    coverage = n_m / n_t if n_t > 0 else 0.0
    emo_rate = (sum(1 for m in matched if m["emotion_match"]) / n_m) if n_m else 0.0
    avg_timing   = (sum(m["timing_score"]   for m in matched) / n_m) if n_m else 0.0
    avg_combined = (sum(m["combined_score"] for m in matched) / n_m) if n_m else 0.0
    overall      = round(0.5 * avg_combined + 0.5 * coverage, 3)

    print(f"[Scoring] {n_m}/{n_t} matched, emotion_rate={emo_rate:.2f}, overall={overall:.3f}")

    return json.dumps({
        "matched":            matched,
        "unmatched_teacher":  unmatched_teacher,
        "unmatched_student":  unmatched_student,
        "summary": {
            "n_teacher_segments":  n_t,
            "n_student_segments":  len(student_segs),
            "n_matched":           n_m,
            "n_unmatched_teacher": len(unmatched_teacher),
            "n_unmatched_student": len(unmatched_student),
            "emotion_match_rate":  round(emo_rate, 3),
            "avg_timing_score":    round(avg_timing, 3),
            "coverage":            round(coverage, 3),
            "overall_score":       overall,
        },
        "teacher_region_scores": _region_scores(teacher_expcode),
    })


face_flow_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["ffmpeg", "libgl1", "libglib2.0-0"])
    .pip_install(["numpy", "opencv-python-headless==4.10.0.84", "fastapi", "python-multipart"])
)


@app.function(image=face_flow_image, timeout=900)
def run_face_flow(video_bytes: bytes) -> str:
    import json, os, tempfile
    import cv2
    import numpy as np

    BANDS = {"brow": (0.00, 0.22), "eye": (0.22, 0.40), "nose": (0.40, 0.58),
             "cheek": (0.58, 0.72), "mouth": (0.72, 1.00)}
    S = 256
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "v.mp4")
        with open(path, "wb") as f:
            f.write(video_bytes)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        stride = max(1, int(np.floor(fps / 25.0 + 0.5)))
        frames, i = [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                h, w = fr.shape[:2]
                if max(h, w) > 960:
                    sc = 960.0 / max(h, w)
                    fr = cv2.resize(fr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            i += 1
        cap.release()
    T = len(frames)
    eff_fps = fps / stride
    if T < 2:
        return json.dumps({"fps": eff_fps, "n_frames": T, "bands": {b: [0.0] * T for b in BANDS},
                           "valid": [0] * T})

    H, W = frames[0].shape
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    step = max(1, int(round(0.4 * eff_fps)))
    keys, boxes = [], []
    for k in range(0, T, step):
        faces = casc.detectMultiScale(frames[k], 1.1, 5, minSize=(int(0.12 * min(H, W)),) * 2)
        if len(faces):
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            keys.append(k)
            boxes.append((x + w / 2, y + h / 2, max(w, h)))
    if keys:
        boxes = np.array(boxes, np.float64)
        t_all = np.arange(T)
        cx, cy, sz = (np.interp(t_all, keys, boxes[:, j]) for j in range(3))
        ker = np.ones(int(eff_fps)) / int(eff_fps)
        pad = lambda a: np.pad(a, (len(ker) // 2, len(ker) - 1 - len(ker) // 2), mode="edge")
        cx, cy, sz = (np.convolve(pad(a), ker, mode="valid") for a in (cx, cy, sz))
    else:
        cx, cy, sz = (np.full(T, W / 2.0), np.full(T, H / 2.0), np.full(T, 0.6 * min(H, W)))
    print(f"[Flow] {T} frames @ {eff_fps:.1f} fps, face found in {len(keys)} of {len(range(0, T, step))} probes")
    found = set(keys)
    probes = list(range(0, T, step))
    valid = [int(probes[min(len(probes) - 1, int(round(k / step)))] in found) for k in range(T)]

    def crop(k):
        half = 0.62 * sz[k]
        src = np.float32([[cx[k] - half, cy[k] - half], [cx[k] + half, cy[k] - half], [cx[k] - half, cy[k] + half]])
        dst = np.float32([[0, 0], [S, 0], [0, S]])
        return cv2.warpAffine(frames[k], cv2.getAffineTransform(src, dst), (S, S), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    m0, m1 = int(S * (0.5 - 0.5 / 1.24)), int(S * (0.5 + 0.5 / 1.24))
    rows = {b: (m0 + int(t * (m1 - m0)), m0 + int(u * (m1 - m0))) for b, (t, u) in BANDS.items()}
    out = {b: np.zeros(T, np.float32) for b in BANDS}
    prev = crop(0)
    for k in range(1, T):
        cur = crop(k)
        fl = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        face = fl[m0:m1, m0:m1].reshape(-1, 2)
        fl = fl - np.median(face, axis=0)[None, None, :]
        mag = np.linalg.norm(fl, axis=2)
        for b, (r0, r1) in rows.items():
            out[b][k] = float(mag[r0:r1, m0:m1].mean())
        prev = cur
    for b in BANDS:
        out[b][0] = out[b][1]
    return json.dumps({"fps": eff_fps, "n_frames": T,
                       "bands": {b: [round(float(v), 4) for v in out[b]] for b in BANDS},
                       "valid": valid})


@app.function(image=scoring_image, timeout=60)
def scoring_param_defaults() -> str:
    import json, sys
    sys.path.insert(0, "/pkg")
    from scoring3d.performance import DEFAULT_PARAMS
    return json.dumps(DEFAULT_PARAMS)


@app.function(image=scoring_image, timeout=600, volumes={WEIGHTS_DIR: weights_vol})
def run_expression_scoring(
    teacher_codes_json: str,
    student_codes_json: str,
    teacher_segments_json: str,
    student_segments_json: str,
    teacher_flow_json: str = "",
    student_flow_json: str = "",
    params_json: str = "",
) -> str:
    import json, sys
    sys.path.insert(0, "/pkg")
    from scoring3d import FlameNumpy, build_regions, score_expression

    t_codes = json.loads(teacher_codes_json or "{}")
    s_codes = json.loads(student_codes_json or "{}")
    t_segs = json.loads(teacher_segments_json or "[]")
    s_segs = json.loads(student_segments_json or "[]")

    flame = regions = None
    if t_codes and s_codes:
        weights_vol.reload()
        npz = WEIGHTS_DIR / "deca" / "flame_numpy.npz"
        if npz.exists():
            flame = FlameNumpy(str(npz))
            regions = build_regions(flame)
        else:
            print("[Expr] thiếu flame_numpy.npz — chấm không có chất lượng 3D")

    try:
        t_flow = json.loads(teacher_flow_json) if teacher_flow_json else None
        s_flow = json.loads(student_flow_json) if student_flow_json else None
        prm = json.loads(params_json) if params_json else None
        out = score_expression(t_segs, s_segs, flame, regions, t_codes, s_codes, t_flow, s_flow, prm)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json.dumps({"error": f"{type(e).__name__}: {str(e)[:300]}"})

    sm = out["summary"]
    g3 = (out.get("geometry3d") or {}).get("summary") or {}
    print(f"[Expr] Q2D={sm.get('score')} coverage={sm.get('coverage')} P={sm.get('precision')} "
          f"offset={sm.get('offset_sec')}s counts={sm.get('counts')} | "
          f"Q3D={g3.get('score')} counts={g3.get('counts')}")
    return json.dumps(out)


@app.function(
    image=scoring_image,
    timeout=600,
    volumes={WEIGHTS_DIR: weights_vol},
)
def run_scoring_3d(
    teacher_codes_json: str,
    student_codes_json: str,
    teacher_segments_json: str,
    student_segments_json: str,
) -> str:
    import json, sys
    sys.path.insert(0, "/pkg")
    from scoring3d import score_performance_3d

    weights_vol.reload()
    npz = WEIGHTS_DIR / "deca" / "flame_numpy.npz"
    if not npz.exists():
        return json.dumps({
            "error": "thiếu flame_numpy.npz — chạy: "
                     "modal run backend/modal_app.py::export_flame_npz"
        })

    try:
        out = score_performance_3d(
            str(npz),
            json.loads(teacher_codes_json or "{}"),
            json.loads(student_codes_json or "{}"),
            json.loads(teacher_segments_json or "[]"),
            json.loads(student_segments_json or "[]"),
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json.dumps({"error": f"{type(e).__name__}: {str(e)[:300]}"})

    if "summary" in out:
        sm = out["summary"]
        print(f"[3D] {sm['n_scored']}/{sm['n_teacher_segments']} đoạn chấm được | "
              f"hướng={sm['avg_direction']} cường độ={sm['avg_intensity']} "
              f"động học={sm['avg_dynamics']} tư thế={sm['avg_head_pose']} | "
              f"cuối={sm['final_score']}")
    return json.dumps(out)


@app.function(
    image=scoring_image,
    timeout=600,
    volumes={WEIGHTS_DIR: weights_vol},
)
def run_validation_2d3d(codes_json: str, flow_json: str) -> str:
    import json, sys
    sys.path.insert(0, "/pkg")
    from scoring3d import validate_2d_vs_3d

    weights_vol.reload()
    npz = WEIGHTS_DIR / "deca" / "flame_numpy.npz"
    if not npz.exists():
        return json.dumps({
            "error": "thiếu flame_numpy.npz — chạy: "
                     "modal run backend/modal_app.py::export_flame_npz"
        })

    try:
        out = validate_2d_vs_3d(
            str(npz),
            json.loads(codes_json or "{}"),
            json.loads(flow_json or "{}"),
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json.dumps({"error": f"{type(e).__name__}: {str(e)[:300]}"})

    if "headline" in out:
        h = out["headline"]
        print(f"[Validate] {h['stratum']}: rho={h['pooled_spearman']} "
              f"(n={h['n_frames']} frame)")
        print(f"[Validate] theo vung: {h.get('per_region')}")
    elif "error" in out:
        print(f"[Validate] {out['error']}")
    return json.dumps(out)


@app.function(image=identity_image, gpu="A10G", timeout=180, volumes={WEIGHTS_DIR: weights_vol})
def run_identity_scoring(source_bytes: bytes, lp_video_bytes: bytes) -> str:
    import cv2, numpy as np, json, tempfile, os
    from pathlib import Path

    THRESH_HIGH      = 0.70
    THRESH_SAME      = 0.50
    THRESH_LIKELY    = 0.28
    THRESH_UNCERTAIN = 0.10
    MAX_SAMPLES      = 30
    THRESH_MAP = [
        (THRESH_HIGH,      "same_identity_high"),
        (THRESH_SAME,      "same_identity"),
        (THRESH_LIKELY,    "likely_same"),
        (THRESH_UNCERTAIN, "uncertain"),
    ]

    import insightface
    from insightface.app import FaceAnalysis
    face_app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    face_app.prepare(ctx_id=0, det_size=(640, 640))

    def _embed(bgr):
        faces = face_app.get(bgr)
        if not faces:
            return None
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        e = f.normed_embedding
        return e / (np.linalg.norm(e) + 1e-8)

    def _verdict(sim):
        for thr, verd in THRESH_MAP:
            if sim >= thr:
                return verd
        return "different_identity"

    src_arr = np.frombuffer(source_bytes, np.uint8)
    src_bgr = cv2.imdecode(src_arr, cv2.IMREAD_COLOR)
    src_emb = _embed(src_bgr)
    if src_emb is None:
        return json.dumps({"error": "No face detected in source image", "pairwise": [], "summary": {}})

    with tempfile.TemporaryDirectory() as tmp:
        vid = os.path.join(tmp, "lp.mp4")
        Path(vid).write_bytes(lp_video_bytes)
        cap = cv2.VideoCapture(vid)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            while cap.grab():
                total += 1
            cap.release()
            cap = cv2.VideoCapture(vid)
        n = min(MAX_SAMPLES, total)
        wanted = set(np.linspace(0, total - 1, n).round().astype(int).tolist()) if n else set()
        selected = []
        idx = 0
        while wanted and idx <= max(wanted):
            if not cap.grab():
                break
            if idx in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    selected.append((idx, frame))
            idx += 1
        cap.release()

    if not selected:
        return json.dumps({"error": "Empty video", "pairwise": [], "summary": {}})

    pairwise = []
    for fi, frame_bgr in selected:
        emb = _embed(frame_bgr)
        if emb is None:
            pairwise.append({"frame_idx": fi, "similarity": None, "verdict": "no_face",
                             "note": "No face detected", "output_path": f"frame_{fi:05d}"})
            continue
        sim = float(np.dot(src_emb, emb))
        pairwise.append({"frame_idx": fi, "similarity": round(sim, 4),
                         "verdict": _verdict(sim), "note": f"t={fi / fps:.1f}s",
                         "output_path": f"frame_{fi:05d}"})

    valid = [p["similarity"] for p in pairwise if p["similarity"] is not None]
    if not valid:
        return json.dumps({"error": "No valid embeddings", "pairwise": pairwise, "summary": {}})

    mean_sim = sum(valid) / len(valid)
    print(f"[Identity] mean={mean_sim:.4f} max={max(valid):.4f} n={len(valid)}")

    return json.dumps({
        "pairwise": pairwise,
        "summary": {
            "max_similarity":    round(max(valid), 4),
            "mean_similarity":   round(mean_sim, 4),
            "min_similarity":    round(min(valid), 4),
            "n_frames_evaluated": len(valid),
            "overall_verdict":   _verdict(mean_sim),
        },
        "source_path": "source",
        "backend":     "InsightFace buffalo_l (ArcFace R100)",
    })


@app.function(image=video_util_image, timeout=900)
def split_video_chunks(job_id: str, video_bytes: bytes,
                       seconds: int = VIDEO_CHUNK_SECONDS):
    import os, subprocess, tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "input.mp4")
        pattern = os.path.join(tmp, "chunk_%04d.mp4")
        Path(src).write_bytes(video_bytes)
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", src,
            "-map", "0:v:0", "-an", "-vf", "fps=25",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-force_key_frames", f"expr:gte(t,n_forced*{int(seconds)})",
            "-f", "segment", "-segment_time", str(int(seconds)),
            "-reset_timestamps", "1", pattern,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=840)
        if r.returncode != 0:
            raise RuntimeError(f"Video chunking failed: {r.stderr[-2000:]}")
        paths = sorted(Path(tmp).glob("chunk_*.mp4"))
        if not paths:
            raise RuntimeError("Video chunking produced no segments")

        anchor = os.path.join(tmp, "anchor.mp4")
        r = subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-an",
            "-vf", "fps=25", "-frames:v", "1",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", anchor,
        ], capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"Anchor frame failed: {r.stderr[-1500:]}")
        for index, path in enumerate(paths):
            results[f"input_chunk_{job_id}_{index}"] = path.read_bytes()
            anchored = path.with_name(path.stem + "_anchored.mp4")
            r = subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-i", anchor, "-i", str(path),
                "-filter_complex",
                "[0:v]fps=25,setsar=1,format=yuv420p[a];[1:v]fps=25,setsar=1,format=yuv420p[b];"
                "[a][b]concat=n=2:v=1:a=0[v]",
                "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                str(anchored),
            ], capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                raise RuntimeError(f"Anchoring chunk {index} failed: {r.stderr[-1500:]}")
            results[f"lp_input_chunk_{job_id}_{index}"] = anchored.read_bytes()
        print(f"[Chunks] {len(paths)} segments x ~{seconds}s (anchored to frame 0 for LP)")
        return len(paths)


def _chunk_offsets(chunk_codes, fps=25.0, chunk_seconds=VIDEO_CHUNK_SECONDS):
    out, t = [], 0.0
    for c in chunk_codes:
        out.append(t)
        n = len((c or {}).get("exp") or [])
        t += n / fps if n else float(chunk_seconds)
    return out


def _concat_codes(chunk_codes, fps=25.0):
    import numpy as np
    parts = [c for c in chunk_codes if c and c.get("exp")]
    if not parts:
        return {}
    shapes = np.array([c["shape"] for c in parts if c.get("shape")], np.float64)
    out = {"names": [], "exp": [], "pose": [], "fps": float(fps),
           "shape": [round(float(x), 6) for x in np.median(shapes, axis=0)] if len(shapes) else []}
    for i, c in enumerate(chunk_codes):
        if not c or not c.get("exp"):
            continue
        out["names"] += [f"c{i:03d}_{n}" for n in c.get("names", [""] * len(c["exp"]))]
        out["exp"] += c["exp"]
        out["pose"] += c.get("pose", [])
    return out


def _concat_flow(chunk_flows):
    parts = [f for f in chunk_flows if f and f.get("bands")]
    if not parts:
        return {}
    bands = {b: [] for b in parts[0]["bands"]}
    valid = []
    for f in parts:
        n = int(f.get("n_frames") or len(next(iter(f["bands"].values()))))
        for b in bands:
            bands[b] += list(f["bands"].get(b, [0.0] * n))
        valid += list(f.get("valid") or [1] * n)
    return {"fps": float(parts[0].get("fps") or 25.0), "n_frames": len(valid),
            "bands": bands, "valid": valid}


def _concat_segments(chunk_segments, offsets, fps=25.0):
    out = []
    for segs, off in zip(chunk_segments, offsets):
        df = int(round(off * fps))
        for s in segs or []:
            s = dict(s)
            for k in ("start", "end", "apex"):
                if s.get(k) is not None:
                    s[k] = int(s[k]) + df
            for k in ("start_sec", "end_sec", "apex_sec"):
                if s.get(k) is not None:
                    s[k] = round(float(s[k]) + off, 4)
            out.append(s)
    return out


@app.function(image=base_image, timeout=1500)
def run_mesh_chunk(source_bytes: bytes, video_bytes: bytes, chunk_index: int,
                   lp_video_bytes: bytes = b"", seg_params: dict = None):
    import json, time

    t0 = time.time()
    tm = {}
    if lp_video_bytes:
        lp_call = run_liveportrait.spawn(source_bytes, lp_video_bytes, 1)
    else:
        lp_call = run_liveportrait.spawn(source_bytes, video_bytes)
    frames_zip, lp_video = lp_call.get()
    tm["reenactment_s"] = round(time.time() - t0, 2)
    expr_video = lp_video or video_bytes
    enc_call = run_deca_encode.spawn(expr_video) if _EMOTION_USE_3DMM else None
    flow_call = run_face_flow.spawn(expr_video)
    t1 = time.time()
    try:
        gaze_json = run_gaze.remote(frames_zip)
    except Exception as exc:
        print(f"[Chunk {chunk_index}] gaze estimation failed (eyes stay neutral): {exc}")
        gaze_json = ""
    bin_data, codes_json = run_deca.remote(frames_zip, source_bytes=source_bytes, return_codes=True,
                                           gaze_json=gaze_json)
    tm["reconstruction_s"] = round(time.time() - t1, 2)

    params = b""
    if enc_call is not None:
        try:
            params = enc_call.get() or b""
        except Exception as exc:
            print(f"[Chunk {chunk_index}] DECA encode failed; emotion uses zeros: {exc}")
    t2 = time.time()
    try:
        emotion_json = run_emotion_detection.remote(
            expr_video, params, _EMOTION_3DMM_NORM, seg_params=seg_params)
    except Exception as exc:
        print(f"[Chunk {chunk_index}] emotion failed (non-fatal): {exc}")
        emotion_json = json.dumps([])
    tm["expression_analysis_s"] = round(time.time() - t2, 2)
    try:
        flow_json = flow_call.get()
    except Exception as exc:
        print(f"[Chunk {chunk_index}] face flow failed (non-fatal): {exc}")
        flow_json = ""
    tm["chunk_total_s"] = round(time.time() - t0, 2)
    print(f"[Chunk {chunk_index}] timings {tm}")
    return bin_data, lp_video, emotion_json, tm, codes_json, flow_json


@app.function(image=video_util_image, timeout=600)
def concat_video_chunks(parts: list[bytes]):
    import os, subprocess, tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        lines = []
        for index, data in enumerate(parts):
            path = Path(tmp) / f"part_{index:04d}.mp4"
            path.write_bytes(data)
            lines.append(f"file '{path.as_posix()}'")
        manifest = Path(tmp) / "parts.txt"
        manifest.write_text("\n".join(lines), encoding="utf-8")
        output = Path(tmp) / "complete.mp4"
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
             "-i", str(manifest), "-c", "copy", "-movflags", "+faststart",
             str(output)],
            capture_output=True, text=True, timeout=540,
        )
        if r.returncode != 0 or not output.exists():
            raise RuntimeError(f"LP preview concatenation failed: {r.stderr[-1500:]}")
        return output.read_bytes()


@app.function(image=base_image, timeout=3600)
def run_deferred_video_evaluation(job_id: str, student_bytes: bytes, params: dict = None):
    import json, time

    seg_params, scoring_params_json = _split_params(params)
    t_eval0 = time.time()
    ev_t = {}

    def _result_or(call, fallback, label):
        try:
            return call.get()
        except Exception as exc:
            print(f"[Eval:{job_id}] {label} failed (non-fatal): {exc}")
            return fallback
        finally:
            ev_t.setdefault(label, round(time.time() - t_eval0, 2))

    try:
        vr = json.loads(results[f"vr_{job_id}"])
        try:
            payload = json.loads(evaluations[job_id])
        except KeyError:
            payload = {}
        payload.pop("error", None)

        student_params_call = run_deca_encode.spawn(student_bytes) if _EMOTION_USE_3DMM else None
        student_codes_call = run_deca_codes.spawn(student_bytes)
        student_flow_call = run_face_flow.spawn(student_bytes)
        student_gaze_call = run_gaze.spawn(video_bytes=student_bytes)
        student_params = (_result_or(student_params_call, b"", "practice DECA parameters")
                          if student_params_call is not None else b"")
        student_emotion_call = run_emotion_detection.spawn(
            student_bytes, student_params, _EMOTION_3DMM_NORM, seg_params=seg_params)

        teacher_codes_json = json.dumps(vr.get("codes") or {})
        teacher_segments_json = json.dumps(vr.get("segments") or [])
        teacher_flow_json = json.dumps(vr["flow"]) if vr.get("flow") else ""
        student_codes_json = _result_or(student_codes_call, "{}", "practice FLAME parameters")
        student_segments_json = _result_or(student_emotion_call, "[]", "practice emotion")
        student_flow_json = _result_or(student_flow_call, "", "practice face flow")

        codes[job_id] = json.dumps({
            "teacher": vr.get("codes") or {},
            "student": json.loads(student_codes_json or "{}"),
        })
        results[f"gaze_p_{job_id}"] = _result_or(student_gaze_call, "{}", "practice gaze")
        evaluations[f"inputs_{job_id}"] = json.dumps({
            "teacher_segments": teacher_segments_json, "student_segments": student_segments_json,
            "teacher_flow": teacher_flow_json, "student_flow": student_flow_json,
        })

        t_score0 = time.time()
        try:
            payload["expression"] = json.loads(run_expression_scoring.remote(
                teacher_codes_json, student_codes_json,
                teacher_segments_json, student_segments_json,
                teacher_flow_json, student_flow_json, scoring_params_json))
            ev_t["2D+3D scoring (own duration)"] = round(time.time() - t_score0, 2)
        except Exception as e_expr:
            print(f"[Eval:{job_id}] expression scoring failed (non-fatal): {e_expr}")
            payload["expression"] = {"error": str(e_expr)[:300]}
        ev_t["evaluation_total_s"] = round(time.time() - t_eval0, 2)
        payload["timings"] = ev_t
        payload["params"] = params or {}
        payload["evaluation_pending"] = False
        evaluations[job_id] = json.dumps(payload)
        print(f"[Eval:{job_id}] practice assessment saved; timings {ev_t}")
    except Exception as exc:
        try:
            payload = json.loads(evaluations[job_id])
        except Exception:
            payload = {}
        payload.update(error=str(exc)[:500], evaluation_pending=False)
        evaluations[job_id] = json.dumps(payload)
        print(f"[Eval:{job_id}] practice assessment failed: {exc}")
    finally:
        try:
            st = dict(jobs[job_id])
            st.setdefault("timings", {})["evaluation"] = ev_t
            st["evaluation_pending"] = False
            jobs[job_id] = st
        except Exception:
            pass


@app.function(image=base_image, timeout=7200)
def run_chunked_pipeline(job_id: str, source_bytes: bytes, driving_bytes: bytes,
                         student_bytes: bytes = b"", params: dict = None):
    import concurrent.futures, time

    seg_params, _ = _split_params(params)
    t_job0 = time.time()
    timings = {"chunks": {}}
    try:
        jobs[job_id] = {
            "status": "processing", "stage": "Splitting video...", "progress": 3,
            "chunked": True, "ready_chunks": [], "completed_chunks": 0,
        }
        total = split_video_chunks.remote(
            job_id, driving_bytes, VIDEO_CHUNK_SECONDS)
        timings["split_s"] = round(time.time() - t_job0, 2)
        ready = []
        jobs[job_id] = {
            "status": "processing", "stage": f"Processing 0/{total} chunks",
            "progress": 5, "chunked": True, "total_chunks": total,
            "completed_chunks": 0, "ready_chunks": [],
            "evaluation_deferred": bool(student_bytes),
        }

        for start in range(0, total, VIDEO_CHUNK_PARALLELISM):
            batch = []
            for idx in range(start, min(start + VIDEO_CHUNK_PARALLELISM, total)):
                chunk_bytes = results[f"input_chunk_{job_id}_{idx}"]
                try:
                    lp_bytes = results[f"lp_input_chunk_{job_id}_{idx}"]
                except KeyError:
                    lp_bytes = b""
                batch.append((idx, run_mesh_chunk.spawn(source_bytes, chunk_bytes, idx, lp_bytes,
                                                        seg_params)))

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as pool:
                waiting = {pool.submit(call.get): idx for idx, call in batch}
                for future in concurrent.futures.as_completed(waiting):
                    idx = waiting[future]
                    res = future.result()
                    bin_data, lp_video, emotion_json = res[:3]
                    if len(res) > 3:
                        timings["chunks"][str(idx)] = res[3]
                    if len(res) > 5:
                        results[f"codes_chunk_{job_id}_{idx}"] = res[4] or "{}"
                        results[f"flow_chunk_{job_id}_{idx}"] = res[5] or "{}"
                    if "first_chunk_ready_s" not in timings:
                        timings["first_chunk_ready_s"] = round(time.time() - t_job0, 2)
                    results[f"chunk_{job_id}_{idx}"] = bin_data
                    results[f"lp_chunk_{job_id}_{idx}"] = lp_video
                    emotions[f"chunk_{job_id}_{idx}"] = emotion_json
                    for key in (f"input_chunk_{job_id}_{idx}", f"lp_input_chunk_{job_id}_{idx}"):
                        try:
                            results.pop(key)
                        except Exception:
                            pass
                    ready.append(idx)
                    ready.sort()
                    done = len(ready)
                    jobs[job_id] = {
                        "status": "processing",
                        "stage": f"3D chunks ready: {done}/{total}",
                        "progress": min(99, 5 + int(94 * done / total)),
                        "chunked": True, "total_chunks": total,
                        "completed_chunks": done, "ready_chunks": ready,
                        "lp_ready_chunks": ready,
                        "evaluation_deferred": bool(student_bytes),
                        "timings": timings,
                    }

        lp_parts = [results[f"lp_chunk_{job_id}_{i}"] for i in range(total)]
        t_cat = time.time()
        results[f"lp_{job_id}"] = concat_video_chunks.remote(lp_parts)
        timings["concat_s"] = round(time.time() - t_cat, 2)

        def _load(key, default):
            try:
                return json.loads(results[key] or "null") or default
            except Exception:
                return default
        ch_codes = [_load(f"codes_chunk_{job_id}_{i}", {}) for i in range(total)]
        ch_flows = [_load(f"flow_chunk_{job_id}_{i}", {}) for i in range(total)]
        ch_segs = [json.loads(emotions[f"chunk_{job_id}_{i}"] or "[]") for i in range(total)]
        offsets = _chunk_offsets(ch_codes)
        results[f"vr_{job_id}"] = json.dumps({
            "codes": _concat_codes(ch_codes),
            "flow": _concat_flow(ch_flows),
            "segments": _concat_segments(ch_segs, offsets),
            "chunk_offsets_sec": offsets,
        })

        t_id = time.time()
        try:
            identity = json.loads(run_identity_scoring.remote(source_bytes, results[f"lp_{job_id}"]))
        except Exception as exc:
            print(f"[Pipeline:{job_id}] identity assessment failed (non-fatal): {exc}")
            identity = {"error": str(exc)[:300]}
        timings["identity_s"] = round(time.time() - t_id, 2)
        evaluations[job_id] = json.dumps({"identity": identity,
                                          "evaluation_pending": bool(student_bytes)})
        timings["instructional_model_total_s"] = round(time.time() - t_job0, 2)
        timings["n_chunks"] = total
        timings["chunk_seconds"] = VIDEO_CHUNK_SECONDS
        timings["chunk_parallelism"] = VIDEO_CHUNK_PARALLELISM
        print(f"[Pipeline:{job_id}] timings {json.dumps(timings)}")

        has_eval = bool(student_bytes)
        jobs[job_id] = {
            "status": "done", "stage": "Complete", "progress": 100,
            "chunked": True, "total_chunks": total,
            "completed_chunks": total, "ready_chunks": list(range(total)),
            "lp_ready_chunks": list(range(total)),
            "lp_ready": True,
            "evaluation_deferred": has_eval,
            "evaluation_pending": has_eval,
            "timings": timings,
            "params": params or {},
        }
        if has_eval:
            run_deferred_video_evaluation.spawn(job_id, student_bytes, params)
    except Exception as exc:
        jobs[job_id] = {
            "status": "error", "message": str(exc)[:500], "chunked": True,
        }


@app.function(image=base_image, timeout=1800)
def run_pipeline(job_id: str, source_bytes: bytes, driving_bytes: bytes, student_bytes: bytes = b"",
                 params: dict = None):
    seg_params, scoring_params_json = _split_params(params)
    mesh_published = False
    try:
        has_eval = bool(student_bytes)
        jobs[job_id] = {"status": "processing", "stage": "LivePortrait animating...", "progress": 5}

        lp_call = run_liveportrait.spawn(source_bytes, driving_bytes)

        enc_calls = {}
        if _EMOTION_USE_3DMM:
            enc_calls["teacher"] = run_deca_encode.spawn(driving_bytes)
            if has_eval:
                enc_calls["student"] = run_deca_encode.spawn(student_bytes)

        def _params(key: str) -> bytes:
            call = enc_calls.get(key)
            if call is None:
                return b""
            try:
                return call.get() or b""
            except Exception as e:
                print(f"[Pipeline] DECA encode ({key}) failed, using zeros: {e}")
                return b""

        emotion_call = run_emotion_detection.spawn(
            driving_bytes, _params("teacher"), _EMOTION_3DMM_NORM, seg_params=seg_params)

        video_emotion_call = None
        if _EMOTION_VIDEO_TRACK:
            video_emotion_call = run_emotion_detection.spawn(
                driving_bytes, b"", _EMOTION_3DMM_NORM, _MA3D_VIDEO_CKPT)

        student_emotion_call = None
        student_codes_call = None
        if has_eval:
            student_emotion_call = run_emotion_detection.spawn(
                student_bytes, _params("student"), _EMOTION_3DMM_NORM, return_flow=True,
                seg_params=seg_params)
            student_codes_call = run_deca_codes.spawn(student_bytes)
            student_flow_call = run_face_flow.spawn(student_bytes)
            teacher_flow_call = None if (driving_bytes[:2] == b'\xff\xd8' or driving_bytes[:4] == b'\x89PNG') \
                else run_face_flow.spawn(driving_bytes)

        jobs[job_id] = {"status": "processing", "stage": "LivePortrait animating...", "progress": 10}

        frames_zip, lp_video = lp_call.get()
        results[f"lp_{job_id}"] = lp_video

        jobs[job_id] = {"status": "processing", "stage": "DECA reconstructing 3D mesh...", "progress": 45, "lp_ready": True}

        try:
            gaze_json = run_gaze.remote(frames_zip)
        except Exception as exc:
            print(f"[Pipeline:{job_id}] gaze estimation failed (eyes stay neutral): {exc}")
            gaze_json = ""
        if has_eval:
            bin_data, teacher_codes_json = run_deca.remote(
                frames_zip, source_bytes=source_bytes, return_codes=True, gaze_json=gaze_json
            )
            _tc = json.loads(teacher_codes_json)
            teacher_expcode_json = json.dumps(
                dict(zip(_tc.get("names", []), _tc.get("exp", [])))
            )
        else:
            bin_data = run_deca.remote(frames_zip, source_bytes=source_bytes, gaze_json=gaze_json)
            teacher_codes_json   = "{}"
            teacher_expcode_json = "{}"

        jobs[job_id] = {"status": "processing", "stage": "MA3D-Net detecting emotions...", "progress": 85, "lp_ready": True}

        try:
            emotion_json = emotion_call.get()
        except Exception as e_emo:
            print(f"[Emotion] Detection failed (non-fatal): {e_emo}")
            emotion_json = json.dumps([])

        video_emotion_json = "[]"
        if video_emotion_call is not None:
            try:
                video_emotion_json = video_emotion_call.get()
            except Exception as e_vid:
                print(f"[Emotion] Video track failed (non-fatal): {e_vid}")

        results[job_id]  = bin_data
        emotions[job_id] = json.dumps({
            "per_frame": json.loads(emotion_json),
            "video":     json.loads(video_emotion_json),
        })

        jobs[job_id] = {
            "status": "done",
            "stage": "Mesh complete — evaluation continuing" if has_eval else "Complete",
            "progress": 100,
            "lp_ready": True,
        }
        mesh_published = True

        if has_eval and student_emotion_call is not None:
            student_flow_json = "{}"
            try:
                student_emotion_json, student_flow_json = student_emotion_call.get()
            except Exception as e_stu:
                print(f"[Eval] Student emotion failed (non-fatal): {e_stu}")
                student_emotion_json = json.dumps([])

            student_codes_json = "{}"
            if student_codes_call is not None:
                try:
                    student_codes_json = student_codes_call.get()
                except Exception as e_sc:
                    print(f"[Codes] Student DECA codes failed (non-fatal): {e_sc}")

            codes[job_id] = json.dumps({
                "teacher": json.loads(teacher_codes_json) if teacher_codes_json != "{}" else {},
                "student": json.loads(student_codes_json) if student_codes_json != "{}" else {},
            })
            print(f"[Codes] Saved teacher+student codes for job {job_id}")

            perf_call     = run_performance_scoring.spawn(emotion_json, student_emotion_json, teacher_expcode_json)
            identity_call = run_identity_scoring.spawn(source_bytes, lp_video)
            def _flow_or_empty(call):
                try:
                    return call.get() if call is not None else ""
                except Exception as e_fl:
                    print(f"[Eval] face flow failed (non-fatal): {e_fl}")
                    return ""
            _t_flow = _flow_or_empty(teacher_flow_call if has_eval else None)
            _s_flow = _flow_or_empty(student_flow_call if has_eval else None)
            evaluations[f"inputs_{job_id}"] = json.dumps({
                "teacher_segments": emotion_json, "student_segments": student_emotion_json,
                "teacher_flow": _t_flow, "student_flow": _s_flow,
            })
            expr_call     = run_expression_scoring.spawn(
                teacher_codes_json, student_codes_json, emotion_json, student_emotion_json,
                _t_flow, _s_flow, scoring_params_json)

            perf3d_call = None
            if teacher_codes_json != "{}" and student_codes_json != "{}":
                perf3d_call = run_scoring_3d.spawn(
                    teacher_codes_json, student_codes_json,
                    emotion_json, student_emotion_json,
                )

            valid_call = None
            if student_codes_json != "{}" and student_flow_json != "{}":
                valid_call = run_validation_2d3d.spawn(student_codes_json, student_flow_json)

            try:
                perf_result     = perf_call.get()
                identity_result = identity_call.get()
                eval_payload = {
                    "performance": json.loads(perf_result),
                    "identity":    json.loads(identity_result),
                }
                try:
                    eval_payload["expression"] = json.loads(expr_call.get())
                except Exception as e_expr:
                    print(f"[Eval] expression scoring failed (non-fatal): {e_expr}")
                    eval_payload["expression"] = {"error": str(e_expr)[:300]}
                if perf3d_call is not None:
                    try:
                        eval_payload["performance_3d"] = json.loads(perf3d_call.get())
                    except Exception as e_3d:
                        print(f"[Eval] 3D scoring failed (non-fatal): {e_3d}")
                        eval_payload["performance_3d"] = {"error": str(e_3d)[:300]}
                if valid_call is not None:
                    try:
                        eval_payload["validation_2d3d"] = json.loads(valid_call.get())
                    except Exception as e_v:
                        print(f"[Eval] 2D-3D validation failed (non-fatal): {e_v}")
                        eval_payload["validation_2d3d"] = {"error": str(e_v)[:300]}
                evaluations[job_id] = json.dumps(eval_payload)
                print(f"[Eval] Evaluation saved for job {job_id}")
            except Exception as e_eval:
                print(f"[Eval] Evaluation failed (non-fatal): {e_eval}")
                evaluations[job_id] = json.dumps({"error": str(e_eval)[:300]})

        jobs[job_id] = {"status": "done", "stage": "Complete", "progress": 100}

    except Exception as e:
        if mesh_published:
            evaluations[job_id] = json.dumps({"error": str(e)[:500]})
            print(f"[Eval] Post-mesh pipeline failed: {e}")
        else:
            jobs[job_id] = {"status": "error", "message": str(e)[:500]}


web = FastAPI(title="LiveMesh API", version="0.1.0")
web.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@web.get("/health")
async def health():
    return {"status": "ok", "service": "livemesh-pipeline"}


@web.post("/process")
async def start_process(
    source:  UploadFile = File(...,  description="Source portrait image (JPG/PNG)"),
    driving: UploadFile = File(...,  description="Driving video (MP4) or driving image (JPG/PNG)"),
    student: UploadFile = File(None, description="Student video (MP4) for evaluation (optional)"),
    params:  str = Form("", description='JSON {"segmentation": {...}, "scoring": {...}} (optional)'),
):
    job_id    = uuid.uuid4().hex[:8]
    try:
        job_params = json.loads(params) if params else {}
        if not isinstance(job_params, dict):
            job_params = {}
    except Exception:
        job_params = {}
    src_bytes = await source.read()
    drv_bytes = await driving.read()
    stu_bytes = await student.read() if student else b""

    await jobs.put.aio(job_id, {"status": "queued", "stage": "Queued", "progress": 0})

    drv_is_image = drv_bytes[:2] == b'\xff\xd8' or drv_bytes[:4] == b'\x89PNG'
    if drv_is_image:
        run_pipeline.spawn(job_id, src_bytes, drv_bytes, stu_bytes, job_params)
    else:
        run_chunked_pipeline.spawn(job_id, src_bytes, drv_bytes, stu_bytes, job_params)

    return {
        "job_id": job_id,
        "has_evaluation": bool(stu_bytes),
        "chunked": not drv_is_image,
    }


@web.post("/evaluate/{job_id}")
async def evaluate_practice(
    job_id: str,
    student: UploadFile = File(..., description="New practice video (MP4) for the same 4D model"),
    params:  str = Form("", description='JSON {"segmentation": {...}, "scoring": {...}} (optional)'),
):
    if await results.get.aio(f"vr_{job_id}") is None:
        return JSONResponse({"error": "No finished 4D model for this job"}, status_code=404)
    try:
        job_params = json.loads(params) if params else {}
        if not isinstance(job_params, dict):
            job_params = {}
    except Exception:
        job_params = {}
    stu_bytes = await student.read()
    if not stu_bytes:
        return JSONResponse({"error": "Empty practice video"}, status_code=400)
    data = await evaluations.get.aio(job_id)
    payload = json.loads(data) if data else {}
    payload.pop("expression", None)
    payload.pop("error", None)
    payload["evaluation_pending"] = True
    await evaluations.put.aio(job_id, json.dumps(payload))
    try:
        st = dict(await jobs.get.aio(job_id) or {})
        st["evaluation_pending"] = True
        await jobs.put.aio(job_id, st)
    except Exception:
        pass
    await run_deferred_video_evaluation.spawn.aio(job_id, stu_bytes, job_params)
    return {"job_id": job_id, "has_evaluation": True}


@web.get("/status/{job_id}")
async def get_status(job_id: str):
    data = await jobs.get.aio(job_id)
    if data is None:
        return JSONResponse({"status": "not_found"}, status_code=404)
    return data


@web.get("/lp_video/{job_id}")
async def get_lp_video(job_id: str):
    data = await results.get.aio(f"lp_{job_id}")
    if data is None:
        return JSONResponse({"error": "Not ready"}, status_code=404)
    return Response(
        content=data,
        media_type="video/mp4",
        headers={"Content-Disposition": f"inline; filename=lp_{job_id}.mp4"},
    )


@web.get("/codes/{job_id}")
async def get_codes(job_id: str):
    data = await codes.get.aio(job_id)
    if data is None:
        return JSONResponse({"error": "Codes not ready or not found"}, status_code=404)
    return JSONResponse(json.loads(data))


@web.get("/result/{job_id}")
async def get_result(job_id: str):
    data = await results.get.aio(job_id)
    if data is None:
        return JSONResponse({"error": "Result not ready or not found"}, status_code=404)
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment; filename=mesh_sequence.bin"},
    )


@web.get("/result/{job_id}/chunk/{chunk_index}")
async def get_result_chunk(job_id: str, chunk_index: int):
    data = await results.get.aio(f"chunk_{job_id}_{chunk_index}")
    if data is None:
        return JSONResponse({"error": "Chunk not ready or not found"}, status_code=404)
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition":
                 f"attachment; filename=mesh_{job_id}_{chunk_index:04d}.bin"},
    )


@web.get("/lp_video/{job_id}/chunk/{chunk_index}")
async def get_lp_video_chunk(job_id: str, chunk_index: int):
    data = await results.get.aio(f"lp_chunk_{job_id}_{chunk_index}")
    if data is None:
        return JSONResponse({"error": "Chunk not ready or not found"}, status_code=404)
    return Response(content=data, media_type="video/mp4")


@web.get("/emotions/{job_id}/chunk/{chunk_index}")
async def get_emotions_chunk(job_id: str, chunk_index: int):
    data = await emotions.get.aio(f"chunk_{job_id}_{chunk_index}")
    if data is None:
        return JSONResponse({"error": "Chunk not ready or not found"}, status_code=404)
    parsed = json.loads(data)
    return JSONResponse(parsed if isinstance(parsed, list) else [])


@web.get("/emotions/{job_id}")
async def get_emotions(job_id: str):
    data = await emotions.get.aio(job_id)
    if data is None:
        return JSONResponse({"error": "Emotions not ready or not found"}, status_code=404)
    parsed = json.loads(data)
    if isinstance(parsed, dict):
        parsed = parsed.get("per_frame", [])
    return JSONResponse(parsed)


@web.get("/emotion-tracks/{job_id}")
async def get_emotion_tracks(job_id: str):
    data = await emotions.get.aio(job_id)
    if data is None:
        return JSONResponse({"error": "Emotions not ready or not found"}, status_code=404)
    parsed = json.loads(data)
    if isinstance(parsed, list):
        parsed = {"per_frame": parsed, "video": []}
    return JSONResponse({
        "per_frame": {"label": "MA3D per-frame", "segments": parsed.get("per_frame", [])},
        "video":     {"label": "MA3D_Video (DFEW)", "segments": parsed.get("video", [])},
    })


@web.get("/evaluation/{job_id}")
async def get_evaluation(job_id: str):
    data = await evaluations.get.aio(job_id)
    if data is None:
        return JSONResponse({"error": "Evaluation not ready or not found"}, status_code=404)
    return JSONResponse(json.loads(data))


@web.get("/params/defaults")
async def get_param_defaults():
    try:
        scoring = json.loads(await scoring_param_defaults.remote.aio())
    except Exception:
        scoring = {}
    return {"segmentation": DEFAULT_SEG_PARAMS, "scoring": scoring}


@web.post("/rescore/{job_id}")
async def rescore(job_id: str, request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    scoring = body.get("scoring", body) if isinstance(body, dict) else {}
    inp = await evaluations.get.aio(f"inputs_{job_id}")
    if inp is None:
        return JSONResponse({"error": "No stored assessment inputs for this job"}, status_code=404)
    inp = json.loads(inp)
    try:
        cd = json.loads(await codes.get.aio(job_id) or "{}")
    except Exception:
        cd = {}
    out = await run_expression_scoring.remote.aio(
        json.dumps(cd.get("teacher") or {}), json.dumps(cd.get("student") or {}),
        inp.get("teacher_segments") or "[]", inp.get("student_segments") or "[]",
        inp.get("teacher_flow") or "", inp.get("student_flow") or "",
        json.dumps(scoring))
    expr = json.loads(out)
    data = await evaluations.get.aio(job_id)
    if data is not None:
        payload = json.loads(data)
        payload["expression"] = expr
        payload.setdefault("params", {})["scoring"] = scoring
        await evaluations.put.aio(job_id, json.dumps(payload))
    return JSONResponse(expr)


@web.post("/run-emotion-detection")
async def run_emotion_detection_endpoint(
    video: UploadFile = File(..., description="Driving video for emotion analysis (MP4)"),
    use_3dmm: bool = Query(None, description="Feed MA3D's 3DMM branch from DECA "
                                             "instead of zeros (default: server setting)"),
    norm: str = Query(None, description="How to scale the 3DMM coefficients: "
                                        "'clip' (per-clip z-norm), 'none' (raw), "
                                        "or a path to a stats .npz"),
):
    video_bytes = await video.read()
    if not video_bytes:
        return JSONResponse({"error": "Empty video file"}, status_code=400)
    want_3dmm = _EMOTION_USE_3DMM if use_3dmm is None else use_3dmm
    try:
        params = b""
        if want_3dmm:
            try:
                params = await run_deca_encode.remote.aio(video_bytes) or b""
            except Exception as exc:
                print(f"[Emotion endpoint] DECA encode failed, using zeros: {exc}")
        result_json = await run_emotion_detection.remote.aio(
            video_bytes, params, norm or _EMOTION_3DMM_NORM)
        return JSONResponse(json.loads(result_json))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.function(image=base_image)
@modal.asgi_app()
def serve():
    return web
