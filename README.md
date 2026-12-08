# LiveMesh

LiveMesh is a system for 4D facial expression learning and self-assessment in traditional Vietnamese Chèo theater. It is the implementation of the paper *LiveMesh: 4D facial expression learning and self-assessment for Traditional Chèo theater*.

A learner uploads a portrait of their own face and an instructor's performance video. LiveMesh transfers the instructor's facial motion onto the learner's face and reconstructs a synchronized 4D model: the reenacted 2D video, an animated 3D head mesh, and the expression segments with their emotions. The learner can then upload a video of their own practice and receive a 2D score and a 3D score that compare it with the reenacted performance.

## How it works

The pipeline has three stages.

**Stage 1: facial reenactment and identity check**
- LivePortrait transfers the facial motion of the instructor's video onto the learner's portrait, producing the reenacted video.
- ArcFace (InsightFace) checks that the reenacted face still has the learner's identity.

**Stage 2: 4D model**
- *Geometric branch.* UniGaze estimates the gaze of every frame on faces normalized to a virtual camera. DECA reconstructs a FLAME mesh per frame, with the eyeballs set from the gaze. A dental mesh is added and follows the skull and the jaw.
- *Expression branch.* A multi-branch affect network adapted from MA3D-Net labels every frame with one of seven classes (six basic emotions and neutral). Optical flow over facial regions divides the video into expression segments, each with an onset, an apex and an offset.

**Stage 3: practice assessment** (when the learner uploads a practice video)
- The practice video goes through the same analysis. Its segments are matched with those of the reenacted video.
- **2D score**: timing, motion amount and rhythm, measured with optical flow and the emotion labels.
- **3D score**: direction, regional mix, lip aperture and head pose of the deformation, measured on the FLAME meshes.

The video is processed in chunks that run in parallel. Each chunk's mesh, video and emotions are shown as soon as it is ready.

## Repository structure

```
backend/
  modal_app.py      Modal app: GPU pipeline, HTTP API, container images
  gaze_np/          Gaze geometry (face normalization, gaze to eyeball rotation)
  scoring3d/        FLAME in NumPy, facial regions, 2D and 3D scoring
  ma3d_src/         Affect network (MA3D-Net) model code
frontend/
  src/              React app: upload, video players, Three.js 3D viewer, scores
  public/teeth/     Dental model (dental.glb)
appendix/           Appendices of the paper (questionnaire, score distributions)
```

## Requirements

- A [Modal](https://modal.com) account (the backend runs on Modal A10G GPUs)
- Python 3.10+ with the Modal CLI (`pip install modal`)
- Node.js 18+ for the frontend

## Backend setup

1. Log in to Modal and deploy the app:

   ```bash
   modal setup
   export MODAL_IMAGE_BUILDER_VERSION=2025.06
   modal deploy backend/modal_app.py
   ```

   The 2025.06 image builder is needed for the Python 3.10 / CUDA 11.8 images (LivePortrait, MA3D-Net).

2. Download the model weights into the `livemesh-weights` volume (once):

   ```bash
   modal run backend/modal_app.py::download_weights
   modal run backend/modal_app.py::export_flame_npz
   modal run backend/modal_app.py::check_weights
   ```

3. Upload the weights that cannot be downloaded automatically:

   ```bash
   # MA3D-Net checkpoints
   modal volume put livemesh-weights raf_MA3D.pth      ma3d/raf_MA3D.pth
   modal volume put livemesh-weights ferplus_MA3D.pth  ma3d/ferplus_MA3D.pth
   modal volume put livemesh-weights caers_MA3D.pth    ma3d/caers_MA3D.pth
   modal volume put livemesh-weights cheofamo_MA3D.pth ma3d/cheofamo_MA3D.pth
   # Optional: FLAME albedo, if the automatic download fails
   modal volume put livemesh-weights FLAME_albedo_from_BFM.npz deca/FLAME_albedo_from_BFM.npz
   ```

   UniGaze and InsightFace weights are downloaded on first use. Weights are read at run time, so uploading them does not require a redeploy.

After deployment the API is served at `https://<workspace>--livemesh-pipeline-serve.modal.run`.

## Frontend setup

```bash
cd frontend
npm install
echo "VITE_API_URL=https://<workspace>--livemesh-pipeline-serve.modal.run" > .env.local
npm run dev
```

Open http://localhost:5173. Without `VITE_API_URL`, the app runs on a demo scene and can open a local `mesh_sequence.bin` file.

## Usage

1. Upload the learner's portrait (JPG/PNG) and the instructor's video (MP4).
2. Optionally upload a practice video at the same time, or later from the results view.
3. Press **Run**. The reenacted video, the 3D model and the emotion segments appear chunk by chunk.
4. The identity score is shown when the job finishes. When a practice video is given, the 2D score and the 3D score follow in the evaluation panel.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/process` | Start a job. Form fields: `source` (portrait), `driving` (video), optional `student` (practice video), optional `params` (JSON) |
| POST | `/evaluate/{job_id}` | Assess a new practice video against an existing 4D model |
| POST | `/rescore/{job_id}` | Recompute the scores with other parameters, without repeating the GPU work |
| GET | `/status/{job_id}` | Job status and progress |
| GET | `/result/{job_id}` | Mesh sequence (`mesh_sequence.bin`) |
| GET | `/lp_video/{job_id}` | Reenacted video |
| GET | `/emotions/{job_id}` | Expression segments |
| GET | `/evaluation/{job_id}` | Identity, 2D and 3D scores |
| GET | `/codes/{job_id}` | FLAME parameters of the reenacted and practice videos |
| GET | `/params/defaults` | Default segmentation and scoring parameters |
| GET | `/health` | Health check |

Per-chunk results are available at `/result/{job_id}/chunk/{i}`, `/lp_video/{job_id}/chunk/{i}` and `/emotions/{job_id}/chunk/{i}`.

## Appendices

- [Appendix A: User study questionnaire](appendix/A_questionnaire.md)
- [Appendix B: Distribution of the questionnaire scores](appendix/B_score_distribution.md)

## Acknowledgements

LiveMesh builds on [LivePortrait](https://github.com/KwaiVGI/LivePortrait), [DECA](https://github.com/yfeng95/DECA) and the [FLAME](https://flame.is.tue.mpg.de) model, [UniGaze](https://github.com/ut-vision/UniGaze), [InsightFace](https://github.com/deepinsight/insightface) and MA3D-Net. Please follow the licenses of these projects and models when using LiveMesh.
