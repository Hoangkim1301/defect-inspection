# Stage 5 (optional): object-level anomaly detection on video

Status: **plan only, not started, no code, nothing run.** Do it only after stages 1-3 have real Colab numbers. No target below is a result; each is something to measure.

Inspiration: a public Reddit project that ran PatchCore on a conveyor of oranges (demo video only, no evaluation numbers that we know of). We want the same idea with an honest evaluation.

## Goal
Detect or segment each object, track it across frames, score anomalies on the object crop, and combine the per-frame scores into one decision per object. Output: a demo video with the threshold line, peak score per object, and a log of flagged objects, plus a table of measured numbers.

```
frames -> detector/segmenter (YOLO or seg) -> tracker (ByteTrack) -> crop per track
       -> PatchCore on crop (existing model interface) -> per-frame score
       -> aggregate per track id (max / top-k mean / median) -> decision + history log
```

## Data (decide first; check license before use)
- Option A, own recording: phone video of a conveyor or turntable with a small set of objects (fruit, screws, bottle caps) with a few deliberately damaged ones. Full control, no license issue, but we label the ground truth ourselves (one label per physical object) and it is a small sample.
- Option B, built from public images: MVTec AD object categories pasted onto a moving background to simulate a belt. Cheap, but synthetic motion; say so in the README. MVTec AD is CC BY-NC-SA 4.0 (non-commercial).
- Option C, a public conveyor/inspection video dataset: not identified yet; search and verify license before committing to it.
- Never commit videos, frames or weights; keep them out of the repo like other data.

## Work items (when started)
1. Object detection/segmentation: pretrained YOLO (check its license, e.g. AGPL for some versions) or reuse the stage-2 segmenter. Decide by license and CPU speed.
2. Tracker: ByteTrack (or the tracker bundled with the chosen detector). Record ID switches.
3. Crop normalisation: fixed-size crop with letterbox, reusing `data/transforms.py`. Train PatchCore on normal crops only.
4. Per-track aggregation: compare max, top-k mean, median; pick on a validation split of tracks, not the test tracks.
5. Threshold: calibrated on held-out normal tracks (same rule as stage 3), never on test.
6. Demo video: boxes, track id, live score, threshold line, peak score, and a history list of flagged objects. Export the log as JSON/CSV.
7. CPU path: crops scored through the ONNX export from stage 2 if the backbone export works; otherwise state that this part ran on torch.

## Metrics to measure
- Object-level image AUROC (one score and one label per physical object), with the number of normal and defective objects stated. With few defective objects, report the count and a confidence interval, not just the point value.
- Comparison against scoring a single frame per object (e.g. the first frame): does aggregation over frames actually help?
- Detector recall (objects missed or fragmented) and ID switches per video.
- End-to-end latency per frame and FPS on CPU, with the hardware, resolution and number of objects per frame stated.
- Optional: pixel-level metrics on crops where masks exist (only for MVTec-based data).

## Limits and risks to state in the write-up
- Small, self-made evaluation set: results indicate feasibility, not general performance.
- Anomaly scores vary with pose, blur and lighting; aggregation may hide or amplify this. Check the failure cases by eye and show them.
- PatchCore memory bank and kNN cost grow with crop count; CPU latency may rule out per-frame scoring of every object, so scoring every N frames may be needed (measure the accuracy/latency trade-off).
- Tracker errors split one object into two tracks and distort the object-level label; define the matching rule between tracks and ground-truth objects before looking at results.
- Detector licence (YOLO variants) may restrict commercial use; document it.

## Done criteria
Table of the metrics above with the measured values and conditions, a demo video of about one minute, a short section in the README with the limits, and tests for the aggregation and threshold logic on synthetic scores.
