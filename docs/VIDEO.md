# Cricket video analysis

Upload a practice or match clip, click the batter, and get back an annotated video with body
landmarks and a movement timeline. It does **not** score technique, recognise shots, track the
ball or measure biomechanics.

## Running it

Two processes: the web server, which only receives and serves files, and a worker, which does
the processing.

```bash
python -m pip install -e ".[web,video]"
python scripts/video_setup.py      # downloads two weight files (about 42 MB) to models/video/
python scripts/run_app.py          # http://127.0.0.1:8000/video/
python scripts/video_worker.py     # in a second terminal
```

CPU only. There is no authentication: keep the server on `127.0.0.1`.

| Setting | Default | |
|---|---|---|
| `TACTIVISION_UPLOADS_ENABLED` | `1` | `0` refuses uploads (the Docker image sets this) |
| `TACTIVISION_MAX_UPLOAD_MB` | `200` | checked while the file is being received |
| `TACTIVISION_VIDEO_DIR` | `data/video` | job database, uploads and results (not in Git) |

Videos: MP4, MOV, WebM, MKV or AVI, up to 120 seconds and 4K. Uploaded files are kept until you
delete `data/video/`.

## How it works

1. **Upload** (`POST /api/video/jobs`): the file is checked for a matching signature, decoded
   once, and queued in SQLite.
2. **Detection:** YOLOX-tiny finds people in every frame.
3. **Tracking:** boxes are linked by overlap. There is no appearance model.
4. **Batter:** the track under your click, or a guess.
5. **Pose:** RTMPose-s gives 17 keypoints for that one track.
6. **Outputs:** `annotated.webm`, `poses.jsonl`, `timeline.json`, `summary.json`, under
   `data/video/jobs/<id>/attempt_<n>/`. Only these four can be downloaded.

A job is queued, running, succeeded or failed. If a worker stops reporting for 60 seconds its
job is queued again, at most twice; a worker that lost its job cannot write to it. Failed jobs
can be retried from the page.

The timeline has five states: not visible, pose unclear, still, moving and fast hand movement.
"Fast hand movement" is wrist speed relative to the hips above a hand-chosen threshold. It also
fires while running, and after a tracking error.

## Measured on one clip

A 23.6s, 1920x1080, 25 fps match clip on a laptop CPU (Intel i5-13450HX), three runs:

| | |
|---|---|
| Total processing | 18.1 to 18.6s (about 0.8 of the clip's length) |
| Detection | 15ms per frame |
| Pose | 6ms per tracked frame |
| Upload over localhost (83 MB) | 0.3s |
| Annotated video | 9 MB |

These timings are from one machine and one clip. An earlier run took 117ms per frame for
detection, for reasons not identified.

| Batter chosen by | Frames followed | Gaps | Pose "usable" | Was it the batter? |
|---|---|---|---|---|
| Click | 43% | 3 (longest 0.32s) | 100% | Yes until about 10.7s |
| Automatic guess | 98% | 0 | 100% | **No: a fielder throughout** |

- With a click, a fielder walked in front at about 10.7s, the box moved onto them for the last
  few frames, and the track ended at 10.8s. The batter is on screen for the remaining 13
  seconds and is not followed.
- **Tracked and usable percentages are not accuracy.** The wrong person scores higher. "Usable"
  means at least 12 of 17 keypoints scored 0.3 or more, a confidence the model gives itself.
- Landmarks are also drawn in the near-black fade frames at the start and end of the clip.
- Identity was checked by eye on sampled frames only. There is no labelled data, so keypoint
  accuracy, identity accuracy and timeline correctness are all unmeasured.
- No nets footage was available.

## Models and licences

| Part | Code licence | Weights |
|---|---|---|
| YOLOX-tiny (HumanArt) person detector | Apache-2.0 | **no licence stated** |
| RTMPose-s (Body7) | Apache-2.0 | **no licence stated** |

The weights are published by OpenMMLab through [rtmlib](https://github.com/Tau-J/rtmlib) and
[MMPose](https://github.com/open-mmlab/mmpose). The pose weights were trained on several public
datasets (AI Challenger, COCO, CrowdPose, MPII and others) whose terms have not been verified,
some of which may be limited to non-commercial research; the same applies to the detector's
training data. Treat this as a local, non-commercial portfolio feature. The weights are
downloaded by script, checked against a pinned SHA-256, and never committed.

The pre- and post-processing follows rtmlib (Apache-2.0), reimplemented because rtmlib installs
a second OpenCV package. On 97 people in 12 frames it gave identical boxes, keypoints within
0.8 pixels and scores within 0.0003.

Video is written with `imageio-ffmpeg`, whose bundled ffmpeg binary is a **GPL** build. It is
run as a separate program and not redistributed with this repository.

## Test footage

[North London CC v Acton CC at Crouch End, video 1](https://commons.wikimedia.org/wiki/File:North_London_CC_v_Acton_CC_at_Crouch_End,_Haringey,_London,_England_Video_1.webm)
by Acabashi, 2019,
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Used locally for testing; not
committed. An annotated copy would carry the same licence if shared.

## Other limitations

- Variable-frame-rate recordings may drift from the timeline, which uses frame number divided
  by frame rate.
- One worker processes one video at a time.
- Docker has not been built or run: it is not installed on the development machine.
