# Cricket video analysis

Upload a practice or match clip, click the batter, and get back an annotated video with body
landmarks and a movement timeline. It does **not** score technique, recognise shots, track the
ball or measure biomechanics.

## Selecting the batter

The click is required; nothing picks a batter for you. Choose a file, move the preview to a
frame where the batter stands clear of others, and click their body. **Analyse stays disabled
until you do**, and moving the preview clears the selection. A file the browser cannot show
(often AVI, MKV or HEVC) cannot be selected on: convert it to MP4 (H.264) or WebM.

| Problem | When it is reported |
|---|---|
| `x`, `y` or `t` missing | upload refused (400) |
| Coordinate outside 0 to 1, or not a number | upload refused (422) |
| `t` after the end of the video | upload refused (400) |
| Nobody detected at that point within 0.2s | job fails, once that part has been read |
| More than one person under the click | job fails |
| Someone of similar size overlapping the clicked person | job fails |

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

1. **Upload** (`POST /api/video/jobs?filename=&x=&y=&t=`): the file is checked for a
   matching signature, decoded once, and queued in SQLite. `x` and `y` are fractions of the
   frame; `t` is in seconds.
2. **Detection:** YOLOX-tiny finds people in every frame. The click picks one of them.
3. **Following:** starting from that box, forwards and backwards, by overlap with the last
   box. There is no appearance model.
4. **Pose:** RTMPose-s gives 17 keypoints for followed frames only.
5. **Outputs:** `annotated.webm`, `poses.jsonl`, `timeline.json`, `summary.json`, under
   `data/video/jobs/<id>/attempt_<n>/`. Only these four can be downloaded. `summary.json`
   records the selection (click, frame and box) and what was followed.

A job is queued, running, succeeded or failed. If a worker stops reporting for 60 seconds its
job is queued again, at most twice; a worker that lost its job cannot write to it. Failed jobs
can be retried from the page. A retry reuses the same click, so a bad click needs a new upload.

### When tracking is lost

Following stops, **for good in that direction**, when:

- someone of similar size overlaps the followed box,
- two detections could both be the player,
- the box's height changes by more than about 30 to 40% from its recent median, or
- the player is not detected for more than 0.5s.

A miss of 0.5s or less is bridged if one person is found where the player was, and is shown as
a gap. After a loss nothing is followed, drawn or given a pose, even if someone reappears in
the same place. The page states when and why, and a job that lost the player still succeeds,
with `tracking.status` set to `lost`.

The timeline has six states: tracking lost, gap, pose unclear, still, moving and fast hand
movement. Lost and gap stretches are never smoothed over. "Fast hand movement" is wrist speed
relative to the hips above a hand-chosen threshold. It also fires while running.

## Measured on one clip

A 23.6s, 1920x1080, 25 fps match clip on a laptop CPU (Intel i5-13450HX), batter clicked at
2.9s:

| | |
|---|---|
| Followed | 0.28s to 4.52s (18% of frames), no gaps |
| Then | lost: the wicketkeeper stepped in front and the two became one detection |
| Pose "usable" while followed | 100% |
| Click on empty grass | rejected, no person there |

- The stop at 4.52s was checked by eye on the frames around it. The batter is visible for much
  of the rest of the clip and is not followed: the rules trade coverage for not switching.
- An earlier version that kept going reached 43% and ended by moving onto a fielder at about
  10.7s. An automatic batter guess, now removed, followed a fielder for 98% of frames.
- The thresholds were chosen by judgement, not fitted or evaluated. This is one clip.
- **Followed and usable percentages are not accuracy.** "Usable" means at least 12 of 17
  keypoints scored 0.3 or more, a confidence the model gives itself.
- Keypoint accuracy, identity accuracy and timeline correctness are all unmeasured, and no
  nets footage was available.

**Speed varies a lot and the cause is not identified.** With the same detector on the same
machine, runs have taken 15ms, 117ms and about 550ms per frame for detection; the whole clip
took 18s at best and over two minutes in other runs. In a slow spell, limiting ONNX Runtime to
4 threads gave 179ms against 545ms with the default and 878ms with 16, which points to
competition for CPU cores. The thread count has not been changed.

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

- **It cannot tell similarly dressed players apart.** The loss rules catch overlap, ambiguity,
  jumps in size and long misses. They cannot catch a swap that happens while one player is
  undetected or merged with another for under 0.5s and then looks like a clean continuation.
  Always watch the annotated video.
- There is no re-identification, and no way to re-select or correct the player part-way
  through. Both are future work. For now, trim the clip or upload again with a click on a
  later stretch.
- Variable-frame-rate recordings may drift from the timeline, which uses frame number divided
  by frame rate.
- One worker processes one video at a time.
- Docker has not been built or run: it is not installed on the development machine.
