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

Python 3.11 to 3.13. CPU only. Developed and run on Windows 11; Linux and macOS are untested.
There is no authentication: keep the server on `127.0.0.1` (see [Security](#security)).
Read [LICENSING.md](LICENSING.md) before sharing the project or anything built from it.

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

## Performance

Same clip and machine, total processing time, three runs each:

| Condition | Before the fixes | Threads do not spin | Plus throttling opt-out (current) |
|---|---|---|---|
| Windows throttling the process | 377, 394, 402s | 148, 149, 147s | **28.3, 28.3, 28.2s** |
| Pinned to efficiency cores, 4 busy processes | 603, 585, 586s | 270, 250, 249s | not measured |

Unthrottled, the clip took 18 to 19s both before the fixes and with non-spinning threads. All
runs of a comparison gave byte-identical poses and timelines.

Median seconds per stage:

| Stage | Throttled, before | Throttled, current | Unthrottled |
|---|---|---|---|
| Decoding (both passes) | 30.0 | 4.6 | 4.5 |
| Detection, preparing the image | 3.0 | 0.4 | 0.4 |
| Detection, inference (589 frames) | 321.6 | 9.5 | 10.7 |
| Pose (106 frames) | 21.8 | 0.7 | 0.7 |
| Following the player | 0.3 | 0.02 | 0.02 |
| Encoding | 8.4 | 12.2 | 1.2 |
| **Total** (with model loading and the rest) | **394** | **28** | **18** |

Why it was slow:

- **Trigger:** Windows power throttling confined the worker, a background process, to the four
  efficiency cores (100% of sampled frames). The same CPU loop ran about 6.5 times slower until
  the process opted out. When throttling starts and stops is up to Windows.
- **Amplifier:** ONNX Runtime starts a thread per physical core (10 here) and by default idle
  threads busy-wait. On 4 cores the waiting threads took time from the working ones. Limiting
  the thread count helped less than turning spinning off.

The worker now opts out of execution-speed throttling on Windows, which costs battery and heat
while it runs, and inference threads no longer spin. Encoding stays slow in the throttled
state, probably because ffmpeg is a separate process that the opt-out does not cover; that has
not been verified. Upload over localhost (83 MB) took 0.3s and the annotated video is 9 MB.
These are figures from one machine and one clip.

## Security

In place: a size limit enforced while receiving, a file signature check and trial decode, job
ids and artifact names matched against fixed patterns, a download list that excludes the
uploaded file, same-origin checks on upload and retry, a `Host` header check, and a claim
token so that a replaced worker cannot update a job.

### Host header check

Every request, static pages included, is refused with 400 unless its `Host` is one of:

- `127.0.0.1`, `localhost` or `[::1]`, with the port the server is listening on;
- a name in `TACTIVISION_ALLOWED_HOSTS` (comma separated; `name` accepts any port,
  `name:port` only that one; no wildcards);
- `RENDER_EXTERNAL_HOSTNAME`, which Render sets for its web services.

If you reach the app by another name or a changed port (a LAN address, `docker run -p
9000:8000`, a proxy, a custom domain), add it to `TACTIVISION_ALLOWED_HOSTS`.

**Protects against** DNS rebinding: a web page that points its own domain at your machine, to
read your jobs and results or upload files through your browser. The browser still sends that
page's domain as `Host`.

**Does not protect against** anything that can connect to the port and choose its own `Host`,
such as another program or another machine on the network. It is not authentication, and it
does **not** make the app safe to expose to a network.

Known gaps. This is a local single-user tool and is **not ready to be exposed to a network**:

- No authentication. Anyone who can reach the port can list and download every job.
- Uploaded files are decoded by OpenCV's FFmpeg with no sandbox, and the first decode happens
  inside the web server.
- No time limit on processing. A decoder that hangs would keep its job running.
- The 4K limit is checked on the first frame only.
- No overall storage limit, and results are kept until deleted. The queue limit is checked
  before an upload is received, so simultaneous uploads or retries can exceed it.
- Dependencies are not pinned and were not scanned for known vulnerabilities.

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
run as a separate program and not redistributed with this repository. What that requires if you
do distribute it, and the other licences, are in [LICENSING.md](LICENSING.md).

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
