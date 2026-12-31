# Third-party licences

The code written for this repository is offered under MIT ([LICENSE](../LICENSE)). **That does
not make the whole project, or a copy of it with its dependencies and weights, MIT.** This is
a summary of what was checked on 2026-12-30. It is not legal advice.

## Needs a decision before publishing or distributing

| Component | Used by | Licence | Why it matters |
|---|---|---|---|
| `ultralytics` and YOLO weights (`detection` extra) | football detection, tracking, ball and pitch models | **AGPL-3.0** | [Ultralytics' stated position](https://www.ultralytics.com/license) is that projects using its code or trained models must be released under AGPL-3.0, or hold a paid Enterprise licence. |
| Video detector and pose weights | video analysis | **none stated** | No permission to redistribute or use commercially has been found. Training datasets' terms are unverified. |
| ffmpeg binary inside `imageio-ffmpeg` | writing the annotated video | **GPL-3.0-or-later** | See below. |

The cricket statistics, delivery model and video analysis code do not import `ultralytics` or
`torch`. The football code under `src/tactivision/{detection,tracking,ball,calibration}` does.
Removing it, relicensing, or buying a licence is a decision for the project owner; none has
been taken.

## FFmpeg

Two different builds are installed.

**`imageio-ffmpeg`** (the wrapper is BSD-2-Clause). The Windows binary checked, 7.1
"essentials" from gyan.dev, reports `--enable-gpl --enable-version3`, includes libx264 and
libx265, and prints the GPL version 3 or later notice. It has no `--enable-nonfree`. Linux and
macOS binaries were not checked.

What [GPL-3.0](https://opensource.org/license/gpl-3-0) says, as it applies here:

- Running the unmodified program is permitted without conditions (section 2). This project
  runs it as a separate process.
- Its output is covered only if the output itself is a covered work (section 2). A VP8 video
  of your own footage is not ffmpeg code.
- This repository does not contain or redistribute the binary: `pip` downloads it from PyPI.
- **If you ship it** (a container image with the `video` extra, an installer, a zipped virtual
  environment), you are conveying GPL object code. You must pass on the licence and notices
  and offer the Corresponding Source of that build in one of the ways in section 6, for
  example from the same place as the download. That includes the source of the GPL libraries
  compiled into it.
- Section 5 says bundling separate, independent works (an "aggregate") does not extend the GPL
  to the others. Whether driving ffmpeg through a pipe keeps this project separate is a legal
  judgement. The GNU FAQ on that question could not be retrieved during this review.

**`opencv-python`** (Apache-2.0) bundles its own FFmpeg library, listed in its
`LICENSE-3RD-PARTY.txt` under **LGPL-2.1**. It is used for decoding. The current `Dockerfile`
installs `opencv-python-headless` and not the `video` extra, so a distributed image would
carry LGPL obligations from OpenCV's copy (licence text, source for that build; see
[FFmpeg's checklist](https://ffmpeg.org/legal.html)) but not the GPL binary. The image has not
been built or inspected.

## Other dependencies

Licences as reported by the installed packages: NumPy, SciPy, uvicorn, Starlette, httpx,
scikit-learn (BSD); onnxruntime, FastAPI, pydantic, LightGBM, DuckDB, SoccerNet, PyYAML (MIT);
PyArrow, python-multipart, OpenCV (Apache-2.0); PyTorch (BSD-style and Apache-2.0); certifi
and tqdm, installed indirectly (MPL-2.0). Versions are not pinned, so check again after
upgrading. Indirect dependencies were not reviewed one by one.

## Data

- Cricsheet: ODC-By, credit required ([CRICKET.md](CRICKET.md)).
- Test footage: CC BY-SA 4.0, used locally, not committed ([VIDEO.md](VIDEO.md)).
- UJ-AQA data and anything derived from it: private until its terms are clarified.
