# Deploying TactiVision (Render + Docker)

This repo ships a **dashboard-first** container for Render.

- Serves the FastAPI API + static web UI
- Seeds a small demo run (`short_sparse`) so the UI is not empty
- **Does not** bake YOLO weights or torch into the image (too large / no GPU on free tier)
- Cricket video upload is **off** in the cloud (`TACTIVISION_UPLOADS_ENABLED=0`)

Full detection/tracking stays a **local** workflow (`pip install -e ".[dev,web,detection]"` + model weights under `models/`).

## Option A — Render Blueprint (recommended)

1. Push this repo to GitHub (already configured as `origin`).
2. In [Render](https://dashboard.render.com/) → **New** → **Blueprint** → select the repo.
3. Render reads `render.yaml` and creates the `tactivision` web service.
4. Wait for the first Docker build, then open the service URL.
5. Health check: `GET /api/health` should return `{"status":"ok",...}`.

Free-tier notes:

- Disk is **ephemeral** — uploads and new processed runs disappear on restart/redeploy.
- Cold starts can take ~30–60s after idle spin-down.
- Do not enable uploads unless you switch to a larger plan, mount a disk, and ship models yourself.

## Option B — Manual Docker web service on Render

1. **New** → **Web Service** → connect the repo.
2. Runtime: **Docker** (Dockerfile at repo root).
3. Health check path: `/api/health`
4. Env vars:
   - `TACTIVISION_UPLOADS_ENABLED=0`
   - `PYTHONUNBUFFERED=1`

Render sets `PORT` automatically; the entrypoint binds `0.0.0.0:$PORT`.

## Allowed host names

Requests are refused with 400 unless the `Host` header is expected (see
[VIDEO.md](VIDEO.md#host-header-check)). Render's `onrender.com` name is accepted
automatically. **If you add a custom domain, list it in `TACTIVISION_ALLOWED_HOSTS`**: Render
sends it as the `Host` of its health checks, which would otherwise fail.

## Local Docker smoke test

```bash
docker build -t tactivision .
docker run --rm -p 8000:8000 tactivision
```

Open http://127.0.0.1:8000 — you should see the seeded `short_sparse` run.

## Optional: Gemini

Set `GEMINI_API_KEY` and `TACTIVISION_ANALYST_TOKEN` (24+ characters) as secrets: on Render,
under Environment, then redeploy. With only the key, nothing is sent to Gemini. The football
Ask panel always answers from structured analytics; Gemini wording is added only for API calls
that send the token, so the panel itself no longer shows it. See [ANALYST.md](ANALYST.md).

## Video uploads

Leave them off on any public host: there is no authentication, and the image contains neither
the worker's dependencies nor model weights. Run video analysis locally, see [VIDEO.md](VIDEO.md).

## Files

| File | Role |
|------|------|
| `Dockerfile` | Slim Python 3.12 image + web extras + headless OpenCV |
| `.dockerignore` | Keeps weights/videos/local data out of the build context |
| `render.yaml` | Render Blueprint for a free Docker web service |
| `scripts/docker_entrypoint.sh` | Seeds demo run, starts uvicorn |
| `deploy/seed/short_sparse/` | Tiny cached analytics demo (no video) |
