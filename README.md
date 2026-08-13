# Photo → 3D

Upload a photo. Its background gets removed by a real deep-learning model,
then the exact subject — undistorted — is extruded into a 3D block you can
view from every angle (front, back, left, right, top, bottom, or freely
drag-orbit).

## Why a Python backend

Earlier versions of this tried background removal entirely client-side —
either color-based flood-fill, or a browser-based ML model. Both have real
limits: flood-fill can't tell "white shirt" from "white background" apart
since it only compares colors, and the browser model was giving inverted
results in practice.

This version uses **rembg** (built on **U2-Net**, a real trained
salient-object segmentation neural network) running server-side in Python.
It understands "this is a coherent object" rather than "this pixel color
resembles that pixel color" — verified directly against a photo with a
white dress shirt on a near-white background: the shirt came back ~93%
opaque (kept) while the true background came back at exactly 0% opacity
(removed). A clean, correct split on exactly the case that broke the
color-based approach.

## How the fallback chain works

1. **Transparency** — if the upload already has an alpha channel, used directly.
2. **Server-side deep learning (rembg/U2-Net)** — the primary method for
   everything else. Real model inference, real background removal.
3. **On-device model** (browser, MediaPipe) — fallback if the server is
   unreachable.
4. **Local color-based detection** — fallback if both above are unavailable.
5. **Full rectangle** — last resort, so the pipeline never just fails.

## Running it locally

```bash
pip install -r requirements.txt
python app.py
```

First run downloads the ~176MB U2-Net model automatically. Then open
http://localhost:5000.

## Deploying on Render

This needs a **Web Service** (a real Python process), not a Static Site.

**Option A — Docker (recommended):** a `Dockerfile` is included. It
pre-downloads the U2-Net model *during the image build*, not on the first
live request — without this, your first real user would trigger a slow
download themselves and could hit a request timeout. Render detects the
Dockerfile automatically; just connect the repo and deploy.

**Option B — native Python runtime:**
- **Build Command:** `pip install -r requirements.txt && python -c "from rembg import new_session; new_session('u2net')"`
  (that second part pre-warms the model during build, same reasoning as above)
- **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`

No environment variables or API keys needed either way.

## If the page doesn't load at all

Two things can stack together and look identical from the outside — worth
checking Render's dashboard (Logs / Events tab) to tell them apart:

1. **Render's free-tier cold start.** A free instance spins down after
   ~15 minutes idle and takes time to spin back up on the next request.
2. **This app's own cold-import cost.** `rembg` pulls in a fairly heavy
   dependency chain (numpy, scipy, numba, onnxruntime) — measured this
   directly at ~15 seconds on a cold filesystem cache. The Dockerfile now
   runs gunicorn with `--preload`, which does this import once in the
   master process at container startup rather than lazily per-worker, but
   the underlying cost doesn't disappear, just moves earlier.

Stacked together (container waking up, then importing), the first
request after a period of inactivity can take a while. If the page
appears blank or times out, waiting ~30-60 seconds and reloading is worth
trying before assuming something's actually broken. If it's still blank
after that, check Render's Logs tab for the actual runtime error — that's
something I can't see from outside, since Render blocks automated access
to the live site.

Also worth checking: the Dockerfile now respects Render's own
`WEB_CONCURRENCY` sizing hint instead of a hardcoded worker count — each
gunicorn worker independently loads the full ML stack into memory, so
more workers than the instance is sized for can get silently OOM-killed,
which also presents as "the page just doesn't load."

## Files

- `app.py` — Flask backend: serves `index.html` and exposes
  `POST /api/remove-background` (accepts a multipart image upload, returns
  a background-removed RGBA PNG).
- `requirements.txt` — Python dependencies.
- `Dockerfile` — pre-warms the model at build time; see above.
- `index.html` — the frontend: Three.js 3D scene, outline detection
  pipeline, 3D construction.

## What I actually tested

Unlike the browser-only ML approaches in earlier versions, this one I
could genuinely test end-to-end in my own environment — real server,
real HTTP requests, the real problem photo:

- Ran `rembg` directly against the white-shirt/white-background photo:
  shirt region alpha ~238/255 (kept), background alpha exactly 0 (removed).
- Started the actual Flask dev server, sent a real multipart upload,
  confirmed the live HTTP response has the same correct result.
- Ran the *exact* production `gunicorn` command from the Dockerfile
  against the same real request — same correct result.
- Cleared the model cache and re-ran the Dockerfile's pre-warm line from
  a clean state to confirm it downloads and caches correctly (~9s).

**A real bug this surfaced, since fixed:** the Docker build failed with
"No onnxruntime backend found" — plain `rembg` in `requirements.txt`
doesn't reliably install its own inference backend. I'd missed this
initially because my own test environment already had `onnxruntime`
installed as a side effect of an unrelated package, masking the problem.
Reproduced the failure in a genuinely isolated virtual environment (no
onnxruntime present at all), confirmed `rembg[cpu]` fixes it there, then
re-ran the *entire* pipeline in that same clean environment — server boot,
a real HTTP upload, the real photo — and got the identical correct result
(shirt alpha ~238, background alpha 0). `requirements.txt` now pins
`rembg[cpu]` specifically because of this.
