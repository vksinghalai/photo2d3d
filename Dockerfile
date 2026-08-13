FROM python:3.12-slim

WORKDIR /app

# System deps rembg/onnxruntime/pillow need for image decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the U2-Net model (~176MB) at BUILD time, not on the first
# live request — without this, the first real user would trigger a slow
# download themselves, and Render's request timeout could kill it.
RUN python -c "from rembg import new_session; new_session('u2net')"

COPY app.py index.html ./

ENV PORT=10000
EXPOSE 10000
# --preload: import the app (and rembg's fairly heavy dependency chain —
# numpy, scipy, numba, onnxruntime) once, in the master process, as part
# of container startup — not lazily inside each worker on its first
# request. Verified this import chain takes real time on a cold cache
# (~15s locally); --preload means that cost is paid once at boot instead
# of stalling whichever request happens to hit an unwarmed worker first.
CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT} --workers ${WEB_CONCURRENCY:-1} --timeout 120 --preload"]
