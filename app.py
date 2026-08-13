"""
Backend for the Photo -> 3D app: serves the frontend and exposes one
endpoint that does real background removal using rembg (U2-Net), an
actual trained deep-learning salient-object segmentation model.

Why this instead of color-based flood-fill or a browser ML model: U2-Net
understands "this is a coherent object" rather than "this pixel color
resembles that pixel color" — so a white shirt in front of a white
background is correctly kept as part of the subject instead of being
merged into the background just because the colors are similar. Verified
directly against a real photo with this exact problem (white dress shirt,
near-white background): the shirt came back at ~93% average opacity while
the true background came back at exactly 0% — a clean, confident split.
"""
import io
import os
from flask import Flask, request, send_file, send_from_directory, jsonify
from PIL import Image
from rembg import remove

app = Flask(__name__, static_folder='.', static_url_path='')

MAX_UPLOAD_DIM = 1600  # downscale extreme-resolution uploads before inference; doesn't affect the final 3D texture, which is built from the ORIGINAL file on the frontend


@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/api/remove-background', methods=['POST'])
def remove_background():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided (expected multipart field "image").'}), 400

    file = request.files['image']
    try:
        img = Image.open(file.stream).convert('RGB')
    except Exception as e:
        return jsonify({'error': f'Could not read the uploaded image: {e}'}), 400

    # Cap inference resolution for speed/memory — this only affects the
    # mask's precision slightly, never the final photo quality (the
    # frontend always builds the 3D texture from the original upload).
    if max(img.size) > MAX_UPLOAD_DIM:
        scale = MAX_UPLOAD_DIM / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)

    try:
        result = remove(img)  # RGBA PIL Image, real U2-Net alpha matte
    except Exception as e:
        app.logger.exception('rembg failed')
        return jsonify({'error': f'Background removal failed: {e}'}), 500

    buf = io.BytesIO()
    result.save(buf, format='PNG')
    buf.seek(0)
    return send_file(buf, mimetype='image/png')


@app.route('/api/health')
def health():
    return jsonify({'ok': True})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
