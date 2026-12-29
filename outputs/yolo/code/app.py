"""로컬 YOLO 웹 서비스.  실행: python app.py → http://127.0.0.1:5000"""
import base64
import io
import threading

from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

import yolo_core as core

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
SAMPLES = {"bus": "bus.jpg", "cat": "my-cat.jpg"}
lock = threading.Lock()  # 모델은 한 번에 한 요청씩 처리한다.


def data_url(image):
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def home():
    return render_template("index.html")


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="사진이 20MB보다 커요. 더 작은 사진을 골라 주세요."), 413


@app.post("/predict")
def predict():
    try:
        conf = float(request.form.get("conf", ""))
    except ValueError:
        conf = -1
    if not 0.05 <= conf <= 0.95:
        return jsonify(error="기준 점수는 0.05~0.95 사이여야 해요."), 400
    upload, sample = request.files.get("photo"), request.form.get("sample")
    if upload:
        src = upload.stream  # 메모리에서만 처리하고 디스크에 저장하지 않는다.
    elif sample in SAMPLES:
        src = core.ROOT / "input" / SAMPLES[sample]
    else:
        return jsonify(error="사진을 먼저 골라 주세요."), 400
    try:
        image = core.load_image(src)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="사진 파일로 열 수 없어요. JPG나 PNG를 골라 주세요."), 400
    image.thumbnail((1600, 1600))

    result = {"original": data_url(image)}
    with lock:
        for task in core.MODELS:
            r = core.predict(task, image, conf)
            found = core.rows(r)
            for row, mask in zip(found, core.masks(r)):
                row["background"] = core.box_background(mask, row["box_xyxy"])
            result[task] = {"image": data_url(core.drawn(r)), "rows": found}
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
