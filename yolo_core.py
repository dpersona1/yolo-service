"""run.py와 app.py가 함께 쓰는 YOLO 처리 코드."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS = {"detect": "yolo26n.pt", "segment": "yolo26n-seg.pt"}
IMGSZ, DEVICE = 640, "cpu"


@lru_cache(maxsize=None)
def model(task):
    # 파일이 없으면 ultralytics가 공식 배포처에서 이 폴더로 내려받는다.
    return YOLO(str(ROOT / MODELS[task]))


def load_image(src):
    """휴대폰 사진의 회전 정보를 적용해 RGB로 연다."""
    return ImageOps.exif_transpose(Image.open(src)).convert("RGB")


def predict(task, image, conf):
    # retina_masks=True: 마스크를 원본 사진과 같은 크기로 받는다(분할에만 영향).
    return model(task).predict(image, imgsz=IMGSZ, device=DEVICE, conf=conf,
                               retina_masks=True, verbose=False)[0]


def drawn(result):
    """박스·클래스·점수(분할이면 마스크도)를 그린 RGB 사진."""
    return Image.fromarray(result.plot()[..., ::-1])


def rows(result):
    """탐지 결과를 표 형태로. 좌표는 원본 사진 픽셀 [x1, y1, x2, y2]."""
    out = []
    for i, b in enumerate(result.boxes):
        out.append({"id": i, "class": result.names[int(b.cls)],
                    "score": round(float(b.conf), 4),
                    "box_xyxy": [round(v, 1) for v in b.xyxy[0].tolist()]})
    return out


def masks(result):
    if result.masks is None:
        return []
    return [m > 0.5 for m in result.masks.data.cpu().numpy()]


def box_background(mask, box):
    """박스 면적 중 마스크에 들어가지 않은 비율(%)."""
    h, w = mask.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    crop = mask[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
    return round(100 * (1 - float(np.mean(crop))), 1) if crop.size else None
