"""input/의 사진을 처리해 outputs/yolo/에 저장한다.  실행: python run.py"""
import hashlib
import json
import platform
import shutil
from datetime import datetime
from importlib.metadata import version

import numpy as np
from PIL import Image, ImageDraw

import yolo_core as core

OUT = core.ROOT / "outputs" / "yolo"
CONFS = (0.25, 0.50)
LOW = 0.05  # 놓친 대상을 찾아보는 참고용. 정식 결과에는 넣지 않는다.
INPUTS = {
    "bus.jpg": {"source": "ultralytics 패키지에 들어 있는 예제 사진(assets/bus.jpg)",
                "sharing": "ultralytics 배포물(AGPL-3.0)에 포함된 공개 예제"},
    "my-cat.jpg": {"source": "제출자가 직접 찍은 고양이 카페 사진. 사진에 'AI로 생성한 콘텐츠' 표시가 있음. "
                             "1168x1600으로 줄이고 EXIF를 지웠으며, 왼쪽 가장자리의 사람으로 보이는 부분을 모자이크한 사본",
                   "sharing": "이 과제의 제출·채점 용도. 그 밖의 재사용은 허락받지 않음"},
}

# 사람이 원본과 대조해 찾은 오류 위치 [x1, y1, x2, y2]. 원본·마스크 확대 그림과 비율을 다시 만든다.
FINDINGS = {
    "bus.jpg": [
        ("missed_hand", "conf025_01_person.png", (720, 540, 762, 625), "오른쪽 사람의 손과 팔뚝이 사람 마스크에서 빠짐"),
        ("missed_bus_front", "conf025_02_bus.png", (185, 540, 235, 690), "두 사람 사이로 보이는 버스 앞 아래쪽이 버스 마스크에서 빠짐"),
    ],
    "my-cat.jpg": [
        ("missed_tail", "conf025_00_cat.png", (566, 985, 604, 1085), "고양이 몸 오른쪽의 꼬리로 보이는 흐린 털이 박스와 마스크에서 빠짐"),
        ("false_chair", "conf025_05_chair.png", (577, 1120, 699, 1226), "고양이 모양 나무 스크래처를 chair로 잘못 찾음"),
        ("missed_animal", "conf025_00_cat.png", (0, 1205, 70, 1325), "왼쪽 끝의 동물처럼 보이는 대상을 찾지 못함"),
    ],
}


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def side_by_side(items, path, height=900):
    ims = [(t, i.resize((round(i.width * height / i.height), height))) for t, i in items]
    sheet = Image.new("RGB", (sum(i.width for _, i in ims) + 10 * (len(ims) - 1), height + 40), "white")
    d, x = ImageDraw.Draw(sheet), 0
    for title, im in ims:
        d.text((x + 6, 8), title, fill="black", font_size=22)
        sheet.paste(im, (x, 40))
        x += im.width + 10
    sheet.save(path, quality=90)


def tag(conf):
    return f"conf{round(conf * 100):03d}"


def process(name):
    src = core.ROOT / "input" / name
    image = core.load_image(src)
    out = OUT / src.stem
    (out / "masks").mkdir(parents=True)
    image.save(out / "original.jpg", quality=95)
    report, pics = {"input": f"input/{name}", "size_wh": list(image.size)}, {}

    for task in core.MODELS:
        report[task] = {}
        for conf in CONFS:
            r = core.predict(task, image, conf)
            pics[task, conf] = core.drawn(r)
            pics[task, conf].save(out / f"{task}_{tag(conf)}.jpg", quality=92)
            found = core.rows(r)
            for row, mask in zip(found, core.masks(r)):
                f = out / "masks" / f"{tag(conf)}_{row['id']:02d}_{row['class'].replace(' ', '-')}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(f)
                again = np.array(Image.open(f)) > 0  # 저장한 파일을 다시 열어 화면에 쓴 마스크와 비교
                row.update(mask_file=f"masks/{f.name}", mask_pixels=int(mask.sum()),
                           background_in_box_percent=core.box_background(again, row["box_xyxy"]),
                           reopened_mask_identical=bool(np.array_equal(again, mask)))
            report[task][tag(conf)] = found
        report[task]["between_025_and_050"] = [x for x in report[task]["conf025"] if x["score"] < 0.50]
        report[task]["reference_only_005_to_025"] = [
            x for x in core.rows(core.predict(task, image, LOW)) if x["score"] < 0.25]
        side_by_side([(f"{task} conf={c:.2f}", pics[task, c]) for c in CONFS], out / f"compare_{task}_conf.jpg")
    side_by_side([("original", image), ("box", pics["detect", .25]), ("mask", pics["segment", .25])],
                 out / "compare_box_mask.jpg")
    (out / "boxes.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def evidence(name):
    """오류 위치를 원본과 '저장된 마스크 파일' 위에 노란 네모로 표시해 나란히 저장한다."""
    out, found = OUT / name.split(".")[0], []
    image = Image.open(out / "original.jpg").convert("RGB")
    for key, mask_name, box, note in FINDINGS[name]:
        mask = np.array(Image.open(out / "masks" / mask_name)) > 0
        over = np.array(image, dtype=float)
        over[mask] = over[mask] * .45 + np.array([255, 0, 90]) * .55
        x1, y1, x2, y2 = box
        view = (max(x1 - 110, 0), max(y1 - 110, 0), min(x2 + 110, image.width), min(y2 + 110, image.height))
        pair = []
        for title, im in (("original", image.copy()), ("saved mask", Image.fromarray(over.astype(np.uint8)))):
            ImageDraw.Draw(im).rectangle(box, outline="yellow", width=3)
            pair.append((title, im.crop(view)))
        side_by_side(pair, out / f"check_{key}.jpg", 600)
        found.append({"note": note, "region_xyxy": list(box), "mask_file": f"masks/{mask_name}",
                      "masked_percent_of_region": round(100 * float(mask[y1:y2, x1:x2].mean()), 1),
                      "image": f"check_{key}.jpg"})
    (out / "checks.json").write_text(json.dumps(found, ensure_ascii=False, indent=2), encoding="utf-8")
    return found


def main():
    if OUT.exists():
        shutil.rmtree(OUT)  # 이전 결과가 섞이지 않게 이 스크립트의 출력 폴더만 비운다.
    OUT.mkdir(parents=True)
    for name in INPUTS:
        rep = process(name)
        for task in core.MODELS:
            print(name, task, {k: [f"{x['class']} {x['score']:.2f}" for x in v] for k, v in rep[task].items()})
        for x in evidence(name):
            print("  확인:", x["note"], x["masked_percent_of_region"], "%")
    (OUT / "code" / "templates").mkdir(parents=True)
    for f in ("run.py", "yolo_core.py", "app.py", "requirements.txt", "templates/index.html"):
        shutil.copy(core.ROOT / f, OUT / "code" / f)
    pk = ("ultralytics", "torch", "torchvision", "numpy", "opencv-python", "pillow", "flask")
    manifest = {
        "executed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "location": "제출자의 로컬 PC(Colab 아님)",
        "system": {"os": platform.platform(), "python": platform.python_version(), "device": core.DEVICE},
        "inputs": [{"file": f"input/{n}", "sha256": sha256(core.ROOT / "input" / n), **m} for n, m in INPUTS.items()],
        "models": [{"task": t, "file": f, "sha256": sha256(core.ROOT / f),
                    "source": "https://github.com/ultralytics/assets/releases/tag/v8.4.0"} for t, f in core.MODELS.items()],
        "packages": {p: version(p) for p in pk},
        "settings": {"imgsz": core.IMGSZ, "device": core.DEVICE, "conf": list(CONFS), "retina_masks": True,
                     "reference_only_conf": LOW},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
