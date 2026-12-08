"""Build the frontend's sample X-rays and the home-page demo from real model outputs.

Takes NIH ChestX-ray14 test images (official test split, never seen in training), saves them as
512 px JPEGs in serving/frontend/samples and runs each one through a running API, exactly as the
web app would, writing:
  samples.json  the test images offered in the workspace, with their triage
  demo.json     the home-page demo: top findings and the heatmap of the reported finding

    uvicorn serving.app.main:app --port 7860   # in another shell
    python scripts/make_demo_samples.py --images <dir with NIH PNGs> --labels Data_Entry_2017.csv
"""

import argparse
import json
import uuid
import urllib.request
from pathlib import Path

import cv2
import pandas as pd

# Picked to show every triage level and a range of findings. Order = order on the page.
SAMPLES = [
    "00000618_001",  # Mass: urgent
    "00000211_002",  # Cardiomegaly: review
    "00000246_008",  # Pneumothorax: urgent
    "00000246_003",  # No Finding: routine
    "00000246_005",  # Emphysema: urgent
    "00000756_004",  # Nodule: urgent
    "00000003_000",  # Hernia: urgent
    "00000468_033",  # Atelectasis: urgent
]


def predict(api: str, jpeg: bytes, name: str) -> dict:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + jpeg + f"\r\n--{boundary}--\r\n".encode()  # fmt: skip
    req = urllib.request.Request(f"{api}/api/predict", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="folder with the NIH PNGs")
    ap.add_argument("--labels", type=Path, required=True, help="NIH Data_Entry_2017.csv")
    ap.add_argument("--api", default="http://localhost:7860")
    ap.add_argument("--out", type=Path, default=root / "serving/frontend/samples")
    args = ap.parse_args()

    meta = pd.read_csv(args.labels).set_index("Image Index")
    args.out.mkdir(parents=True, exist_ok=True)
    samples, demo, version = [], [], None
    for sid in SAMPLES:
        m = meta.loc[f"{sid}.png"]
        img = cv2.imread(str(args.images / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        ok, jpeg = cv2.imencode(".jpg", cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])  # fmt: skip
        (args.out / f"{sid}.jpg").write_bytes(jpeg.tobytes())
        r = predict(args.api, jpeg.tobytes(), f"{sid}.jpg")
        version = r["model_version"]

        label = m["Finding Labels"]
        s = {"file": f"{sid}.jpg", "id": sid, "label": label, "view": m["View Position"],
             "age": int(m["Patient Age"]), "sex": m["Patient Gender"], "triage": r["triage"]}  # fmt: skip
        samples.append(s)
        ranked = sorted(r["findings"], key=lambda f: -f["probability"])
        focus = label if label in r["heatmaps"] else ranked[0]["label"]  # "No Finding": show the top score
        keys = ("label", "probability", "threshold", "positive", "urgent")
        demo.append({**s, "focus": focus, "flagged": len(r["flagged"]),
                     "findings": [{k: f[k] for k in keys} for f in ranked[:4]],
                     "heatmap": [[round(v, 3) for v in row] for row in r["heatmaps"][focus]]})  # fmt: skip
        print(f"{sid}  {label:20s} {r['triage']:8s} top {ranked[0]['label']} {ranked[0]['probability']:.3f}")

    (args.out / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    (args.out / "demo.json").write_text(json.dumps({"model_version": version, "samples": demo}, separators=(",", ":")))
    print(f"wrote {len(samples)} samples to {args.out} (model {version})")


if __name__ == "__main__":
    main()
