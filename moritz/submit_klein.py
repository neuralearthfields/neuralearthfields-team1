"""Upload a submission ZIP to the competition and wait for its score (same API calls as the starter notebook).

    python submit_klein.py <zip> <name> "<description incl. commit>"
Needs a Hugging Face token in ~/.cache/huggingface/token (or HF_TOKEN).
"""
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

C = "https://taylor-geospatial-neural-earth-fields-competition.hf.space"


def main():
    pfad, name, beschreibung = sys.argv[1], sys.argv[2], sys.argv[3]
    infos = [(i.filename, i.compress_type) for i in zipfile.ZipFile(pfad).infolist()]
    assert infos and all(t == zipfile.ZIP_STORED for _, t in infos) and infos[0][0] == "model.onnx", infos
    token = os.environ.get("HF_TOKEN") or Path.home().joinpath(".cache/huggingface/token").read_text().strip()
    h = {"Authorization": f"Bearer {token}"}
    for _ in range(30):
        try:
            if requests.get(f"{C}/competition_info", timeout=30).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(10)
    with open(pfad, "rb") as f:
        r = requests.post(f"{C}/new_submission", headers=h,
                          files={"submission_file": ("submission.zip", f, "application/zip")},
                          data={"hub_model": "unused", "submission_name": name, "submission_comment": beschreibung},
                          timeout=1800)
    print("Upload:", r.status_code, r.text[:200], flush=True)
    r.raise_for_status()

    def name_of(x):
        try:
            return json.loads(x["submission_comment"])["name"]
        except Exception:
            return None

    t0, row = time.time(), None
    while time.time() - t0 < 1500:
        rows = requests.post(f"{C}/my_submissions", headers=h, timeout=60).json()["response"]["submissions"] or []
        row = next((x for x in rows if name_of(x) == name), None)
        if row and row["status"] in ("SUCCESS", "FAILED"):
            break
        time.sleep(20)
    print("Status:", row["status"] if row else "nicht gefunden")
    if row and row["status"] == "SUCCESS":
        s = json.loads(row["public_score"])
        print(f"S = {s['efficiency']:,.4f}  P = {s['size_mb']:.4f} MB  E = {s['errors']:,}  Interp = {s['interpolator']:.2%}")


if __name__ == "__main__":
    main()
