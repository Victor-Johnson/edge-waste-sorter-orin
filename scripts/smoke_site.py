"""Check that a running copy of the website serves its page, media and, if enabled, the detector."""

import argparse
import re
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--detector", action="store_true", help="also require the model file")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    def fetch(path: str, first_bytes: int | None = None) -> bytes:
        headers = {"Range": f"bytes=0-{first_bytes - 1}"} if first_bytes else {}
        with urlopen(Request(f"{base}/{path}", headers=headers), timeout=15) as response:
            return response.read(first_bytes) if first_bytes else response.read()

    html = fetch("").decode()
    assets = re.findall(r'(?:src|href)="/(assets/[^"]+)"', html)
    if len(assets) < 2:
        raise RuntimeError("The page does not reference its script and stylesheet")
    for asset in assets:
        if not fetch(asset):
            raise RuntimeError(f"{asset} is empty")
    if fetch("media/belt.mp4", 12)[4:8] != b"ftyp":
        raise RuntimeError("The belt clip is not an MP4")
    for image in ("media/belt-poster.jpg", "samples/02-review-green.jpg", "samples/mistake.jpg", "samples/mistake-small.webp", "items/sheet.webp", "items/0.webp", "media/share.jpg"):
        if fetch(image, 3) != (b"RIF" if image.endswith(".webp") else b"\xff\xd8\xff"):
            raise RuntimeError(f"{image} is not the expected image type")
    if args.detector and fetch("model/detector-fp16.onnx", 1) != b"\x08":
        raise RuntimeError("The detector model is missing")
    print(f"Site OK at {base}")


if __name__ == "__main__":
    main()
