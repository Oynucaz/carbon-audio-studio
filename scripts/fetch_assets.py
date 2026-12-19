"""Fetch Carbon's optional model files from their original publishers."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DPDF_REV = "dd6818d00f50c836fed43a6243ebe49116de5964"
DPDF_URL = f"https://huggingface.co/Ceva-IP/DPDFNet/resolve/{DPDF_REV}/onnx"
MOSS_REV = "eff8c97925c8bec812af707814b3e5d777fd4503"
MOSS_URL = f"https://huggingface.co/alibabasglab/MossFormer2_SE_48K/resolve/{MOSS_REV}"
MOSS_DIR = "checkpoints/MossFormer2_SE_48K"

# SHA-256 fingerprints match the original model files used by Carbon.
ASSETS = {
    "silero": [
        (
            "bin/silero_vad.onnx",
            "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx",
            "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
        ),
    ],
    "dpdfnet8": [
        (
            "bin/dpdfnet8_48khz_hr.onnx",
            f"{DPDF_URL}/dpdfnet8_48khz_hr.onnx",
            "7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631",
        ),
    ],
    "dpdfnet2": [
        (
            "bin/dpdfnet2_48khz_hr.onnx",
            f"{DPDF_URL}/dpdfnet2_48khz_hr.onnx",
            "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b",
        ),
    ],
    "mossformer": [
        (
            f"{MOSS_DIR}/last_best_checkpoint.pt",
            f"{MOSS_URL}/last_best_checkpoint.pt",
            "03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6",
        ),
        (
            f"{MOSS_DIR}/last_best_checkpoint",
            f"{MOSS_URL}/last_best_checkpoint",
            "315744c841441f8831cb2f896e06102b4d864776bf272febaa30c639c903e1c0",
        ),
    ],
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(relative: str, url: str, sha: str, check_only: bool, replace: bool) -> bool:
    destination = ROOT / relative
    if destination.is_file() and file_sha256(destination) == sha:
        print(f"Verified: {relative}")
        return True
    if check_only:
        print(f"Missing or different: {relative}", file=sys.stderr)
        return False
    if destination.exists() and (not destination.is_file() or not replace):
        print(f"Existing asset differs: {relative}. Use --replace to replace it.", file=sys.stderr)
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        print(f"Downloading: {relative}", flush=True)
        request = Request(url, headers={"User-Agent": "Carbon-Audio-Studio-Assets/1.0"})
        with urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as out:
                temp_path = Path(out.name)
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
        actual = file_sha256(temp_path)
        if actual != sha:
            raise ValueError(f"SHA-256 mismatch: expected {sha}, received {actual}")
        if destination.exists() and not replace:
            raise FileExistsError(f"Destination appeared during download: {relative}")
        os.replace(temp_path, destination)
        print(f"Verified and installed: {relative}")
        return True
    except (OSError, ValueError) as exc:
        print(f"Failed: {relative}: {exc}", file=sys.stderr)
        return False
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=ASSETS, default=list(ASSETS), help="Select model groups (default: all)")
    parser.add_argument("--check", action="store_true", help="Verify local files without downloading")
    parser.add_argument("--replace", action="store_true", help="Replace an existing file with a verified publisher copy")
    args = parser.parse_args()
    success = True
    for group in dict.fromkeys(args.only):
        for relative, url, sha in ASSETS[group]:
            if not fetch(relative, url, sha, args.check, args.replace):
                success = False
                # The MossFormer checkpoint pointer should be installed only after the weight file.
                if not args.check:
                    break
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
