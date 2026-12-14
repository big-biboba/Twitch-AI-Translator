"""Fetch the local CPU models, verifying bytes before installation."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

from backend.config import get_settings

NEMOTRON = "NealCaren/Nemotron-3-Diarization-ONNX"
VOICE = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
YAMNET = "mydubber-org/yamnet-onnx"
CEVA = "3b0a4ee55df845f6afd6be7e3253cdf5dbcfe634"
FILES = {
    CEVA + ".onnx": ("Ceva-IP/DPDFNet", "debaf0e8893479fca91b8b4c1eae8db195aa8980ccc9012f5809fde2b738151a"),
    "embed.onnx": (NEMOTRON, "2e8796e42286abe2e2d7d44a97fab7e5a7d06b2d4cbee82a3a0f730cfff84a33"),
    "mel_filters.bin": (NEMOTRON, "bce5ec5f194a5913f6508cee5a85512e7bad2352db8fc28f5c6ff75af8b09137"),
    "step_int8.onnx": (NEMOTRON, "1f18a5aed4909677d3618c9e6ed6e3003720b6d6e766f0f8b337aa4fcb0a9d2a"),
    "voice.onnx": (VOICE, "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"),
    "yamnet_class_map.csv": (YAMNET, "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2"),
    "yamnet.onnx": (YAMNET, "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd"),
}


def checksum(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    directory = get_settings().temp_dir / "nemotron"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (repo, digest) in FILES.items():
        path = directory / name
        if path.exists() and checksum(path) == digest:
            print("Verified", name)
            continue
        remote = "voxceleb_resnet34_LM.onnx" if repo == VOICE else name
        partial = directory / (name + ".part")
        ref = f"{CEVA}/onnx/baseline.onnx" if repo == "Ceva-IP/DPDFNet" else f"main/{remote}"
        with urlopen(f"https://huggingface.co/{repo}/resolve/{ref}", timeout=120) as src:
            with partial.open("wb") as target:
                while block := src.read(1024 * 1024):
                    target.write(block)
        if checksum(partial) != digest:
            raise ValueError(f"Unexpected SHA256 for {name}. Existing model left unchanged.")
        partial.replace(path)
        print("Installed", name)

    from fast_dpdfnet import FastDPDFNet, export_batched_baseline
    output = directory / "dpdfnet_baseline_bt_fp32.onnx"
    if not output.exists():
        staging = output.with_suffix(".build.onnx")
        export_batched_baseline(directory / (CEVA + ".onnx"), staging, pad8_simd=True)
        FastDPDFNet(staging)
        staging.replace(output)
    FastDPDFNet(output)
    print("Verified", output.name)


if __name__ == "__main__":
    main()
