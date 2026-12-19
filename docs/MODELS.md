# Model setup

Carbon processes audio locally. Model files are optional for launching the backend, but installing them unlocks the neural denoising and voice-detection features.

## Standard setup on Windows x64

Use [the Python 3.13 quick start](../README.md#kurulum) for DPDFNet and Silero. These two models work without PyTorch. This setup has been tested on Windows with Python 3.13.14 and Node.js 24. Input audio is processed at 48 kHz.

## Optional MossFormer2 setup on Windows x64

Use a separate, fresh copy of the source tree for this alternative configuration. Run these steps in place of the Python 3.13 quick start. They add a larger speech model and its own Python dependencies.

Install 64-bit Python 3.12. This environment target keeps NumPy 1.26 and SoundFile 0.12 within ClearVoice 0.1.2's declared requirements while retaining Windows wheels. Install FFmpeg and FFprobe from the [FFmpeg download page](https://ffmpeg.org/download.html), and make both commands available on `PATH`. FFmpeg is needed for media formats handled through the external encoder/decoder. The Electron desktop also requires Node.js and npm.

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0
.\.venv\Scripts\python.exe -m pip install -r requirements-mossformer.txt
.\.venv\Scripts\python.exe -m pip check
ffmpeg -version
ffprobe -version
.\.venv\Scripts\python.exe scripts/fetch_assets.py
npm.cmd ci --prefix desktop
npm.cmd --prefix desktop start
```

The matched CPU PyTorch stack follows the [official PyTorch install instructions](https://pytorch.org/get-started/previous-versions/). The optional Python 3.12 configuration has not been verified in a fresh environment. Use the standard setup for a tested installation.

## Download or verify models

Run once from the repository root with Python 3.12 or 3.13. The downloader uses only the standard library. It fetches directly from pinned publisher files and checks SHA-256 before installing each asset.

```powershell
.\.venv\Scripts\python.exe scripts/fetch_assets.py
```

To install selected models or check files without network access:

```powershell
.\.venv\Scripts\python.exe scripts/fetch_assets.py --only silero dpdfnet8
.\.venv\Scripts\python.exe scripts/fetch_assets.py --check
```

Verified existing files are reused. If a local file differs, inspect it and use `--replace` to opt in to replacing it with the verified publisher copy. A checksum failure leaves the existing file in place. The complete download is approximately 250 MB.

## Models and locations

Paths are relative to the repository root. Manual setup is also supported. Open the publisher links below and save the specified files at the exact local paths while retaining their original names. The SHA-256 values in `scripts/fetch_assets.py` describe the model files used during development and match the upstream metadata (Silero was identified by its matching Git blob ID).

| Local path | Feature and fallback | Publisher and license |
| --- | --- | --- |
| `bin/silero_vad.onnx` | Voice activity detection used by speech gating and editing. Without it, Carbon falls back to energy-based estimation. | [Silero VAD v6.3](https://github.com/snakers4/silero-vad/blob/v6.3/src/silero_vad/data/silero_vad.onnx), MIT |
| `bin/dpdfnet8_48khz_hr.onnx` | Preferred 48 kHz neural denoiser for hybrid processing and the MossFormer fallback. | [DPDFNet, pinned source](https://huggingface.co/Ceva-IP/DPDFNet/tree/dd6818d00f50c836fed43a6243ebe49116de5964/onnx), Apache-2.0 |
| `bin/dpdfnet2_48khz_hr.onnx` | Alternate denoiser selected when the DPDFNet8 file is absent. | [DPDFNet, pinned source](https://huggingface.co/Ceva-IP/DPDFNet/tree/dd6818d00f50c836fed43a6243ebe49116de5964/onnx), Apache-2.0 |
| `checkpoints/MossFormer2_SE_48K/last_best_checkpoint` and `last_best_checkpoint.pt` | ClearVoice 48 kHz speech enhancement. Both files are needed for the checkpoint. On load failure Carbon attempts DPDFNet; if neither DPDFNet model is present, the neural denoising pass leaves the signal as received. | [MossFormer2 SE 48K, pinned source](https://huggingface.co/alibabasglab/MossFormer2_SE_48K/tree/eff8c97925c8bec812af707814b3e5d777fd4503), Apache-2.0 |

The desktop launcher enables Hugging Face offline mode for inference. Carbon checks for both checkpoint files before loading ClearVoice. The standard setup uses DPDFNet when those files are missing. Only load model files you trust. For additional details, consult the [sherpa-onnx DPDFNet documentation](https://k2-fsa.github.io/sherpa/onnx/speech-enhancement/dpdfnet.html) and [ClearerVoice-Studio repository](https://github.com/modelscope/ClearerVoice-Studio).
