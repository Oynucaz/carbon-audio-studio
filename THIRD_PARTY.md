# Third-party components

Carbon's source repository expects the following external software and model files to be obtained during setup. Their upstream licenses and notices govern their use. See [Model setup](docs/MODELS.md) for installation and pinned model downloads.

## Speech models

| Component | Upstream license | Source |
| --- | --- | --- |
| Silero VAD v6.3 | MIT | [Project license](https://github.com/snakers4/silero-vad/blob/v6.3/LICENSE) |
| DPDFNet 48 kHz HR, 2 and 8 blocks | Apache-2.0 | [Model card](https://huggingface.co/Ceva-IP/DPDFNet), [project license](https://github.com/ceva-ip/DPDFNet/blob/main/LICENSE) |
| MossFormer2_SE_48K | Apache-2.0 | [Model card](https://huggingface.co/alibabasglab/MossFormer2_SE_48K) |

## Direct runtime dependencies

| Component | License | Source |
| --- | --- | --- |
| Electron | MIT | [Electron](https://github.com/electron/electron/blob/main/LICENSE) |
| FastAPI | MIT | [FastAPI](https://pypi.org/project/fastapi/) |
| Uvicorn | BSD-3-Clause | [Uvicorn](https://pypi.org/project/uvicorn/) |
| Pydantic | MIT | [Pydantic](https://pypi.org/project/pydantic/) |
| python-multipart | Apache-2.0 | [python-multipart](https://pypi.org/project/python-multipart/) |
| NumPy | BSD-3-Clause | [NumPy](https://pypi.org/project/numpy/) |
| SciPy | BSD-3-Clause | [SciPy](https://pypi.org/project/scipy/) |
| SoundFile | BSD-3-Clause | [SoundFile](https://pypi.org/project/soundfile/) |
| Pillow | MIT-CMU (Pillow license) | [Pillow](https://pypi.org/project/pillow/) |
| pyloudnorm | MIT | [pyloudnorm](https://pypi.org/project/pyloudnorm/) |
| Pedalboard | GNU GPL v3 | [Pedalboard](https://github.com/spotify/pedalboard/blob/master/LICENSE) |
| noisereduce | MIT (package metadata) | [noisereduce](https://pypi.org/project/noisereduce/) |
| ONNX Runtime | MIT | [ONNX Runtime](https://pypi.org/project/onnxruntime/) |
| sherpa-onnx | Apache-2.0 | [sherpa-onnx](https://pypi.org/project/sherpa-onnx/) |
| PyTorch, Torchaudio, Torchvision | BSD-style | [PyTorch](https://pypi.org/project/torch/), [Torchaudio](https://pypi.org/project/torchaudio/), [Torchvision](https://pypi.org/project/torchvision/) |
| ClearVoice | Apache-2.0 | [ClearVoice](https://pypi.org/project/clearvoice/) |
| FFmpeg and FFprobe | LGPL or GPL, depending on the chosen build | [FFmpeg licensing](https://ffmpeg.org/legal.html) |

Packages installed by pip or npm can include additional licensed components, including native libraries. Their upstream license files and notices contain the applicable terms. Any distribution of an executable or an installer including dependencies requires a review of the relevant license obligations, especially Pedalboard's GPLv3 license and the selected FFmpeg build.
