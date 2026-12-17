# Causal Voice Changer

Causal Voice Changer (CVC) is a 48 kHz realtime voice changer focused on a mix of speed and quality. It's meant to sit between the fast options like Beatrice and the better-sounding but slower ones like RVC, so you get both speed and quality without (hopefully!) giving up one for the other. It runs streaming versions of ContentVec and RMVPE, distilled from the originals.

On my Linux setup (CachyOS, JACK audio), this often results in a realtime end-to-end latency of ~53ms
<img width="112" height="40" alt="Screenshot_2026-12-17_17-03-37" src="https://github.com/user-attachments/assets/439ec5d0-3b56-4d2a-bb92-8c26c83edd56" />

Here's what it sounds like live:
[causal-vc-example.mp3](https://github.com/user-attachments/files/35924130/causal-vc-example.mp3)

## How it's different from RVC

RVC converts audio in chunks and crossfades them back together. It was made for converting files, so it gets worse the smaller you set the block size. Accuracy drops and you start hearing the seams. Easiest way to hear it is to set a low block size and drag out a word. You'll hear it warble every time two blocks get stitched together. This can work totally well if latency isn't a concern, but I always found it incredibly awkward to use for realtime voice chat. 

CVC converts audio as it comes in. It mostly looks backward, only waits on about 30 ms of audio ahead, and streams the result straight out. So you keep nearly all of RVC's quality at a lower latency than RVC can reach, and long held sounds don't break up anymore.

## Non-commercial only

Important note: the base model was trained on EARS, VCTK and LibriTTS-R. EARS doesn't allow commercial use, so you **cannot** use the base model, or any voice fine-tuned from it, for anything commercial. By using this program you're agreeing to that.

## Getting started

### Release version

The easy way is to grab a [release](https://github.com/mojowozo/Causal-Voice-Changer/releases)

- Windows: `Causal-Voice-Changer-<version>-windows-x64.zip`
- Linux: `Causal-Voice-Changer-<version>-linux-x86_64.tar.gz` (requires glibc v2.35 or newer)

As a heads up, the Windows apps aren't signed, so Windows might warn you about them. If it does, click "More info", then "Run anyway".

### Clone version

Manual clones also work, but will require manually updating in the future with git pull since the normal version upgrading built into the app only works with the release version.

### Running 

Run `run-training.sh` (Linux) or `run-training.bat` (Windows) to build voices, and `run-realtime.sh` or `run-realtime.bat` to use them. They'll install any necessary requirements and download the underlying models on the first run. 

### Updates

Both the trainer and realtime check for a new release when they start, which you can toggle off from the About page.

### Graphics cards on Windows

On Windows it installs the PyTorch build that matches your card: CUDA for NVIDIA, or ROCm for AMD (Radeon RX 7000/9000 and Ryzen AI graphics; the RX 6000 series gets AMD's newer nightly build). Older NVIDIA cards that CUDA 13 dropped get the last PyTorch built for CUDA 12.6. That's the GTX 900 and 10 series (like a GTX 1080), TITAN X/Xp/V and Quadro M/P. If yours isn't picked up, open the apps with `run-realtime-gtx10.bat` or `run-training-gtx10.bat` instead.

## Building a voice

The trainer UI should hopefully be fairly self-explanatory, but you provide the audio directory, and it'll fine tune the base to match that voice. This audio can be of any sample rate. It'll generate a .cvc model which is the voice that gets loaded into the realtime app, or can be shared. Others can drag and drop it into the realtime window, or put it into /realtime/models. 

## Using a voice live

Run `run-realtime.sh` (Linux) or `run-realtime.bat` (Windows). That opens the full app in `realtime/`.

Besides picking a voice and shifting its pitch, there are pages for your audio devices, performance, recording, and merging two or more voices into a new one. [realtime/README.md](realtime/README.md) goes through all of it.

Windows GUI:
<img width="1897" height="1515" alt="gui-windows" src="https://github.com/user-attachments/assets/a20cfe23-5b69-4ffb-a4fd-078c1e36dcaf" />

Linux GUI:
<img width="1246" height="980" alt="gui-window-linux" src="https://github.com/user-attachments/assets/98fdf4f8-c2ee-481e-9a1d-7d6b7310b029" />

## What's where

| Path | What it is |
|---|---|
| `causalvc/encoder` | Streaming content encoder distilled from ContentVec. Takes 16 kHz audio and gives 768-d features at 100 Hz, with 30 ms of lookahead |
| `causalvc/pitch_causal.py` | Streaming pitch tracker distilled from RMVPE, 100 frames a second. Its delay fits inside the encoder's, so it doesn't add any |
| `causalvc/decoder` | Excitation source, decoder, discriminators and training |
| `causalvc/fast.py` | The block-by-block runtime, which only computes what's new each block |
| `causalvc/stream.py` | The original block-by-block runtime (recomputes its whole window every block) |
| `causalvc/voice.py` | `.cvc` voice files |
| `causalvc/merge.py` | Merging voices |
| `causalvc/index.py` | A voice's index, used by the Index slider |
| `causalvc/infer.py` | Converting a whole file |
| `causalvc/live.py` | Live conversion from the command line |
| `causalvc/build.py`, `causalvc/trainer.py` | Building a voice: the command, and the service the training windows talk to |
| `causalvc/gui.py` | The small fallback training window (Tk) |
| `causalvc/weights.py` | Downloading the model files |
| `causalvc/update.py`, `scripts/apply_update.py` | Checking for, downloading and installing new releases |
| `realtime/` | The live voice changer: its Python engine plus the COSMIC (`ui/`) and WinUI 3 (`winui/`) windows |
| `training/` | The training windows: COSMIC (`ui/`) and WinUI 3 (`winui/`) |
| `vcbench/` | The test harness for scoring voices. It and its metric models are an optional extra: `uv sync --extra bench` |

## License

The code is MIT ([LICENSE](LICENSE)). A few parts come from other projects:

- `realtime/` is based on RVC-Realtime-GUI and RVC WebUI (MIT; see [realtime/NOTICE.md](realtime/NOTICE.md) and [realtime/LICENSE](realtime/LICENSE)).
- `causalvc/rmvpe_model.py` is RMVPE's network code, as included in Applio (MIT).
- Noise reduction on the input uses RNNoise (BSD 3-Clause), installed as the `pyrnnoise` package.

The model weights are separate from the code. The base was trained on VCTK, EARS (CC BY-NC) and LibriTTS-R, so the base and every voice built from it are non-commercial only.
