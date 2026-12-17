# Causal Voice Changer

Causal Voice Changer (CVC) is a 48 kHz realtime voice changer. It's meant to sit between the fast options like Beatrice and the better-sounding but slower ones like RVC, so you get both speed and quality without giving up one for the other. It runs streaming versions of ContentVec and RMVPE, distilled from the originals.

<img width="463" height="55" alt="Latency Measurement" src="https://github.com/user-attachments/assets/2d15c1d7-c32b-44bf-953b-d38e5f877341" />

Here's what it sounds like live:
[causal-vc-example.mp3](https://github.com/user-attachments/files/35924130/causal-vc-example.mp3)

## How it's different from RVC

RVC converts audio in chunks and crossfades them back together. It was made for converting files, so it gets worse the smaller you set the block size. Accuracy drops and you start hearing the seams. Easiest way to hear it is to set a low block size and drag out a word. You'll hear it warble every time two blocks get stitched together.

CVC converts audio as it comes in. It mostly looks backward, only waits on about 30 ms of audio ahead, and streams the result straight out. So you keep nearly all of RVC's quality at a lower latency than RVC can reach, and long held sounds don't break up anymore.

On my Linux setup (CachyOS, JACK) the total end-to-end latency usually measures around 130 ms.

## Non-commercial only

The base model was trained on EARS, VCTK and LibriTTS-R. EARS doesn't allow commercial use, so you **can't** use the base model, or any voice fine-tuned from it, for anything commercial. By using this program you're agreeing to that.

## Getting started

The easy way is to grab a [release](https://github.com/mojowozo/Causal-Voice-Changer/releases). Each one has a download for Windows and Linux with the app windows already built, so you don't need the .NET SDK or Rust:

- Windows: `Causal-Voice-Changer-<version>-windows-x64.zip`
- Linux: `Causal-Voice-Changer-<version>-linux-x86_64.tar.gz` (needs glibc 2.35 or newer, so Ubuntu 22.04, Debian 12 or anything newer)

Unpack it and keep going below. Python, PyTorch and the model files aren't in the download because they depend on your graphics card, so they get installed the first time you launch. The Windows apps aren't signed, so Windows might warn you about them. Click "More info", then "Run anyway".

If you'd rather run from source (a git clone, or the source download on the release page), the app windows get built the first time you launch them, and again whenever their source changes.

Run `run-training.sh` (Linux) or `run-training.bat` (Windows) to build voices, and `run-realtime.sh` or `run-realtime.bat` to use them. It doesn't matter which one you run first. The first launch installs the Python packages with [uv](https://astral.sh/uv) and downloads the model files into `weights/`. That's the base model every voice runs on (about 370 MB) and, for training, RMVPE (about 180 MB). Both launchers share the same setup script, `scripts/setup.sh` (or `setup.bat`).

The training app is a COSMIC app on Linux, built with Rust's `cargo`. On Windows it's a WinUI 3 app, built with the .NET 10 SDK, which gets installed into `.dotnet` if you don't have it. If the build fails you get a small Tk window instead. There's more in [training/README.md](training/README.md).

### Updates

Both apps check for a new release when they start. You can turn that off on the About page, which also has a Check now button. Updating downloads the new version, closes the app, installs it over the folder and opens it again. Your voices, builds, settings and Python environment all stay. A git clone doesn't update itself, so just `git pull`.

### Graphics cards on Windows

On Windows it installs the PyTorch build that matches your card: CUDA for NVIDIA, or ROCm for AMD (Radeon RX 7000/9000 and Ryzen AI graphics; the RX 6000 series gets AMD's newer nightly build). Older NVIDIA cards that CUDA 13 dropped get the last PyTorch built for CUDA 12.6. That's the GTX 900 and 10 series (like a GTX 1080), TITAN X/Xp/V and Quadro M/P. If yours isn't picked up, open the apps with `run-realtime-gtx10.bat` or `run-training-gtx10.bat` instead.

To pick it yourself, set `CAUSALVC_GPU` to `cuda`, `cuda-pascal`, `rocm` or `rocm-rdna2`. If you run `uv` commands by hand on Windows, pass the same name with `--extra`, like `--extra cuda`.

## Building a voice

Use the training window, or the command line:

```bash
uv run python -m causalvc.build --name NAME --audio /path/to/folder-or-file
```

This fine-tunes the base on your audio for 10,000 steps, which takes about 35 minutes on an RTX 4080. You don't have to slice the audio or cut out silence, and any sample rate is fine.

By default it saves a checkpoint every quarter of the way through, and each checkpoint is its own voice file: `runs/models/voice-NAME/voices/NAME-2500s.cvc`, `NAME-5000s.cvc` and so on. `--save-every` changes how often. `--app-models DIR` also puts each one in a realtime app's models folder, and `--base` takes `default`, the name of a folder in `custom-base/`, or a path.

A `.cvc` file is the whole voice. Send it to someone and they can drag it onto the realtime window, or put it in `realtime/models/` and hit Reload. Nothing in it is tied to the computer that built it. The Library's Export button turns an installed voice back into a `.cvc`, with its pitch and gain settings. Voices from older versions that were saved as folders can be converted with `python -m causalvc.voice cvc FOLDER`. You can also give people [scripts/convert_to_cvc.py](scripts/convert_to_cvc.py), which does the same thing on its own.

## Using a voice live

Run `run-realtime.sh` (Linux) or `run-realtime.bat` (Windows). That opens the full app in `realtime/`, a COSMIC window on Linux and a WinUI 3 window on Windows. It gets built on first launch just like the training app, and if that fails you get a smaller window with just the basic controls. The first launch also does the same setup as the training launcher (see Getting started).

Besides picking a voice and shifting its pitch, there are pages for your audio devices, performance, recording, and merging two or more voices into a new one. The Index slider pulls in more of the voice's own training audio. [realtime/README.md](realtime/README.md) goes through all of it.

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
