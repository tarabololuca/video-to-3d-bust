# Body Face STL Generator

Turn a phone video of a person rotating 360° into a **3D-printable bust** (chest up) as an STL file.

The script finds the person in every frame, works out how far they have turned in each one, and
picks four clean views (front, both sides, back). From those views it generates the bust with
**Hunyuan3D-2mv**, an AI image-to-3D model that runs locally on your GPU. It then lines the result
up with the real silhouettes from the video, cuts a flat base, scales it to the height you choose,
and writes a watertight STL ready for the slicer.

An AI-free **geometric** method (visual hull + face carving) is also included. Proportions are
faithful but there is far less detail (no hair strands, glasses or clothing folds).

> **License notice:** the default AI method relies on Tencent Hunyuan3D-2, licensed for
> **non-commercial use only** and **not licensed in the EU, the UK and South Korea**. See
> [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Branches

| Branch | Platform |
|---|---|
| [`main`](https://github.com/tarabololuca/video-to-3d-bust/tree/main) | Windows 10/11 (PowerShell) |
| [`ubuntu`](https://github.com/tarabololuca/video-to-3d-bust/tree/ubuntu) | Ubuntu 22.04 / 24.04 (bash) — **this branch** |

The code is the same; only the default paths in `config.json` and the installation steps differ.

```bash
git clone -b ubuntu https://github.com/tarabololuca/video-to-3d-bust.git
```

## Output

For a video `media/<name>.mp4`, everything is written to `results/<name>/`:

| File | Content |
|---|---|
| `<name>.stl` | The bust, watertight, base at Z = 0, front facing −Y, height in mm |
| `front_comparison.png` | Real frontal photo, STL render, and the STL silhouette overlaid on the photo |
| `panorama.png` | The STL rendered from 8 angles |
| `frames/` | The extracted frames, normalised (same head size and height) |
| `ai_view_*.png` | The 4 background-free views given to the AI model |
| `ai_raw_mesh.ply` | The AI mesh before base cut and simplification |

## Requirements

- Ubuntu 22.04 / 24.04 x86_64 (for Windows, use the [`main`](https://github.com/tarabololuca/video-to-3d-bust/tree/main) branch)
- Python 3.11
- For the AI method: an NVIDIA GPU with **at least 8 GB of VRAM** and a recent driver. Generation
  peaks at about 6 GB. A CPU fallback exists but is very slow.
- About 15 GB of free disk space (PyTorch and the model weights)

## Installation

Create the virtual environment in your home directory, not in a synced folder: PyTorch and the
model weights take several GB.

First the system packages. Ubuntu does not ship a current Python 3.11 (24.04 has 3.12, 22.04 has
3.10), so it comes from the deadsnakes PPA. `libgl1` and `libglib2.0-0` are needed by OpenCV and
MediaPipe and are missing on minimal/server installs (on 24.04 apt installs `libglib2.0-0t64`,
which is the same library). `libportaudio2` is a precaution: MediaPipe depends on `sounddevice`,
which needs it.

```bash
sudo apt update
sudo apt install software-properties-common
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.11 python3.11-venv git libgl1 libglib2.0-0 libportaudio2
```

For the AI method, the proprietary NVIDIA driver must be installed (`sudo ubuntu-drivers install`,
then reboot). Check it with `nvidia-smi`: the "CUDA Version" shown top right must be 12.4 or
later. The CUDA toolkit itself is not needed: the PyTorch wheels bring their own CUDA runtime.

```bash
python3.11 -m venv ~/.venvs/bodyface
py=~/.venvs/bodyface/bin/python

# 1. PyTorch with CUDA (must come first, from the CUDA index)
$py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# 2. Everything else
$py -m pip install -r requirements.txt

# 3. Hunyuan3D-2, shape generation only (its optional web UI / texture dependencies are not needed)
$py -m pip install --no-deps git+https://github.com/Tencent/Hunyuan3D-2.git
```

On the first run the Hunyuan3D-2mv weights (several GB) are downloaded to
`~/.cache/huggingface`.

If you installed the environment somewhere else, set `ai_python` in `config.json`. When the
script is started from an environment without PyTorch, it relaunches itself with that interpreter.

## Usage

1. Put the video in `media/`, for example `media/anna.mp4`.
2. Set `"path": "media/anna.mp4"` and the desired `"height"` in `config.json`.
3. Run:

```bash
~/.venvs/bodyface/bin/python generate_bust.py
# or with another config file
~/.venvs/bodyface/bin/python generate_bust.py --config other.json
```

On an 8 GB laptop GPU a run takes about 4–5 minutes, mostly the AI generation, which shows a
progress bar.

### Recording tips

The quality of the bust depends mostly on the video:

- **1080p or higher.** The face should be as large as possible in the frame.
- **Frame head, shoulders and chest fully**, with the head at about one third of the frame height.
- **One slow, complete turn** (360°), standing in place. The first and last frame should both be
  frontal.
- **Neutral expression, mouth closed, eyes open**, without talking during the turn.
- A plain, uncluttered background and even lighting help the segmentation.

## Configuration

`config.json` lists every option with the values currently in use. Only `path` is required:
any missing option falls back to the default shown here.

### Input / output

| Option | Default | Description |
|---|---|---|
| `path` | — | Video file, relative to the config file (required) |
| `output_dir` | `"results"` | Output folder; a subfolder named after the video is created |
| `height` | `null` | STL height in mm. `null` estimates the real size from the interpupillary distance |
| `method` | `"ai"` | `"ai"` (Hunyuan3D-2mv, detailed) or `"geometric"` (visual hull, no AI) |
| `save_frames` | `true` | Save the normalised frames in `results/<name>/frames` |

### Frame analysis

| Option | Default | Description |
|---|---|---|
| `num_frames` | `60` | Frames extracted from the video, evenly spaced in angle |
| `chest_factor` | `1.1` | Bottom cut at neck + factor × head height (≈ chest line). Raise it for a longer bust |
| `segmentation_threshold` | `0.5` | Person mask threshold (0–1). Lower it if parts of the person are missing |
| `ipd_mm` | `63.0` | Interpupillary distance used for real scale when `height` is `null` |

### AI method

| Option | Default | Description |
|---|---|---|
| `ai_steps` | `30` | Diffusion steps. More steps follow the views more closely but take longer (50 is the model default) |
| `ai_resolution` | `384` | Resolution of the generated surface. Higher gives more detail but needs more time and VRAM |
| `ai_seed` | `1234` | Random seed. Change it to get a different variant from the same video |
| `ai_guidance_scale` | `5.0` | How strongly the model follows the input views |
| `ai_model` | `"tencent/Hunyuan3D-2mv"` | Hugging Face model |
| `ai_model_subfolder` | `"hunyuan3d-dit-v2-mv"` | Model variant (`hunyuan3d-dit-v2-mv-turbo` is faster, with fewer steps) |
| `ai_python` | `"~/.venvs/bodyface/bin/python"` | Python interpreter of the environment with PyTorch (`~` and `$VARS` are expanded) |
| `base_cut_fraction` | `0.015` | Height of the flat base cut, as a fraction of the model height |
| `max_triangles` | `400000` | STL is simplified to this many triangles while staying watertight |

### Geometric method

| Option | Default | Description |
|---|---|---|
| `voxel_px` | `2.0` | Voxel size in video pixels. Smaller is more detailed and slower |
| `tolerance` | `0.05` | Fraction of views allowed to reject a voxel. Higher is more forgiving but gives a fatter bust |
| `refinement_iterations` | `3` | View alignment iterations |
| `mask_dilation_px` | `3` | Silhouette dilation, tolerates small misalignments |

### Images

| Option | Default | Description |
|---|---|---|
| `panorama_views` | `8` | Number of angles in `panorama.png` |
| `panorama_height` | `700` | Height in pixels of each panorama view |

## How it works

1. **Segmentation.** MediaPipe Selfie Segmentation separates the person from the background in
   every frame.
2. **Rotation estimate.** Optical flow on the head gives the turn between consecutive frames. Real
   turns are not uniform, so the angle of every frame is measured and normalised to one full turn.
3. **Normalisation.** Every frame is scaled and shifted so the head has the same size and height,
   which compensates for a hand-held camera.
4. **Frame selection.** 60 frames are picked, evenly spaced in angle. MediaPipe Face Mesh finds the
   most frontal one.
5. **Generation.** The frames at 0°, 90°, 180° and 270° are cut out, cropped at the chest and given
   to Hunyuan3D-2mv.
6. **Alignment and cleanup.** The mesh is scaled and positioned to match the real frontal
   silhouette and checked for mirroring against 12 other frames. A flat base is cut and the mesh is
   simplified without opening holes.
7. **Export.** The mesh is scaled to `height` mm and written as STL, together with the comparison
   and panorama images.

The geometric method replaces steps 5–6 with a visual hull (voxel carving with per-view alignment
refinement and bust trimming). Face details come from MediaPipe Face Mesh, with depth calibrated
on several views.

## Printing notes

- The bust needs **supports** under chin, ears, glasses and shoulders; tree supports work well.
- Thin parts such as glasses temples are fragile at small sizes (< 150 mm).
- In Bambu Studio / OrcaSlicer, the dense "wall" of blue lines in the preview is only the
  visualisation of travel moves (made dense by the timelapse); untick *Travel* to hide it.

## Privacy

Only process videos of people who have given their consent. `media/` and `results/` are excluded
from git by `.gitignore`, so videos and busts of real people are never committed.

## License

The code in this repository is released under the [MIT License](LICENSE). Third-party packages and
model weights are not included and keep their own licenses. In particular, Hunyuan3D-2 is
non-commercial and territory-restricted; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
