# Third-party notices

This repository contains only original source code, released under the MIT License (see
[LICENSE](LICENSE)). It does **not** include or redistribute any third-party code or model
weights. Those are installed separately by the user (`pip`) or downloaded at runtime (Hugging
Face), and each is governed by its own license. Users are responsible for complying with them.

## AI model: Tencent Hunyuan3D-2 (important)

| Component | Use in this project | License |
|---|---|---|
| [Hunyuan3D-2](https://github.com/Tencent/Hunyuan3D-2) code (`hy3dgen`) and the `tencent/Hunyuan3D-2mv` weights | Shape generation for the default `"ai"` method | Tencent Hunyuan 3D 2.0 Community / Non-Commercial License Agreement |

When this was written, the Hunyuan3D-2 license:

- allows **non-commercial use only**;
- **does not apply in the European Union, the United Kingdom and South Korea**, so it grants
  no rights to use the model there;
- has attribution and acceptable-use requirements.

Read the full, current terms in the
[Hunyuan3D-2 repository](https://github.com/Tencent/Hunyuan3D-2) and on the
[model page](https://huggingface.co/tencent/Hunyuan3D-2mv) before use. If the terms do not fit
your use case, use `"method": "geometric"`, which does not depend on Hunyuan3D.

Hunyuan3D-2 internally uses the DINOv2 image encoder (Apache License 2.0), downloaded with the
model.

## Python packages

| Package | Use | License |
|---|---|---|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) (incl. bundled Selfie Segmentation and Face Mesh models) | Person segmentation, face landmarks | Apache License 2.0 |
| [OpenCV](https://opencv.org/) (`opencv-contrib-python`) | Video I/O, optical flow, image processing | Apache License 2.0 |
| [NumPy](https://numpy.org/) | Numerical computing | BSD 3-Clause |
| [SciPy](https://scipy.org/) | Image filters, interpolation | BSD 3-Clause |
| [scikit-image](https://scikit-image.org/) | Marching cubes | BSD 3-Clause |
| [trimesh](https://github.com/mikedh/trimesh) | Mesh processing, STL export | MIT |
| [Shapely](https://github.com/shapely/shapely) | Base cap triangulation (via trimesh) | BSD 3-Clause |
| [mapbox_earcut](https://github.com/skogler/mapbox_earcut_python) | Polygon triangulation (via trimesh) | ISC |
| [Rtree](https://github.com/Toblerity/rtree) | Spatial index (via trimesh) | MIT |
| [fast-simplification](https://github.com/pyvista/fast-simplification) | Mesh simplification (via trimesh) | MIT |
| [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab) | Watertight mesh simplification (optional) | GPL-3.0 |
| [PyTorch](https://pytorch.org/) / torchvision | Neural network runtime | BSD 3-Clause |
| [Diffusers](https://github.com/huggingface/diffusers) | Diffusion scheduler (used by Hunyuan3D) | Apache License 2.0 |
| [Transformers](https://github.com/huggingface/transformers) | Image encoder (used by Hunyuan3D) | Apache License 2.0 |
| [Accelerate](https://github.com/huggingface/accelerate) | Model loading | Apache License 2.0 |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Model download | Apache License 2.0 |
| [einops](https://github.com/arogozhnikov/einops) | Tensor operations (used by Hunyuan3D) | MIT |
| [OmegaConf](https://github.com/omry/omegaconf) | Model configuration (used by Hunyuan3D) | BSD 3-Clause |
| [safetensors](https://github.com/huggingface/safetensors) | Weight loading | Apache License 2.0 |
| [tqdm](https://github.com/tqdm/tqdm) | Progress bars | MPL-2.0 / MIT |

**PyMeshLab (GPL-3.0)** is imported only if it is installed. It is not distributed with this
repository. Without it, the AI mesh is simply not simplified. If you redistribute a bundle that
includes PyMeshLab, the GPL-3.0 terms apply to that bundle.

## Personal data

The input videos and the generated busts show real people. They are excluded from the
repository by `.gitignore` (`media/` and `results/`). Only process videos of people who have
given their consent, and do not publish their videos or busts without permission.
