# Explainability of Vision Transformers

A local web app and evaluation toolkit for inspecting predictions from a frozen ViT-B/16. Upload a photo or open a prepared example, compare six explanation methods on the same image, and test their patch rankings against the model’s prediction.

## Quick start on Windows

Install [Python 3.11](https://www.python.org/downloads/) and run these commands from the repository root in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

Double-click [Application.bat](Application.bat) to start the local server and open the app in your browser. Keep its terminal open while using the app. Press `Ctrl+C` in that terminal to stop the server you started.

To start from the terminal, run the following command. [Open the local app](http://127.0.0.1:8000/)

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.web_app:app --host 127.0.0.1 --port 8000
```

Nine prepared analyses are included under **Recent Images**. Select any of them and keep the perturbation setting at **200 samples** to use the included results. You can also upload a JPG or PNG up to 12 MB. A new upload runs model inference and the selected methods on your machine. Live analysis may download pretrained weights on first use, and methods that run repeated inferences can take longer on a CPU. ImageNet is only needed for benchmark runs.

## Explore a prediction

| TRACE step | What you can inspect |
| --- | --- |
| Tokenize | The model’s 224 × 224 input split into 196 patches of 16 × 16 pixels. |
| Reveal | The predicted class, model confidence, and top five predictions. |
| Attribute | Explanation overlays and agreement across eligible methods. |
| Challenge | Changes in target-class probability as the highest-ranked patches are removed. |
| Evaluate | Deletion and insertion curves, AUC scores, and a PDF evidence report. |

Choose **Download evidence report** at the end of TRACE to save the original image, model input, prediction, selected maps, curves, scores, and available analysis settings. Completed uploads are saved locally and can be reopened or removed through **Recent Images**.

## Explanation methods

| Method | What it measures |
| --- | --- |
| Attention Rollout | Class-agnostic attention propagation across transformer layers. |
| Grad-CAM | Spatial evidence estimated from the target-class gradients of model features. |
| Integrated Gradients | Input contributions accumulated along a path from a baseline to the image. |
| Transformer LRP | Target-class relevance propagated back through the transformer. |
| LIME | Local estimates of how masking image regions changes the prediction. |
| KernelSHAP | Estimated contributions of image regions across combinations of visible regions. |

Deletion masks patches in importance order. Lower deletion AUC means the target probability fell sooner. Insertion restores patches in importance order. Higher insertion AUC means the target probability recovered sooner. Both tests use the same patch grid and a shared neutral masking baseline. They measure model behavior for the selected image and protocol.

The web app measures nine checkpoints per curve for new uploads and labels their AUC values as estimates. Prepared examples and the CLI benchmark measure 197 checkpoints. The benchmark also uses seeded random attribution as a reference.

## Reproduce the evaluation

To prepare a sample locally, use a JPG or PNG under [`samples/`](samples/) and run `demo-cache`. The demo profile uses 200 samples for LIME and KernelSHAP.

```powershell
.\.venv\Scripts\xai-vit.exe demo-cache --config configs/demo.yaml --image samples/cat.jpg --gallery-id original-cat --title Cat --methods "rollout,gradcam,ig,lrp,lime,shap"
```

For the benchmark, supply a legally obtained ImageNet validation dataset covering all 1,000 classes. The loader supports `val/<wnid>/*.JPEG` and the torchvision archive and devkit layout. Create an ignored `configs/local_dev.yaml` with your dataset path.

```yaml
extends: dev.yaml
data:
  imagenet_root: C:/datasets/imagenet
```

Run the development pipeline from the repository root.

```powershell
.\.venv\Scripts\xai-vit.exe subsample --config configs/local_dev.yaml
.\.venv\Scripts\xai-vit.exe explain --config configs/local_dev.yaml --n-images 50 --resume
.\.venv\Scripts\xai-vit.exe evaluate --config configs/local_dev.yaml --n-images 50
.\.venv\Scripts\xai-vit.exe report --config configs/local_dev.yaml
```

The project was evaluated on a 50-image development cohort. The full 1,000-image benchmark remains pending. The curated Recent Images examples are for exploring the app. Benchmark reports use matched methods and images from the configured dataset.

## Project layout and checks

| Path | Purpose |
| --- | --- |
| [`app/`](app/) | FastAPI server, TRACE interface, and PDF export. |
| [`src/xai_vit/`](src/xai_vit/) | Model loading, explainers, evaluation, and CLI. |
| [`configs/`](configs/) | Benchmark, development, and demo profiles. |
| [`samples/`](samples/) | Demonstration photos with [source credits](samples/CREDITS.md). |
| [`tests/`](tests/) | Unit, pipeline, and web API tests. |

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not weights and not gpu"
.\.venv\Scripts\python.exe -m ruff check src tests app
```

Model weights, ImageNet files, generated benchmark results, and personal uploads stay in local storage. The committed files under `demo_cache/` are the manifest and analyses for the nine bundled examples.

## Credits

- Transformer LRP uses the [vendored Chefer implementation and MIT notice](src/xai_vit/vendor/chefer/LICENSE). See the [local changes](src/xai_vit/vendor/chefer/PATCHES.md).
- [Inter](app/web/assets/fonts/OFL-inter.txt) and [Baskervville](app/web/assets/fonts/OFL-baskervville.txt) are distributed under the SIL Open Font License.
- The [sample image credits](samples/CREDITS.md) identify the generated demo assets and the three public-domain web photos.
