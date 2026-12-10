# NeuroScope AI — Brain Tumor MRI Research Workstation

Research software only. Not a medical device, diagnostic tool or treatment-planning system.

## Current implementation

| Component | Implementation | Validation status |
| --- | --- | --- |
| MRI viewer | NIfTI, axial/coronal/sagittal views | Local verification required |
| Segmentation | 3D MONAI U-Net, FLAIR, CPU or CUDA | External local checkpoint required |
| Classification | EfficientNet-B0, four image classes | Training and independent evaluation required |
| Measurements | Mask volume, bounding box, centroid | Research estimates |
| Localization | Registered atlas overlap | Requires verified registration and label mapping |
| Reporting | Research findings, browser print/PDF, JSON, NIfTI mask | Local print and integration verification required |
| Model inventory | Checkpoint presence and requested device | Presence is not readiness |
| Decision engine | Explicit uncertainty and conflicting findings | Research only |

No trained weights or medical images are distributed in this repository. A missing predicted mask does not establish that a patient is healthy. Linked FLAIR slice classification is excluded from the combined conclusion until domain compatibility is established.

## Architecture

React 19 / TypeScript / Vite -> FastAPI -> NiBabel / NumPy / PyTorch / MONAI / torchvision.
The server keeps one temporary study in memory, with a 600-second idle expiration. No authentication or persistent patient registry is provided. Use trusted localhost only.

## Windows setup

Use Python 3.12, Node.js 22, Git and optionally a compatible NVIDIA CUDA environment.
Preserve the existing isolated training environment if available. Install compatible PyTorch, torchvision and MONAI builds separately according to their official installation instructions; do not blindly replace an existing working CUDA installation.

From repository root:

```powershell
$Python = "C:\NeuroScopeAI\train-env\Scripts\python.exe"
& $Python -m pip install -r backend/requirements.txt
& $Python -m pip install pytest httpx scipy
Push-Location frontend
npm.cmd install
Pop-Location
```

## Verify and launch

```powershell
powershell -ExecutionPolicy Bypass -File .\verify_project.ps1
```

Set the segmentation checkpoint to the actual previously trained file (replace the example path):

```powershell
$env:NEUROSCOPE_MODEL_PATH = "C:\path\to\best_val.pt"
powershell -ExecutionPolicy Bypass -File .\start_neuroscope.ps1
```

The launcher opens http://127.0.0.1:5173/ and uses API port 8000.
Missing checkpoints produce warnings; the viewer can run without inference weights.
Optional parameters: -Python, -Segmentation, -Classifier, -ClassifierDevice (cpu/cuda/auto).
The classifier defaults to CPU to conserve GPU memory. Segmentation automatically selects CUDA or CPU, caches the model, and stitches sliding-window predictions in CPU memory. Override with -SegmentationDevice cpu or cuda. CPU inference may be slow; GPU training remains recommended.

## Training

See [segmentation training instructions](backend/training/README.md) and [classifier instructions](backend/training/CLASSIFIER.md).
The four classifier labels are glioma, meningioma, pituitary and no_tumor. Use licensed, de-identified MRI data and verified patient identifiers. BraTS alone cannot supply all four labels.

```powershell
& .\backend\training\run_classifier.ps1 -Metadata "C:\NeuroScopeAI\classification-data\metadata.csv"
```

Default classifier checkpoint: C:\NeuroScopeAI\classifier\efficientnet_b0.pt.
Training exports history and test metrics JSON. Image-level metrics are not patient-level diagnostic accuracy.

## Workflow

1. Inspect a de-identified NIfTI study.
2. Confirm FLAIR modality and run research segmentation.
3. Inspect predicted mask and measurements.
4. Optionally compare a matching reference mask and use a verified registered atlas.
5. Generate the research report and select Print / Save as PDF.
6. Use 2D Classification separately after training a compatible classifier.
7. Review Model Registry and Model Performance.

## Verification and remaining work

GitHub Actions runs Python compilation, checkpoint-free backend tests and frontend build. These checks do not establish GPU performance, model accuracy or clinical validity.
Before final delivery, verify CI results, run the Windows preflight, train and evaluate the classifier, repeat held-out segmentation evaluation, inspect atlas registration, and test report printing and end-to-end inference on the actual machine.

Never commit patient images, private datasets, credentials or identifiable medical information.
