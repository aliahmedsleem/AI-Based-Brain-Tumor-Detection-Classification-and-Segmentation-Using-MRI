# Four-class MRI classifier (research only)

This independent 2D classifier does not replace the 3D FLAIR segmentation checkpoint.

## Data prerequisites

Use licensed, de-identified MRI images with verified patient identifiers and reference labels.
The metadata CSV must contain path,patient_id,label. Paths are relative to the CSV or absolute.
Allowed labels: glioma, meningioma, no_tumor, pituitary.
Do not invent patient identifiers from image filenames or assume each image is a different patient.
At least three distinct patients per class are required by the splitter; this minimum is not sufficient for meaningful validation.
Use a substantially larger cohort and document modality, acquisition, labeling and patient-level provenance.
BraTS tumor segmentation data alone do not establish all four classification labels.

## Windows

From the repository root, after preparing the verified metadata:

```powershell
& .\backend\training\run_classifier.ps1 -Metadata "C:\NeuroScopeAI\classification-data\metadata.csv"
```

Optional -Pretrained downloads torchvision ImageNet weights. The default trains without them.
The launcher checks torch, torchvision, Pillow and CUDA without modifying the existing environment.
Install only a torchvision build compatible with the installed torch and CUDA if the check fails.

The checkpoint is written to C:\NeuroScopeAI\classifier\efficientnet_b0.pt by default.
Review the held-out image-level macro F1 and confusion matrix. Patient-level metrics,
calibration and external validation are still required.

For experimental local inference, in the backend server terminal:

```powershell
$env:NEUROSCOPE_CLASSIFIER_PATH = "C:\NeuroScopeAI\classifier\efficientnet_b0.pt"
```

Start the existing backend using its usual command and preserve NEUROSCOPE_MODEL_PATH.
Do not enable clinical use. The linked FLAIR slice experiment is not validated for volume-level diagnosis.
