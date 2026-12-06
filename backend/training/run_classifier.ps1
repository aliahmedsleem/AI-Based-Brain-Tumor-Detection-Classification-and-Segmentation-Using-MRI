param(
    [Parameter(Mandatory=$true)][string]$Metadata,
    [string]$Python = "C:\NeuroScopeAI\train-env\Scripts\python.exe",
    [string]$OutputDir = "C:\NeuroScopeAI\classifier",
    [ValidateRange(1,500)][int]$Epochs = 15,
    [ValidateRange(1,128)][int]$BatchSize = 16,
    [switch]$Pretrained
)
$ErrorActionPreference = "Stop"
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python environment not found" }
if (!(Test-Path -LiteralPath $Metadata -PathType Leaf)) { throw "Verified patient metadata CSV required" }
$Metadata = (Resolve-Path -LiteralPath $Metadata).Path
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$Manifest = Join-Path $OutputDir "manifest.csv"
$Weights = Join-Path $OutputDir "efficientnet_b0.pt"
if (Test-Path -LiteralPath $Weights) { throw "Checkpoint already exists. Select a new OutputDir to avoid overwriting." }
& $Python -c "import torch, torchvision, PIL; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "Dependency or CUDA check failed. No packages were changed." }
& $Python (Join-Path $PSScriptRoot "prepare_classifier_manifest.py") --metadata $Metadata --output $Manifest
if ($LASTEXITCODE -ne 0) { throw "Manifest preparation failed" }
$TrainArgs = @((Join-Path $PSScriptRoot "train_classifier.py"), "--manifest", $Manifest, "--output", $Weights, "--epochs", $Epochs, "--batch-size", $BatchSize)
if ($Pretrained) { $TrainArgs += "--pretrained" }
& $Python @TrainArgs
if ($LASTEXITCODE -ne 0) { throw "Classifier training failed" }
Write-Host "Research checkpoint: $Weights"
Write-Host "Review held-out metrics before enabling inference."
