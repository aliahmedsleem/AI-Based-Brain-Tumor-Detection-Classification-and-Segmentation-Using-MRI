param(
    [string]$Python = "C:\NeuroScopeAI\train-env\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python environment not found" }
Push-Location (Join-Path $PSScriptRoot "backend")
try {
    Write-Host "=== Python syntax ==="
    & $Python -m compileall -q app training tests
    if ($LASTEXITCODE -ne 0) { throw "Syntax check failed" }
    Write-Host "=== Backend tests ==="
    & $Python -m pytest tests -q
    if ($LASTEXITCODE -ne 0) { throw "Backend tests failed" }
    Write-Host "=== GPU and classifier dependencies ==="
    & $Python -c "import torch, torchvision, PIL; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { throw "GPU or dependency check failed" }
} finally { Pop-Location }
Push-Location (Join-Path $PSScriptRoot "frontend")
try {
    Write-Host "=== Frontend build ==="
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend build failed" }
} finally { Pop-Location }
Write-Host "Preflight passed. This does not establish model accuracy or clinical validity."
