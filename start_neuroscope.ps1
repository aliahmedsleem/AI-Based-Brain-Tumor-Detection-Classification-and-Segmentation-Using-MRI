param(
    [string]$Python = "C:\NeuroScopeAI\train-env\Scripts\python.exe",
    [string]$Segmentation = $env:NEUROSCOPE_MODEL_PATH,
    [string]$Classifier = $env:NEUROSCOPE_CLASSIFIER_PATH,
    [ValidateSet("cpu","cuda","auto")][string]$ClassifierDevice = "cpu",
    [ValidateSet("cpu","cuda","auto")][string]$SegmentationDevice = "auto"
)
$ErrorActionPreference = "Stop"
$backend = Join-Path $PSScriptRoot "backend"
$frontend = Join-Path $PSScriptRoot "frontend"
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python environment missing" }
$node = (Get-Command node.exe -ErrorAction Stop).Source
$vite = Join-Path $frontend "node_modules\vite\bin\vite.js"
if (!(Test-Path -LiteralPath $vite)) { throw "Run npm install inside frontend first" }
foreach ($port in @(8000,5173)) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $port is already in use. Stop the existing service first."
    }
}
if (!$Classifier) { $Classifier = "C:\NeuroScopeAI\classifier\efficientnet_b0.pt" }
foreach ($item in @($Segmentation,$Classifier)) {
    if (!$item -or !(Test-Path -LiteralPath $item -PathType Leaf)) { Write-Warning "Model checkpoint not configured or missing: $item" }
}
if ($Segmentation) { $env:NEUROSCOPE_MODEL_PATH = [IO.Path]::GetFullPath($Segmentation) }
$env:NEUROSCOPE_CLASSIFIER_PATH = [IO.Path]::GetFullPath($Classifier)
$env:NEUROSCOPE_CLASSIFIER_DEVICE = $ClassifierDevice
$env:NEUROSCOPE_SEGMENTATION_DEVICE = $SegmentationDevice
$api = $null
$ui = $null
try {
    $api = Start-Process -FilePath $Python -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-use-colors" -WorkingDirectory $backend -PassThru
    $ready = $false
    for ($i=0; $i -lt 60; $i++) {
        if ($api.HasExited) { throw "Backend exited during startup" }
        try {
            $response = Invoke-WebRequest -Uri "http://127.0.0.1:8000/openapi.json" -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) { $ready = $true; break }
        } catch { Start-Sleep -Seconds 1 }
    }
    if (!$ready) { throw "Backend readiness timeout" }
    $ui = Start-Process -FilePath $node -ArgumentList "node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort" -WorkingDirectory $frontend -PassThru
    $ready = $false
    for ($i=0; $i -lt 30; $i++) {
        if ($ui.HasExited) { throw "Frontend exited during startup" }
        try {
            $response = Invoke-WebRequest -Uri "http://127.0.0.1:5173/" -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) { $ready = $true; break }
        } catch { Start-Sleep -Seconds 1 }
    }
    if (!$ready) { throw "Frontend readiness timeout" }
    Start-Process "http://127.0.0.1:5173/"
    Write-Host "NeuroScope AI running locally. Ctrl+C to stop."
    while (!$api.HasExited -and !$ui.HasExited) { Start-Sleep -Seconds 1 }
    throw "A service stopped unexpectedly"
} finally {
    foreach ($process in @($ui,$api)) {
        if ($null -ne $process -and !$process.HasExited) { Stop-Process -Id $process.Id -ErrorAction SilentlyContinue }
    }
}
