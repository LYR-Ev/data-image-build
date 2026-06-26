# ================================================================
#   Rock Particle Synthetic Dataset Generator - Launcher (PowerShell)
#   Usage: .\run_generation.ps1 -NumImages 20 -Engine EEVEE
# ================================================================

param(
    [int]$NumImages = 1000,
    [ValidateSet("EEVEE", "CYCLES")]
    [string]$Engine = "EEVEE",
    [int]$Samples = 0,
    [ValidateSet("DEBUG", "INFO", "WARNING", "ERROR")]
    [string]$LogLevel = "INFO",
    [int]$Seed = -1,
    [switch]$Validate,
    [switch]$Help
)

function Show-Help {
    Write-Host ""
    Write-Host "Usage: .\run_generation.ps1 [options]" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -NumImages N       Number of images (default: 1000)"
    Write-Host "  -Engine E          EEVEE or CYCLES (default: EEVEE)"
    Write-Host "  -Samples S         Cycles samples (CYCLES only)"
    Write-Host "  -LogLevel L        DEBUG/INFO/WARNING/ERROR"
    Write-Host "  -Seed S            Random seed (-1 = random)"
    Write-Host "  -Validate          Enable Ollama/Qwen quality check"
    Write-Host "  -Help              Show this help"
    Write-Host ""
    Write-Host "Examples:"
    Write-Host "  .\run_generation.ps1 -NumImages 20 -Seed 42" -ForegroundColor Green
    Write-Host "  .\run_generation.ps1 -NumImages 500 -Engine CYCLES" -ForegroundColor Green
    Write-Host "  .\run_generation.ps1 -NumImages 100 -Validate" -ForegroundColor Green
    Write-Host ""
}

if ($Help) { Show-Help; exit 0 }

Write-Host "`n====================================================" -ForegroundColor Yellow
Write-Host "  Rock Particle Dataset Generator" -ForegroundColor Yellow
Write-Host "====================================================" -ForegroundColor Yellow

# ---- Find Blender ----
$BlenderCmd = Get-Command blender -ErrorAction SilentlyContinue |
              Select-Object -ExpandProperty Source

if (-not $BlenderCmd) {
    # Search common paths
    $SearchPaths = @(
        "C:\Program Files\Blender Foundation",
        "D:\soft\Blender Foundation",
        "$env:LOCALAPPDATA\Blender Foundation"
    )
    foreach ($BasePath in $SearchPaths) {
        if (Test-Path $BasePath) {
            $Found = Get-ChildItem $BasePath -Filter "blender.exe" -Recurse -ErrorAction SilentlyContinue |
                     Select-Object -First 1 -ExpandProperty FullName
            if ($Found) {
                $BlenderCmd = $Found
                break
            }
        }
    }
}

if (-not $BlenderCmd -or -not (Test-Path $BlenderCmd)) {
    Write-Host "[ERROR] Blender not found!" -ForegroundColor Red
    Write-Host "Install from: https://www.blender.org/download/" -ForegroundColor Cyan
    Write-Host "Then add to system PATH." -ForegroundColor Cyan
    exit 1
}

Write-Host "[OK] Blender: $BlenderCmd" -ForegroundColor Green

# ---- Build arguments ----
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PyScript = Join-Path $ScriptDir "generate.py"

# Use short flags (-b -P) for better compatibility
# Use '--' to separate Blender args from script args (Blender 5.x requirement)
$ArgsList = @("-b", "-P", $PyScript, "--",
              "--num_images", $NumImages,
              "--engine", $Engine,
              "--log_level", $LogLevel)

if ($Samples -gt 0) {
    $ArgsList += @("--samples", $Samples)
}
if ($Seed -ge 0) {
    $ArgsList += @("--seed", $Seed)
}
if ($Validate) {
    $ArgsList += @("--validate")
}

Write-Host ""
Write-Host "Config: images=$NumImages engine=$Engine log=$LogLevel" -ForegroundColor White
if ($Samples -gt 0) { Write-Host "        samples=$Samples" -ForegroundColor White }
if ($Seed -ge 0)     { Write-Host "        seed=$Seed" -ForegroundColor White }
if ($Validate)      { Write-Host "        qwen_validate=ON" -ForegroundColor White } else { Write-Host "        qwen_validate=OFF" -ForegroundColor Gray }
Write-Host ""

# ---- Run ----
Write-Host "Starting generation... (Ctrl+C to stop)" -ForegroundColor Yellow
Write-Host "---------------------------------------------------" -ForegroundColor DarkGray

& $BlenderCmd $ArgsList

$ExitCode = $LASTEXITCODE

Write-Host ""
Write-Host "---------------------------------------------------" -ForegroundColor DarkGray
if ($ExitCode -eq 0) {
    Write-Host "[DONE] Generation complete!" -ForegroundColor Green
    Write-Host "Output: $(Join-Path $ScriptDir 'dataset')" -ForegroundColor Green
} else {
    Write-Host "[FAIL] Exit code: $ExitCode" -ForegroundColor Red
    Write-Host "Check log: $(Join-Path $ScriptDir 'dataset\generation.log')" -ForegroundColor Yellow
}
Write-Host "---------------------------------------------------" -ForegroundColor DarkGray
