<#
.SYNOPSIS
  1-Click RTX 3060 Training Pipeline for Egnater Tweaker 40 (AC, Brit, USA) in aida-x-train.

.USAGE
  .\train_tweaker_rtx3060.ps1 -Voicing ac -Arch lstm48
  .\train_tweaker_rtx3060.ps1 -Voicing all -Arch wavenet_a1
#>
param(
    [ValidateSet("ac", "brit", "usa", "all")]
    [string]$Voicing = "all",

    [ValidateSet("lstm48", "wavenet_a1")]
    [string]$Arch = "lstm48",

    [switch]$Restart
)

$ErrorActionPreference = "Stop"

# Verify CUDA / RTX 3060
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available!'; print('GPU:', torch.cuda.get_device_name(0))"

$targets = if ($Voicing -eq "all") { @("ac", "brit", "usa") } else { @($Voicing) }

foreach ($v in $targets) {
    $cfg = "configs/tweaker40_${v}_${Arch}_hq.json"
    $exp = "runs/tweaker40_${v}_${Arch}_hq"

    Write-Host "`n========================================" -ForegroundColor Cyan
    Write-Host " Egnater Tweaker 40 [$($v.ToUpper())] ($Arch)" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan

    python -m core prepare  --config $cfg --experiment $exp --force
    if ($LASTEXITCODE -ne 0) { throw "prepare failed for $v" }
    python -m core validate --experiment $exp
    if ($LASTEXITCODE -ne 0) { throw "validate failed for $v" }
    if ($Restart) {
        python -m core train --experiment $exp --restart
    } else {
        python -m core train --experiment $exp
    }
    if ($LASTEXITCODE -ne 0) { throw "train failed for $v" }
    python -m core evaluate --experiment $exp
    if ($LASTEXITCODE -ne 0) { throw "evaluate failed for $v" }
    python -m core export   --experiment $exp
    if ($LASTEXITCODE -ne 0) { throw "export failed for $v" }
}

Write-Host "`nDone! Exported .aidax models are in runs/tweaker40_*_${Arch}_hq/artifacts/" -ForegroundColor Green
