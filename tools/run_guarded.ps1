<#
.SYNOPSIS
  Run a project module under guarded_run.py (eval-partition guard) with the storage watchdog.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_guarded.ps1 -Name step2 -Module voice_auth.training.a01_scope -ModuleArgs calibrate,--home,"D:\...\demo_home",--workers,8
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Module,
    [string[]]$ModuleArgs = @(),
    [string]$Python = "C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe",
    [string]$LogDir = (Join-Path (Split-Path $PSScriptRoot -Parent | Split-Path -Parent) "_work\logs")
)
$ErrorActionPreference = "Stop"
$project = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force $LogDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$out = Join-Path $LogDir "$Name-$stamp.run.log"
$err = Join-Path $LogDir "$Name-$stamp.run.err.log"
$wd = Join-Path $LogDir "$Name-$stamp.watchdog.log"
$env:PYTHONDONTWRITEBYTECODE = "1"
$quoted = @((Join-Path $PSScriptRoot "guarded_run.py"), $Module) + $ModuleArgs | ForEach-Object { '"' + $_ + '"' }
$p = Start-Process -FilePath $Python -ArgumentList $quoted -WorkingDirectory $project -NoNewWindow -PassThru `
    -RedirectStandardOutput $out -RedirectStandardError $err
$null = $p.Handle  # keep the handle so ExitCode is available after the process ends
$watchdog = Join-Path $PSScriptRoot "a2b_watchdog.ps1"
$w = Start-Process -FilePath "powershell.exe" -NoNewWindow -PassThru -ArgumentList (
    "-NoProfile -ExecutionPolicy Bypass -File `"$watchdog`" -TargetPid $($p.Id) -WatchDrive D -LogFile `"$wd`"")
$null = $w.Handle
Start-Sleep -Seconds 3
if ($w.HasExited -and -not $p.HasExited) {
    "WATCHDOG FAILED TO START (exit $($w.ExitCode)); stopping the run"
    Stop-Process -Id $p.Id -Force
}
$p.WaitForExit()
$w.WaitForExit()
"EXIT $($p.ExitCode)  WATCHDOG $($w.ExitCode)"
"--- stdout ($out)"; Get-Content $out -Tail 30
"--- stderr ($err)"; Get-Content $err -Tail 15
"--- watchdog ($wd)"; Get-Content $wd
exit $p.ExitCode
