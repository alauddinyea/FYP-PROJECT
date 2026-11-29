<#
.SYNOPSIS
  Local storage watchdog for long experiment runs (A2b). Independent of any network connection.

.DESCRIPTION
  Every -IntervalSec seconds it checks, from the moment it starts (or -Since):
    1. NVMe reset     : new stornvme event 129 in the System log
    2. Disk error     : any new Critical/Error/Warning System event from a storage provider
                        (disk, Ntfs, volmgr, partmgr, stornvme, storahci, USB storage, volsnap, ...)
    3. Drive missing  : -WatchDrive (e.g. D) is no longer accessible
    4. Low space      : free space on -WatchDrive (and C:) below -MinFreeGB
    5. Monitor failure: the event log could not be read 3 times in a row
  On the first trigger it stops -TargetPid and all of its child processes (children first),
  writes "WATCHDOG STOP: <reason>" to -LogFile and exits with code 10.
  If the target ends on its own it exits with code 0. It never deletes or changes any file
  other than appending to -LogFile.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File a2b_watchdog.ps1 -TargetPid 1234 -WatchDrive D -LogFile D:\FYP-A2B-EXPERIMENTS\watchdog.log
#>
param(
    [Parameter(Mandatory = $true)][int]$TargetPid,
    [Parameter(Mandatory = $true)][string]$WatchDrive,
    [Parameter(Mandatory = $true)][string]$LogFile,
    [double]$MinFreeGB = 5,
    [int]$IntervalSec = 5,
    [datetime]$Since = (Get-Date),      # tests only: an earlier time replays past events
    [int]$MaxSeconds = 0,               # tests only: stop watching (without action) after this long
    [switch]$NoKill                     # tests only: report the trigger but do not stop processes
)

$ErrorActionPreference = 'Stop'
$StorageProviders = '^(stornvme|disk|Ntfs|Microsoft-Windows-Ntfs|volmgr|partmgr|storahci|storport|' +
                    'USBSTOR|UASPStor|Microsoft-Windows-StorPort|volsnap|Volsnap|iaStor\w*|nvme\w*)$'
$Drive = $WatchDrive.TrimEnd(':', '\').ToUpper()

function Write-Log([string]$msg) {
    $line = "{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
    Write-Output $line
}

function Get-StorageEvents([datetime]$from) {
    # Returns new storage events; throws if the log itself cannot be read.
    try {
        $all = Get-WinEvent -FilterHashtable @{ LogName = 'System'; Level = 1, 2, 3; StartTime = $from }
    } catch {
        if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') { return @() }
        throw
    }
    return @($all | Where-Object { $_.ProviderName -match $StorageProviders })
}

function Get-ProcessTree([int]$rootId) {
    $procs = @(Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId)
    $tree = New-Object System.Collections.Generic.List[int]
    $queue = New-Object System.Collections.Generic.Queue[int]
    $queue.Enqueue($rootId)
    while ($queue.Count -gt 0) {
        $id = $queue.Dequeue(); $tree.Add($id)
        foreach ($p in $procs) { if ($p.ParentProcessId -eq $id -and -not $tree.Contains([int]$p.ProcessId)) { $queue.Enqueue([int]$p.ProcessId) } }
    }
    return , $tree.ToArray()   # the comma keeps PowerShell from unrolling the array
}

function Stop-Target([string]$reason) {
    Write-Log "WATCHDOG STOP: $reason"
    if ($NoKill) { Write-Log "(test mode -NoKill: processes left running)"; exit 10 }
    try {
        $ordered = [int[]](Get-ProcessTree $TargetPid)
        [array]::Reverse($ordered)   # children first, root last
        foreach ($id in $ordered) {
            try { Stop-Process -Id $id -Force -ErrorAction Stop; Write-Log "stopped process $id" }
            catch { Write-Log "process $id already gone" }
        }
    } catch {
        Write-Log "warning: tree enumeration failed ($($_.Exception.Message)); falling back to taskkill /T"
    }
    # Safety net: whatever is left of the tree (taskkill /T stops all descendants).
    if (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue) {
        & taskkill.exe /PID $TargetPid /T /F | Out-Null
        Write-Log "taskkill /T /F on $TargetPid (exit $LASTEXITCODE)"
    }
    exit 10
}

if (-not (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) { throw "Target process $TargetPid is not running." }
Write-Log ("WATCHDOG START: target {0}, drive {1}:, min free {2} GB, interval {3}s, events since {4:yyyy-MM-dd HH:mm:ss}" -f
           $TargetPid, $Drive, $MinFreeGB, $IntervalSec, $Since)
$started = Get-Date
$logFailures = 0
while ($true) {
    if (-not (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) { Write-Log "WATCHDOG END: target $TargetPid exited; no trigger"; exit 0 }

    # 1 + 2: storage events
    try {
        $events = Get-StorageEvents $Since
        $logFailures = 0
    } catch {
        $logFailures++
        Write-Log "warning: could not read the System log ($($_.Exception.Message)) [$logFailures/3]"
        if ($logFailures -ge 3) { Stop-Target "event log unreadable 3 times in a row (monitoring not possible)" }
        $events = @()
    }
    $resets = @($events | Where-Object { $_.ProviderName -eq 'stornvme' -and $_.Id -eq 129 })
    if ($resets.Count -gt 0) {
        Stop-Target ("NVMe reset: {0} new stornvme 129 event(s), first at {1:HH:mm:ss}" -f $resets.Count, ($resets | Sort-Object TimeCreated | Select-Object -First 1).TimeCreated)
    }
    if ($events.Count -gt 0) {
        $e = $events | Sort-Object TimeCreated | Select-Object -First 1
        Stop-Target ("disk warning/error: {0} new storage event(s); first {1} id {2} ({3}) at {4:HH:mm:ss}: {5}" -f
                     $events.Count, $e.ProviderName, $e.Id, $e.LevelDisplayName, $e.TimeCreated, (($e.Message -split "`n")[0]).Trim())
    }

    # 3: drive accessible
    if (-not (Test-Path -LiteralPath "${Drive}:\")) { Stop-Target "drive ${Drive}: is not accessible (disconnected?)" }

    # 4: free space (watched drive and C:)
    foreach ($d in @($Drive, 'C') | Select-Object -Unique) {
        try { $free = (Get-PSDrive -Name $d -PSProvider FileSystem).Free / 1GB }
        catch { Stop-Target "cannot read free space of ${d}: ($($_.Exception.Message))" }
        if ($free -lt $MinFreeGB) { Stop-Target ("low free space on {0}: {1:N1} GB < {2} GB" -f $d, $free, $MinFreeGB) }
    }

    if ($MaxSeconds -gt 0 -and ((Get-Date) - $started).TotalSeconds -ge $MaxSeconds) {
        Write-Log "WATCHDOG END: test time limit $MaxSeconds s reached; no trigger"; exit 0
    }
    Start-Sleep -Seconds $IntervalSec
}
