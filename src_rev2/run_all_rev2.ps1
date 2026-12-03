# src_rev2 (Task 56): master runner of the revision-2 GPU runs, in the fixed order of results_rev2\DECISIONS_rev2.md:
#   seed 3, 4, 5, 6, 7, 8, 9 (run_rev2.ps1 -Step seed), then draw2, then bsubset at chunk 25
#   (if the chunk-25 bpilot fails: bsubset at chunk 10, once).
# Rules:
#   - refuses to run unless results_rev2\DECISIONS_rev2.md has md5 9cae6f49972a81a7c9acc9bb0ca95ebb;
#   - never starts a step at or after 2026-12-08 18:00 (Amman time = this computer's local time); then writes
#     results_rev2\STOPPED.txt ("cut-off reached") with the finished and unfinished steps;
#   - a failed step (non-zero exit) is retried up to 2 more times (run_rev2.ps1 steps skip finished files); after the
#     third failure the runner stops and writes results_rev2\STOPPED.txt (step, exit code, last 30 output lines);
#   - idempotent: a finished step leaves results_rev2\steps\<step>.done; a new start continues at the first unfinished
#     step; a lock file (results_rev2\RUNNER.lock) prevents two runners at the same time;
#   - writes results_rev2\STATUS.txt at every step start and end;
#   - keeps Windows awake while it runs with SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) on its own
#     thread (kernel32, via Add-Type); the request ends when the runner ends; the power plan is not changed;
#   - runs only src_rev2\run_rev2.ps1 (which runs only src_rev2 modules) and writes only under results_rev2.
# All output (the runner's lines and the merged stdout/stderr of every step) goes to standard output; the launch
# command appends it to results_rev2\run_all.log (see handoff\53_gpu_launch.md).
# Dry run (prints the plan and the cut-off check, starts nothing, writes nothing):
#   powershell -NoProfile -ExecutionPolicy Bypass -File src_rev2\run_all_rev2.ps1 -DryRun [-FakeNow "2026-12-08 18:00:00"]
param(
    [switch]$DryRun,
    [string]$FakeNow = ""
)
$ErrorActionPreference = "Continue"
$Root = "C:\attn_faithfulness_nids"
Set-Location $Root
$R = Join-Path $Root "results_rev2"
$DecisionsMd5 = "9cae6f49972a81a7c9acc9bb0ca95ebb"
$Cutoff = [datetime]::ParseExact("2026-12-08 18:00:00", "yyyy-MM-dd HH:mm:ss", $null)
$MaxAttempts = 3
$Steps = @(
    @{ Name = "seed3"; Args = @("-Step", "seed", "-Seed", "3") },
    @{ Name = "seed4"; Args = @("-Step", "seed", "-Seed", "4") },
    @{ Name = "seed5"; Args = @("-Step", "seed", "-Seed", "5") },
    @{ Name = "seed6"; Args = @("-Step", "seed", "-Seed", "6") },
    @{ Name = "seed7"; Args = @("-Step", "seed", "-Seed", "7") },
    @{ Name = "seed8"; Args = @("-Step", "seed", "-Seed", "8") },
    @{ Name = "seed9"; Args = @("-Step", "seed", "-Seed", "9") },
    @{ Name = "draw2"; Args = @("-Step", "draw2") },
    @{ Name = "bsubset_chunk25"; Args = @("-Step", "bsubset", "-Chunk", "25") }
)
$Fallback = @{ Name = "bsubset_chunk10"; Args = @("-Step", "bsubset", "-Chunk", "10") }

function Now() {
    if ($FakeNow) { return [datetime]::ParseExact($FakeNow, "yyyy-MM-dd HH:mm:ss", $null) }
    return Get-Date
}
function Stamp() { return (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") }
# all output goes straight to the process stdout, so that functions whose return value is used do not swallow it
function Out-Line([string]$m) { [Console]::Out.WriteLine($m); [Console]::Out.Flush() }
function Say([string]$m) { Out-Line ("[run_all {0}] {1}" -f (Stamp), $m) }
function Done([string]$name) { return Test-Path (Join-Path $R "steps\$name.done") }
function BsubsetDone() { return (Done "bsubset_chunk25") -or (Done "bsubset_chunk10") }

function Write-Ascii([string]$path, [string[]]$lines) {
    if ($DryRun) { return }
    Set-Content -Path $path -Value $lines -Encoding ascii
}
function Write-Status([string]$current, [string]$currentStart, [string]$lastDone) {
    Write-Ascii (Join-Path $R "STATUS.txt") @(
        "runner pid: $PID",
        "current step: $current",
        "current step started: $currentStart",
        "last finished step: $lastDone",
        "last update: $(Stamp)",
        "cut-off for starting a step: $($Cutoff.ToString('yyyy-MM-dd HH:mm:ss'))")
}
function Step-Lists() {
    $fin = @(); $unf = @()
    foreach ($s in $Steps) {
        $d = if ($s.Name -eq "bsubset_chunk25") { BsubsetDone } else { Done $s.Name }
        if ($d) { $fin += $s.Name } else { $unf += $s.Name }
    }
    if (Done "bsubset_chunk10") { $fin += "bsubset_chunk10 (fallback)" }
    return @($fin, $unf)
}
function Stop-Runner([string[]]$lines, [int]$code) {
    $l = Step-Lists
    Write-Ascii (Join-Path $R "STOPPED.txt") (@("stopped: $(Stamp)") + $lines + @("finished steps: $($l[0] -join ', ')",
        "unfinished steps: $($l[1] -join ', ')"))
    Say ("STOPPED: " + ($lines -join " | "))
    exit $code
}

# ---- keep the system awake (thread execution state; released when this process ends)
if (-not $DryRun) {
    Add-Type -Namespace Rev2 -Name Power -MemberDefinition @"
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
"@
}
function Keep-Awake([bool]$on) {
    if ($DryRun) { return }
    $flags = if ($on) { [uint32]2147483649 } else { [uint32]2147483648 }   # 0x80000001 / 0x80000000
    [void][Rev2.Power]::SetThreadExecutionState($flags)
}

# ---- checks before anything runs
$md5 = (Get-FileHash -Path (Join-Path $R "DECISIONS_rev2.md") -Algorithm MD5).Hash.ToLower()
Say "decisions md5 $md5 (expected $DecisionsMd5)"
if ($md5 -ne $DecisionsMd5) {
    if (-not $DryRun) { Write-Ascii (Join-Path $R "STOPPED.txt") @("refused: $(Stamp)", "DECISIONS_rev2.md md5 $md5 differs from $DecisionsMd5") }
    Say "REFUSED: DECISIONS_rev2.md md5 differs"
    exit 5
}
$lock = Join-Path $R "RUNNER.lock"
if (Test-Path $lock) {
    $other = [int](Get-Content $lock -TotalCount 1)
    $p = Get-Process -Id $other -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -like "powershell*" -and $other -ne $PID) { Say "REFUSED: another runner is active (pid $other)"; exit 6 }
}
if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path (Join-Path $R "steps") | Out-Null
    Set-Content -Path $lock -Value $PID -Encoding ascii
    $old = Join-Path $R "STOPPED.txt"
    if (Test-Path $old) { Move-Item $old (Join-Path $R ("STOPPED_before_" + (Get-Date).ToString("yyyyMMdd_HHmmss") + ".txt")) }
}
Remove-Item Env:\CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
Remove-Item Env:\ATTN_REV2_RESULTS -ErrorAction SilentlyContinue
$env:PYTHONUNBUFFERED = "1"

# ---- plan
$plan = foreach ($s in $Steps) {
    $d = if ($s.Name -eq "bsubset_chunk25") { BsubsetDone } else { Done $s.Name }
    "{0,-16} {1,-9} run_rev2.ps1 {2}" -f $s.Name, $(if ($d) { "done" } else { "todo" }), ($s.Args -join " ")
}
Say "plan (fixed order):"
$plan | ForEach-Object { Say "  $_" }
Say ("  fallback: {0} run_rev2.ps1 {1} (only if the chunk-25 bpilot fails)" -f $Fallback.Name, ($Fallback.Args -join " "))
$next = ($Steps | Where-Object { -not $(if ($_.Name -eq "bsubset_chunk25") { BsubsetDone } else { Done $_.Name }) } |
         Select-Object -First 1)
$now = Now
Say ("cut-off check: now {0}, cut-off {1}, a new step may start: {2}" -f $now.ToString("yyyy-MM-dd HH:mm:ss"),
     $Cutoff.ToString("yyyy-MM-dd HH:mm:ss"), ($now -lt $Cutoff))
if ($DryRun) {
    Say ("dry run: next step would be {0}; nothing started, nothing written" -f $(if ($next) { $next.Name } else { "none (all done)" }))
    exit 0
}

# ---- run
function Run-Step($s) {
    $code = 0
    for ($a = 1; $a -le $MaxAttempts; $a++) {
        $script:tail = New-Object System.Collections.Generic.Queue[string]
        $start = Stamp
        Write-Status "$($s.Name) (attempt $a of $MaxAttempts)" $start $script:lastDone
        Say "start $($s.Name) attempt ${a}: run_rev2.ps1 $($s.Args -join ' ')"
        Keep-Awake $true
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "src_rev2\run_rev2.ps1") @($s.Args) 2>&1 |
            ForEach-Object {
                $line = "$_"
                $script:tail.Enqueue($line)
                while ($script:tail.Count -gt 30) { [void]$script:tail.Dequeue() }
                Out-Line $line
            }
        $code = $LASTEXITCODE
        if ($code -eq 0) {
            Set-Content -Path (Join-Path $R "steps\$($s.Name).done") -Value "finished $(Stamp), attempt $a" -Encoding ascii
            $script:lastDone = "$($s.Name) at $(Stamp)"
            Write-Status "none" "" $script:lastDone
            Say "finished $($s.Name) (attempt $a)"
            return 0
        }
        Say "FAILED $($s.Name) attempt $a with exit code $code"
        if ($s.Name -eq "bsubset_chunk25" -and (Bpilot25-Failed)) {
            Say "the chunk-25 bpilot failed: no further attempts at chunk 25"
            return $code
        }
        if ($a -lt $MaxAttempts -and (Now) -ge $Cutoff) {
            Stop-Runner @("cut-off reached before a retry of $($s.Name)", "last exit code: $code") 4
        }
    }
    return $code
}
function Bpilot25-Failed() {
    foreach ($y in "2017", "2018") {
        $f = Join-Path $R "stage9\adaptive_bsubset\$y\bpilot_chunk25.csv"
        if (Test-Path $f) {
            $row = Import-Csv $f | Select-Object -First 1
            if ($row.pass_shared -ne "True" -or $row.pass_reserved -ne "True") { return $true }
        }
    }
    $lg = Join-Path $R "stage9\adaptive_bsubset\log_bpilot.txt"
    if (Test-Path $lg) {
        $last = Get-Content $lg -Tail 5
        if ($last -match "bpilot memory limits failed|shared GPU memory") { return $true }
    }
    return $false
}

$script:lastDone = "none in this session"
foreach ($s in $Steps) {
    if ($s.Name -eq "bsubset_chunk25") {
        if (BsubsetDone) { Say "skip bsubset (done)"; continue }
        if (-not (Done "bsubset_chunk25") -and -not (Test-Path (Join-Path $R "steps\bsubset_chunk25.pilotfailed"))) {
            if ((Now) -ge $Cutoff) { Stop-Runner @("cut-off reached: $($s.Name) not started") 4 }
            $c = Run-Step $s
            if ($c -eq 0) { continue }
            if (-not (Bpilot25-Failed)) {
                Stop-Runner (@("step $($s.Name) failed $MaxAttempts times", "exit code: $c", "last 30 output lines:") + @($script:tail)) 2
            }
            Set-Content -Path (Join-Path $R "steps\bsubset_chunk25.pilotfailed") -Value "bpilot at chunk 25 failed $(Stamp)" -Encoding ascii
        }
        if ((Now) -ge $Cutoff) { Stop-Runner @("cut-off reached: $($Fallback.Name) not started") 4 }
        $c = Run-Step $Fallback
        if ($c -ne 0) {
            Stop-Runner (@("step $($Fallback.Name) failed $MaxAttempts times", "exit code: $c", "last 30 output lines:") + @($script:tail)) 2
        }
        continue
    }
    if (Done $s.Name) { Say "skip $($s.Name) (done)"; continue }
    if ((Now) -ge $Cutoff) { Stop-Runner @("cut-off reached: $($s.Name) not started") 4 }
    $c = Run-Step $s
    if ($c -ne 0) {
        Stop-Runner (@("step $($s.Name) failed $MaxAttempts times", "exit code: $c", "last 30 output lines:") + @($script:tail)) 2
    }
}
Keep-Awake $false
Write-Status "none (all steps finished)" "" $script:lastDone
Remove-Item $lock -ErrorAction SilentlyContinue
Say "all steps finished"
exit 0
