# src_rev2 (Task 55): GPU run order for Task 56. NOT run in Task 55 (no GPU work there).
# Usage from C:\attn_faithfulness_nids in Windows PowerShell 5.1:
#   powershell -ExecutionPolicy Bypass -File src_rev2\run_rev2.ps1 -Step check
#   powershell -ExecutionPolicy Bypass -File src_rev2\run_rev2.ps1 -Step seed -Seed 3     (then 4, 5, 6, 7, 8, 9)
#   powershell -ExecutionPolicy Bypass -File src_rev2\run_rev2.ps1 -Step draw2
#   powershell -ExecutionPolicy Bypass -File src_rev2\run_rev2.ps1 -Step bsubset -Chunk 25   (fallback -Chunk 10)
# Every step stops at the first command with a non-zero exit code. All outputs go to results_rev2 (write guard).
# The fixed seed order is 3, 4, 5, 6, 7, 8, 9 (results_rev2\DECISIONS_rev2.md item 1); run one seed completely
# before the next. Cut-off: a seed whose A8x run has not finished by 8 Dec 2026 18:00 (Amman) is not completed.
param(
    [ValidateSet("check", "seed", "draw2", "bsubset")][string]$Step,
    [int]$Seed = -1,
    [int]$Chunk = 25
)
$ErrorActionPreference = "Stop"
Set-Location C:\attn_faithfulness_nids
$py = ".venv\Scripts\python.exe"
Remove-Item Env:\CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
Remove-Item Env:\ATTN_REV2_RESULTS -ErrorAction SilentlyContinue

function Invoke-Rev2([string[]]$argv) {
    $t0 = Get-Date
    Write-Host ("[{0}] python -B -m {1}" -f $t0.ToString("yyyy-MM-dd HH:mm:ss"), ($argv -join " "))
    & $py -B -m @argv
    $code = $LASTEXITCODE
    $line = "{0},{1},{2},{3}" -f $t0.ToString("yyyy-MM-dd HH:mm:ss"), (Get-Date).ToString("yyyy-MM-dd HH:mm:ss"), $code, ($argv -join " ")
    Add-Content -Path results_rev2\run_times.csv -Value $line -Encoding ascii
    if ($code -ne 0) { throw "stopped: exit code $code for $($argv -join ' ')" }
}

if (-not (Test-Path results_rev2\run_times.csv)) {
    Set-Content -Path results_rev2\run_times.csv -Value "start,end,exit,command" -Encoding ascii
}

switch ($Step) {
    "check" {
        # GPU smoke test of the copies on seed 0 (writes only results_rev2\stage9\a8x\{year}\sanity.csv, pilot.csv,
        # results_rev2\stage9\a6x\...); same checks and limits as the published A8x and A6x runs.
        Invoke-Rev2 @("src_rev2.stage9c_a8x", "sanity")
        Invoke-Rev2 @("src_rev2.stage9c_a8x", "pilot")
        Invoke-Rev2 @("src_rev2.stage9d_a6x", "sanity")
        Invoke-Rev2 @("src_rev2.stage9d_a6x", "pilot")
    }
    "seed" {
        if ($Seed -lt 3 -or $Seed -gt 9) { throw "seed must be 3 to 9" }
        Invoke-Rev2 @("src_rev2.stage2_train", "--set", "stage2.ftt.seeds=[$Seed]")
        Invoke-Rev2 @("src_rev2.stage7b_prepare_train_2018", "--seeds", "$Seed")
        Invoke-Rev2 @("src_rev2.stage5_fullrun", "--set", "stage5.seeds=[$Seed]")
        Invoke-Rev2 @("src_rev2.stage7d_attack_2018", "--set", "stage7d.seeds=[$Seed]")
        Invoke-Rev2 @("src_rev2.stage6d_final", "--set", "stage6d.seeds=[$Seed]")
        Invoke-Rev2 @("src_rev2.stage6e_strong", "--set", "stage6e.seeds_e=[$Seed]")
        Invoke-Rev2 @("src_rev2.stage7e_defense_2018", "--set", "stage7e.seeds=[$Seed]")
        Invoke-Rev2 @("src_rev2.stage9_dplus_ablation", "gate0", "--seeds", "$Seed", "--max-hours", "3")
        Invoke-Rev2 @("src_rev2.stage9_dplus_ablation", "stageA", "--seeds", "$Seed", "--max-hours", "3")
        Invoke-Rev2 @("src_rev2.stage9c_a8x", "attack", "--seeds", "$Seed", "--max-hours", "5")
        Invoke-Rev2 @("src_rev2.stage9d_a6x", "attack", "--seeds", "$Seed", "--max-hours", "3")
    }
    "draw2" {
        # Second random draw, ranks 150 to 299, seeds 0 to 2, saved detectors (results_rev2\DECISIONS_rev2.md item 5)
        Invoke-Rev2 @("src_rev2.stage9d_a6x", "draw2_base", "--rank-range", "150", "300", "--seeds", "0", "1", "2", "--max-hours", "3")
        Invoke-Rev2 @("src_rev2.stage9d_a6x", "attack", "--rank-range", "150", "300", "--seeds", "0", "1", "2", "--max-hours", "3")
        Invoke-Rev2 @("src_rev2.stage9c_a8x", "attack", "--rank-range", "150", "300", "--seeds", "0", "1", "2", "--max-hours", "10")
    }
    "bsubset" {
        # Control b adaptive subset: first 50 rows per class, seeds 0 to 2, 3 settings, both datasets
        # (results_rev2\DECISIONS_rev2.md item 6); full-size memory pilot first, then the attack at the same chunk.
        Invoke-Rev2 @("src_rev2.stage9b_dplus_adaptive", "bpilot", "--chunk", "$Chunk", "--rows-per-class", "50")
        Invoke-Rev2 @("src_rev2.stage9b_dplus_adaptive", "attack", "--chunk", "$Chunk", "--rows-per-class", "50", "--seeds", "0", "1", "2", "--max-hours", "8")
        Invoke-Rev2 @("src_rev2.stage9b_dplus_adaptive", "summary", "--seeds", "0", "1", "2")
    }
}
