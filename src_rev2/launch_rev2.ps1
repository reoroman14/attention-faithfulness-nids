# src_rev2 (Task 56): detached launch of the master runner src_rev2\run_all_rev2.ps1.
# Usage (launch and relaunch are the same command; the runner continues at the first unfinished step):
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:\attn_faithfulness_nids\src_rev2\launch_rev2.ps1
# What it does: Start-Process starts a short-lived PowerShell (-Inner), which itself uses Start-Process to start
#   cmd.exe /c powershell.exe -NoProfile -ExecutionPolicy Bypass -File src_rev2\run_all_rev2.ps1
#       >> results_rev2\run_all.log 2>&1
# hidden, and exits at once. The runner therefore has no living parent in the shell that launched it and keeps running
# after that shell (or Claude Code) ends. cmd.exe appends stdout and stderr of the runner and of every step to
# results_rev2\run_all.log. The cmd.exe process id and the launch time go to results_rev2\launches.csv; the runner's own
# process id is in results_rev2\RUNNER.lock and results_rev2\STATUS.txt.
param([switch]$Inner)
$Root = "C:\attn_faithfulness_nids"
$R = Join-Path $Root "results_rev2"
$cmdArgs = '/c powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + $Root + '\src_rev2\run_all_rev2.ps1" >> "' +
           $R + '\run_all.log" 2>&1'
if ($Inner) {
    $p = Start-Process -FilePath cmd.exe -ArgumentList $cmdArgs -WorkingDirectory $Root -WindowStyle Hidden -PassThru
    $f = Join-Path $R "launches.csv"
    if (-not (Test-Path $f)) { Set-Content -Path $f -Value "launch_time,cmd_pid" -Encoding ascii }
    Add-Content -Path $f -Value ("{0},{1}" -f (Get-Date).ToString("yyyy-MM-dd HH:mm:ss"), $p.Id) -Encoding ascii
    exit 0
}
$l = Start-Process -FilePath powershell.exe -ArgumentList ('-NoProfile -ExecutionPolicy Bypass -File "' + $PSCommandPath + '" -Inner') `
     -WorkingDirectory $Root -WindowStyle Hidden -PassThru
# not Start-Process -Wait: in Windows PowerShell 5.1 it also waits for all descendants (the whole run)
[void]$l.WaitForExit(60000)
$last = (Get-Content (Join-Path $R "launches.csv") -Tail 1).Split(",")
Write-Output ("launched: cmd.exe pid {0} at {1} (launcher exit code {2})" -f $last[1], $last[0], $l.ExitCode)
