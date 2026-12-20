<#
Stops the final-benchmark Sonnet 5.5 queue (scripts/run_final_four_sonnet55_grid_run1.sh) at a set local time, so no
call is made after it (no runs after 7 am). This machine's clock runs on
German time, so -At is German time.

  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/stop_final_four_queue_at.ps1 -At 07:00
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/stop_final_four_queue_at.ps1 -DryRun   # targets now, kills nothing

It waits until -At (today; a time already past is refused), then stops the queue top-down, so nothing is left alive to
react to a child's death by starting the next step or resuming after a usage-window wait:
  1. the queue: bash running run_final_four_sonnet55_grid_run1.sh;
  2. its drivers: bash running a logs/final_four_sonnet55*_snapshot.sh copy;
  3. every Python process that calls the API for it (src.run, the Claude summary-graph runner, src.generate_briefs,
     with final_four_sonnet55 in its command line), and the claude.exe calls those started.
The big pilot's queue (run_final_bigpilot_sonnet55_grid_run1.sh, its logs/final_bigpilot_sonnet55*_snapshot.sh
drivers and the processes with final_bigpilot_sonnet55 in their command line) is stopped the same way. That queue also
starts no step after 07:00 and stops a running one itself.
A report or run check (no API call) is left to finish on its own. Calls in flight at the stop are lost and asked again
on resume; every finished answer is in the run's cache, and re-invoking the queue's line resumes from there. Note: a step
stopped after both halves finished but before its report was marked done reports again on resume, and the report
refuses to overwrite tables it already wrote: check that step's progress log before resuming.
Everything it does goes to logs/final_four_sonnet55_grid_run1.deadline.log.
#>
param(
  [string]$At = "07:00",
  [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$log = Join-Path $repo "logs\final_four_sonnet55_grid_run1.deadline.log"

function Note([string]$msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
  if (-not $DryRun) { Add-Content -Path $log -Value $line -Encoding utf8 }
  Write-Output $line
}

function Get-Queue {
  $all = @(Get-CimInstance Win32_Process -Filter "Name='bash.exe' OR Name='python.exe' OR Name='claude.exe'")
  $chain = @($all | Where-Object { $_.Name -eq 'bash.exe' -and $_.CommandLine -match 'run_final_(four|bigpilot)_sonnet55_grid_run1\.sh' })
  $drivers = @($all | Where-Object { $_.Name -eq 'bash.exe' -and $_.CommandLine -match 'final_(four|bigpilot)_sonnet55\S*_snapshot\.sh' })
  $py = @($all | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'final_(four|bigpilot)_sonnet55' -and
                                ($_.CommandLine -match '-m src\.run ' -or $_.CommandLine -match 'run_summary_graph_claude_mirror' -or
                                 $_.CommandLine -match 'src\.generate_briefs') })
  $pyIds = @($py | ForEach-Object { $_.ProcessId })
  $calls = @($all | Where-Object { $_.Name -eq 'claude.exe' -and $pyIds -contains $_.ParentProcessId })
  return @{ chain = $chain; drivers = $drivers; py = $py; calls = $calls }
}

function Describe($q) {
  foreach ($k in @('chain', 'drivers', 'py', 'calls')) {
    $ids = ($q[$k] | ForEach-Object { $_.ProcessId }) -join ', '
    if (-not $ids) { $ids = 'none' }
    Note ("  {0,-8} {1}" -f $k, $ids)
  }
}

if ($DryRun) {
  Write-Output "DRY RUN: what a stop would target right now (nothing is killed)"
  Describe (Get-Queue)
  exit 0
}

$target = [datetime]::ParseExact($At, "HH:mm", [System.Globalization.CultureInfo]::InvariantCulture)
if ($target -le (Get-Date)) { Note "the stop time $At has already passed today; not arming"; exit 2 }
Note "armed: the queue stops at $($target.ToString('yyyy-MM-dd HH:mm')) local (German) time"
while ((Get-Date) -lt $target) { Start-Sleep -Seconds 30 }

Note "stop time reached; stopping the queue top-down"
for ($round = 1; $round -le 3; $round++) {
  $q = Get-Queue
  $n = $q.chain.Count + $q.drivers.Count + $q.py.Count + $q.calls.Count
  if ($n -eq 0) { break }
  Note "round ${round}:"
  Describe $q
  # parents first, so none of them can start a new step or resume after a window wait
  foreach ($k in @('chain', 'drivers', 'py', 'calls')) {
    foreach ($p in $q[$k]) {
      try { Stop-Process -Id $p.ProcessId -Force; Note "  stopped $k $($p.ProcessId)" }
      catch { Note "  $k $($p.ProcessId) already gone" }
    }
  }
  Start-Sleep -Seconds 5
}
$left = Get-Queue
$n = $left.chain.Count + $left.drivers.Count + $left.py.Count + $left.calls.Count
if ($n -eq 0) {
  Note "done: nothing of the queue is running. Resume later with the queue's own line."
  exit 0
}
Note "WARNING: $n process(es) of the queue still running after 3 rounds:"
Describe $left
exit 1
