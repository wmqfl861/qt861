# Stops the scheduled task "qt861" and any qt861 process it left running.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\stop-task.ps1
#
# The databases are safe to stop at any moment (SQLite with write-ahead logging); a
# decision that was interrupted is taken again at the next start if it is less than
# 50 minutes old.
param([string]$TaskName = "qt861")

Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
$left = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -in @("python.exe", "qt861.exe") -and $_.CommandLine -like "*qt861*") -or
    ($_.Name -eq "cmd.exe" -and $_.CommandLine -like "*run-forever.cmd*")
}
foreach ($process in $left) {
    Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
}
Write-Host "stopped task '$TaskName' and $(@($left).Count) leftover process(es)"
