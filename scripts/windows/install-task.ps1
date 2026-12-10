# Registers the scheduled task "qt861" that starts run-forever.cmd when Windows starts,
# whether or not anyone is signed in. Run once, in PowerShell opened "as administrator":
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\install-task.ps1 -DataDir C:\qt861-data
#
# The task runs as the current user without storing a password (S4U logon): it can
# reach the internet and local disks, not network shares. See docs/operations.md.
param(
    [string]$DataDir = "C:\qt861-data",
    [string]$TaskName = "qt861"
)
$ErrorActionPreference = "Stop"

$script = Join-Path $PSScriptRoot "run-forever.cmd"
if (-not (Test-Path $script)) { throw "not found: $script" }
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not (Test-Path (Join-Path $repo ".venv\Scripts\qt861.exe"))) {
    throw "install the program first: .venv\Scripts\qt861.exe is missing (docs/operations.md, step 1)"
}

# The data folder for the task and for commands typed later in new windows.
[Environment]::SetEnvironmentVariable("QT861_DATA_DIR", $DataDir, "User")

$action = New-ScheduledTaskAction -Execute $script -Argument "`"$DataDir`"" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtStartup
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
# No time limit, start late if the machine was off, never stop on battery, one instance.
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Force | Out-Null
Write-Host "Task '$TaskName' registered for $user (data folder $DataDir)."
Write-Host "Start it now:   Start-ScheduledTask -TaskName $TaskName"
Write-Host "Stop it:        powershell -ExecutionPolicy Bypass -File scripts\windows\stop-task.ps1"
