# DARKTOWER: run a job .cmd file as a one-shot scheduled task so it outlives the SSH session
# (a Start-Process child dies with the session). Same pattern as MO57's Tools/darktower/wangp_run_job.ps1.
# Usage: powershell -File run_job.ps1 -Name precog_spatial -Job D:\Precognition\jobs\precog_spatial.cmd
param([string]$Name, [string]$Job)
$log = [System.IO.Path]::ChangeExtension($Job, '.log')
# "call" first: cmd /c strips the outer quotes when its argument starts with one, which breaks the line.
# "< nul": if a step ends with the Ctrl-C exit code, cmd asks "Terminate batch job (Y/N)?" and would wait on the hidden console for 72 hours.
$cmd = "/c call `"$Job`" > `"$log`" 2>&1 < nul"
$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument $cmd -WorkingDirectory 'D:\Precognition\Precognition'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 72) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Unregister-ScheduledTask -TaskName $Name -Confirm:$false -ErrorAction SilentlyContinue
Register-ScheduledTask -TaskName $Name -Action $action -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $Name
Start-Sleep -Seconds 3
(Get-ScheduledTask -TaskName $Name).State
