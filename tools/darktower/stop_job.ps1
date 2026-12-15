# DARKTOWER: stop one Precognition job cleanly. Stops its scheduled task and any python process that
# is running a precog command (matched on the command line, never by image name alone, so nothing
# else on the machine is touched). Safe mid-generation: artifact writes are atomic and every step resumes.
param([string]$Name)
Stop-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*-m precog*' } |    # no space after "precog": "-m precog.lm.idea" and "-m precog.lm.worker" must match too
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; "stopped pid $($_.ProcessId)" }
