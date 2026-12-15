#!/usr/bin/env bash
# Send Precognition work to DARKTOWER (RTX 3090) and read it back. Run from DARKSIDE in Git Bash.
#
#   dispatch.sh sync                      copy the current working tree's code to DARKTOWER
#   dispatch.sh submit <name> <job.cmd>   sync, upload the job file, start it as a scheduled task
#   dispatch.sh status [name] [file]      task state, GPU, the tail of the job log, and of one more file in jobs/
#   dispatch.sh fetch <remote> <local>    scp a file or folder back (paths under D:/Precognition)
#
# Rules (from MO57's DARKTOWER notes): ssh sessions there cannot see the share, so files move by scp;
# long jobs must be scheduled tasks; check nvidia-smi before assuming the GPU is free.
# Images are NOT pixel-identical between the 3090 and the 4090, so an experiment's generations must
# all come from one machine. DARKTOWER keeps its own data/ and its own precog.db.
set -u
R=darktower
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

sync_code() {
  tar -C "$REPO" --exclude=.git --exclude=__pycache__ --exclude=.pytest_cache --exclude=reports -czf /tmp/precog_code.tgz . &&
  scp -q /tmp/precog_code.tgz $R:D:/Precognition/precog_code.tgz &&
  ssh $R "New-Item -ItemType Directory -Force D:\Precognition\Precognition | Out-Null; tar -xzf D:\Precognition\precog_code.tgz -C D:\Precognition\Precognition; Remove-Item D:\Precognition\precog_code.tgz; 'code synced'"
}

case "${1:-}" in
  sync) sync_code ;;
  submit)
    name="$2"; job="$3"
    sync_code || exit 1
    scp -q "$job" "$R:D:/Precognition/jobs/$name.cmd" &&
    ssh $R "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; powershell -ExecutionPolicy Bypass -File D:\Precognition\Precognition\tools\darktower\run_job.ps1 -Name $name -Job D:\Precognition\jobs\\$name.cmd" ;;
  status)
    name="${2:-}"; extra="${3:-}"
    ssh $R "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; Get-ScheduledTask -TaskName 'precog*' -ErrorAction SilentlyContinue | Select TaskName,State | Format-Table -HideTableHeaders; if ('$name') { Get-Content D:\Precognition\jobs\\$name.log -Tail 15 }; if ('$extra') { '--- $extra'; Get-Content D:\Precognition\jobs\\$extra -Tail 15 }" ;;
  fetch) scp -q -r "$R:D:/Precognition/$2" "$3" ;;
  *) sed -n '2,8p' "$0" ;;
esac
