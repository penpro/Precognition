@echo off
rem DARKTOWER job 2, 2026-11-12. Takes over from job 1 once its spatial part is finished, so the
rem prospective test (more valuable) runs before the long ablation re-seed. Every step is resumable.
rem  1. wait for job 1's "SPATIAL DONE", then stop job 1 (it would otherwise start the X1 re-seed)
rem  2. measured phase timings on this GPU
rem  3. prospective test: 100 unseen prompts x 8 seeds, scored with selectors frozen on the base set
rem  4. X1 re-seed (seeds 2-5), as before
set PYTHONIOENCODING=utf-8
set HF_HOME=D:\Precognition\hf
set HF_HUB_OFFLINE=1
set PRECOG_SDXL_CKPT=D:\Precognition\models\sd_xl_base_1.0.safetensors
set PRECOG_DETECTOR=D:\Precognition\models\owlv2
set PRECOG_VLM=D:\Precognition\models\qwen25vl7b
set PY=D:\Precognition\.venv\Scripts\python.exe
cd /d D:\Precognition\Precognition

echo === %date% %time% waiting for job 1 spatial part
:wait
findstr /C:"SPATIAL DONE" /C:"SELFCHECK FAILED" D:\Precognition\jobs\precog_spatial_x1.log > nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -Command "Start-Sleep -Seconds 60"
  goto wait
)
powershell -NoProfile -ExecutionPolicy Bypass -File tools\darktower\stop_job.ps1 -Name precog_spatial_x1
powershell -NoProfile -Command "Start-Sleep -Seconds 15"

echo === %date% %time% START timing
%PY% -u -m precog timing --reps 5 --out D:\Precognition\results\timing_3090.json > nul 2> D:\Precognition\jobs\timing.err
type D:\Precognition\results\timing_3090.json

echo === %date% %time% START set2 run
%PY% -u -m precog run --arm A --split all --seeds 0-7 --capture --capture-steps 0-3,6 --tasks tasks\set2.jsonl 2>&1 | findstr /R "generated done Error Traceback"
echo === %date% %time% START set2 eval
%PY% -u -m precog eval 2>&1 | findstr /R "evaluated Error Traceback"
echo === %date% %time% START set2 previews
%PY% -u -m precog previews --arms A --steps 3,6 2>&1 | findstr /R "previews Error Traceback"
%PY% -u -m precog eval 2>&1 | findstr /R "evaluated Error Traceback"
echo === %date% %time% START prospective analysis
%PY% -u -m precog prospective --frozen frozen\selectors_v1.npz --prefix s2- --seeds 0-7 --costs D:\Precognition\results\timing_3090.json --out D:\Precognition\results\prospective_set2.json > nul 2> D:\Precognition\jobs\prospective.err
echo === %date% %time% PROSPECTIVE DONE

echo === %date% %time% START x1 seeds 2-5
%PY% -u -m precog x1 --seeds 2-5 2>&1 | findstr /R "X1: done Error Traceback"
echo === %date% %time% START x1 eval
%PY% -u -m precog eval 2>&1 | findstr /R "evaluated Error Traceback"
%PY% -u -m precog analyze x1 --out D:\Precognition\results\x1_seeds2-5.json > nul 2> D:\Precognition\jobs\x1_analysis.err
echo === %date% %time% ALL DONE
