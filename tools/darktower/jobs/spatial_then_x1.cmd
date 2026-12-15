@echo off
rem DARKTOWER job, 2026-11-12. Every step is resumable: resubmitting continues where it stopped.
rem  1. self-check on this GPU (repeatability + capture invariance)
rem  2. spatial follow-up: 60 new spatial tasks x 8 seeds, attention + early latents at steps 0-3 and 6
rem  3. combined test X1, four more seeds per ablation, to firm up the noisy damage estimates
set PYTHONIOENCODING=utf-8
set HF_HOME=D:\Precognition\hf
set HF_HUB_OFFLINE=1
set PRECOG_SDXL_CKPT=D:\Precognition\models\sd_xl_base_1.0.safetensors
set PRECOG_DETECTOR=D:\Precognition\models\owlv2
set PRECOG_VLM=D:\Precognition\models\qwen25vl7b
set PY=D:\Precognition\.venv\Scripts\python.exe
cd /d D:\Precognition\Precognition
if not exist D:\Precognition\results mkdir D:\Precognition\results

echo === %date% %time% START selfcheck
(call)
%PY% -u -m precog selfcheck > D:\Precognition\results\selfcheck.json 2> D:\Precognition\jobs\selfcheck.err
if not %errorlevel%==0 (
  echo === SELFCHECK FAILED - stopping
  type D:\Precognition\results\selfcheck.json
  exit /b 1
)
type D:\Precognition\results\selfcheck.json

echo === %date% %time% START spatial run
%PY% -u -m precog run --arm A --split all --seeds 0-7 --capture --capture-steps 0-3,6 --tasks tasks\spatial_ext.jsonl 2>&1 | findstr /R "generated done Error Traceback"
echo === %date% %time% START spatial eval
%PY% -u -m precog eval 2>&1 | findstr /R "evaluated Error Traceback"
echo === %date% %time% START spatial previews
%PY% -u -m precog previews --arms A --steps 0,1,2,3,6 2>&1 | findstr /R "previews Error Traceback"
%PY% -u -m precog eval 2>&1 | findstr /R "evaluated Error Traceback"
echo === %date% %time% START spatial analysis
%PY% -u -m precog analyze spatial --arms A --seeds 0-7 --out D:\Precognition\results\spatial_ext.json > nul 2> D:\Precognition\jobs\spatial_analysis.err
echo === %date% %time% SPATIAL DONE

echo === %date% %time% START x1 seeds 2-5
%PY% -u -m precog x1 --seeds 2-5 2>&1 | findstr /R "X1: done Error Traceback"
echo === %date% %time% START x1 eval
%PY% -u -m precog eval 2>&1 | findstr /R "evaluated Error Traceback"
%PY% -u -m precog analyze x1 --out D:\Precognition\results\x1_seeds2-5.json > nul 2> D:\Precognition\jobs\x1_analysis.err
echo === %date% %time% ALL DONE
