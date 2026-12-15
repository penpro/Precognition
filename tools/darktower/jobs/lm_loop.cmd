@echo off
rem DARKTOWER job, 2026-11-13: multi-round two-model loop (precog.lm.loop). Resumable.
rem All of this experiment runs on this machine; it shares nothing with the 4090's data\lm.
set PYTHONIOENCODING=utf-8
set HF_HOME=D:\Precognition\hf
set HF_HUB_OFFLINE=1
set PRECOG_LM_QWEN=D:\Precognition\models\qwen15b
set PRECOG_LM_SMOL=D:\Precognition\models\smol17b
set PY=D:\Precognition\.venv\Scripts\python.exe
cd /d D:\Precognition\Precognition

echo === %date% %time% START quick smoke test
(call)
%PY% -u -W ignore -m precog.lm.loop --rounds 2 --quick > D:\Precognition\jobs\lm_loop_quick.out 2> D:\Precognition\jobs\lm_loop_quick.err
if not %errorlevel%==0 (
  echo === SMOKE TEST FAILED - stopping
  type D:\Precognition\jobs\lm_loop_quick.err
  exit /b 1
)
echo === %date% %time% SMOKE OK

echo === %date% %time% START loop, 3 rounds
%PY% -u -W ignore -m precog.lm.loop --rounds 3 > D:\Precognition\jobs\lm_loop.out 2> D:\Precognition\jobs\lm_loop.err
echo === %date% %time% LOOP EXIT %errorlevel%
if not exist D:\Precognition\results mkdir D:\Precognition\results
copy /Y D:\Precognition\data\lm\loop_summary.json D:\Precognition\results\lm_loop_summary.json > nul
echo === %date% %time% ALL DONE
