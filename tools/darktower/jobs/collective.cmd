@echo off
set ERRORLEVEL=
rem DARKTOWER job, written 2026-12-11. NOT SUBMITTED: GPU time is Wes's call, and so is RUNS below (PLAN.md fork 23).
rem Collective evolution (precog.lm.collective; PLAN.md Part V): per run, five founders, then ten generations in each of three
rem arms (niche, score, mute), about 33 trainings and 180,000 answers. The bench step prints the real hours per run on this card
rem in the first minutes: the estimate is 10 hours at batch 32 and perhaps a third of that at batch 96 (not measured).
rem Resumable: every stored answer, trained member and training set is reused on a restart.
rem Submit (from DARKSIDE, Git Bash):  tools/darktower/dispatch.sh submit precog_collective tools/darktower/jobs/collective.cmd
rem Progress lines of the long step:    tools/darktower/dispatch.sh status precog_collective collective.out
rem Results come back with:              tools/darktower/dispatch.sh fetch results/collective ../results/collective_darktower
rem No labels or goto on purpose: this file travels with Unix line endings, and cmd can miss labels in such files.
rem Every failure test is "if not %errorlevel%==0" at top level, never "if errorlevel 1": a python that is killed or
rem crashes natively exits with a NEGATIVE code, which "if errorlevel 1" takes for success.
rem "(call)" before each step sets errorlevel to 1: a step that cannot even start would otherwise leave the 0 of the step
rem before it and count as a success.
set RUNS=6
set PYTHONIOENCODING=utf-8
set HF_HOME=D:\Precognition\hf
set HF_HUB_OFFLINE=1
set PRECOG_LM_QWEN=D:\Precognition\models\qwen15b
set PRECOG_LM_SMOL=D:\Precognition\models\smol17b
set PY=D:\Precognition\.venv\Scripts\python.exe
set J=D:\Precognition\jobs
set DATA=D:\Precognition\data
set OUT=D:\Precognition\results\collective
cd /d D:\Precognition\Precognition
dir D:\ | find "bytes free"
if not exist %OUT% mkdir %OUT%

echo === %date% %time% START free VRAM check: every GPU process caps itself at 0.55 of the card (13.2 GiB)
(call)
%PY% -c "import subprocess,sys; f=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).split()[0]); print('free MiB', f); sys.exit(0 if f>=14336 else 1)"
if not %errorlevel%==0 (
  echo === LESS THAN 14336 MiB FREE ON THE CARD - stopping. Free the card, then submit again.
  exit /b 1
)

echo === %date% %time% START copy of the code this attempt runs with (it is not in git)
(call)
%PY% tools\darktower\snapshot_code.py %OUT%
if not %errorlevel%==0 (
  echo === CODE SNAPSHOT FAILED - stopping
  exit /b 1
)

echo === %date% %time% START CPU tests
(call)
%PY% -W ignore -m pytest -q -p no:cacheprovider tests\test_collective.py > %J%\collective_tests.out 2>&1
if not %errorlevel%==0 (
  echo === TESTS FAILED - stopping
  type %J%\collective_tests.out
  exit /b 1
)
echo === %date% %time% TESTS OK

echo === %date% %time% START bench and smoke run: tiny sizes, one run, own folder, real models
if exist %DATA%\lm_collective_quick rmdir /s /q %DATA%\lm_collective_quick
(call)
%PY% -u -W ignore -m precog.lm.collective bench --quick > %J%\collective_quick.out 2> %J%\collective_quick.err
if not %errorlevel%==0 (
  echo === BENCH FAILED - stopping. It exits 1 when the larger batch changes more than a tenth of the verdicts.
  type %J%\collective_quick.out
  type %J%\collective_quick.err
  exit /b 1
)
type %J%\collective_quick.out
(call)
%PY% -u -W ignore -m precog.lm.collective prep --quick >> %J%\collective_quick.out 2>> %J%\collective_quick.err
if not %errorlevel%==0 (
  echo === SMOKE PREP FAILED - stopping
  type %J%\collective_quick.err
  exit /b 1
)
(call)
%PY% -u -W ignore -m precog.lm.collective run --quick >> %J%\collective_quick.out 2>> %J%\collective_quick.err
if not %errorlevel%==0 (
  echo === SMOKE RUN FAILED - stopping
  type %J%\collective_quick.err
  exit /b 1
)
(call)
%PY% -u -W ignore -m precog.lm.collective_read --quick >> %J%\collective_quick.out 2>> %J%\collective_quick.err
if not %errorlevel%==0 (
  echo === SMOKE READ FAILED - stopping
  type %J%\collective_quick.err
  exit /b 1
)
echo === %date% %time% SMOKE OK

echo === %date% %time% START prep: sizes, rule and code hashes written down before any answer
echo === %date% %time% attempt starts >> %J%\collective.out
echo === %date% %time% attempt starts >> %J%\collective.err
(call)
%PY% -u -W ignore -m precog.lm.collective prep --runs %RUNS% >> %J%\collective.out 2>> %J%\collective.err
if not %errorlevel%==0 (
  echo === PREP FAILED - stopping
  type %J%\collective.err
  exit /b 1
)
copy /Y %DATA%\lm_collective\prereg.json %OUT%\prereg.json > nul
echo === %date% %time% START run: %RUNS% runs
(call)
%PY% -u -W ignore -m precog.lm.collective run --runs %RUNS% >> %J%\collective.out 2>> %J%\collective.err
if not %errorlevel%==0 (
  echo === RUN FAILED - stopping. A restart resumes where it stopped.
  type %J%\collective.err
  exit /b 1
)
echo === %date% %time% START read
(call)
%PY% -u -W ignore -m precog.lm.collective_read > %OUT%\collective_read.txt 2>> %J%\collective.err
if not %errorlevel%==0 (
  echo === READ FAILED - stopping. It exits 1 while answers are missing.
  type %J%\collective.err
  exit /b 1
)
for %%f in (collective.json hashes.jsonl) do copy /Y %DATA%\lm_collective\%%f %OUT%\%%f > nul
for %%d in (answers trainsets tokens) do xcopy /E /I /Y /Q %DATA%\lm_collective\%%d %OUT%\%%d > nul
type %OUT%\collective_read.txt
echo === %date% %time% ALL DONE
