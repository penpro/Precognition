@echo off
set ERRORLEVEL=
rem DARKTOWER job, 2026-11-21: first reading of the check-by-running instrument (precog.lm.idea, PLAN.md Part IV stage T2).
rem Resumable: every finished adapter and reading is skipped on a restart. Expect 6 to 8 hours on the 3090.
rem All of this experiment runs on this machine: its worlds, adapters and answers live in D:\Precognition\data\lm_idea here.
rem Progress lines of the long step are in D:\Precognition\jobs\idea_t2.out:
rem     tools/darktower/dispatch.sh status precog_idea_t2 idea_t2.out
rem No labels or goto on purpose: this file travels with Unix line endings, and cmd can miss labels in such files.
rem Every failure test is "if not %errorlevel%==0" at top level, never "if errorlevel 1": a python that is killed or
rem crashes natively exits with a NEGATIVE code, which "if errorlevel 1" takes for success.
rem "(call)" before each step sets errorlevel to 1: a step that cannot even start, because its output file is held by another
rem program or a second copy of this job, would otherwise leave the 0 of the step before it and count as a success.
set PYTHONIOENCODING=utf-8
set HF_HOME=D:\Precognition\hf
set HF_HUB_OFFLINE=1
set PRECOG_LM_QWEN=D:\Precognition\models\qwen15b
set PRECOG_LM_SMOL=D:\Precognition\models\smol17b
set PY=D:\Precognition\.venv\Scripts\python.exe
set J=D:\Precognition\jobs
cd /d D:\Precognition\Precognition
dir D:\ | find "bytes free"

echo === %date% %time% START CPU tests of the checker and the pipeline
(call)
%PY% -W ignore -m pytest -q tests\test_worlds.py tests\test_worlds_gaps.py tests\test_idea_pipeline.py tests\test_idea_gaps.py > %J%\idea_t2_tests.out 2>&1
if not %errorlevel%==0 (
  echo === TESTS FAILED - stopping
  type %J%\idea_t2_tests.out
  exit /b 1
)
echo === %date% %time% TESTS OK

echo === %date% %time% START smoke run: tiny sizes, own folder, real models
if exist D:\Precognition\data\lm_idea_quick rmdir /s /q D:\Precognition\data\lm_idea_quick
(call)
%PY% -u -W ignore -m precog.lm.idea prep --quick > %J%\idea_t2_quick.out 2> %J%\idea_t2_quick.err
if not %errorlevel%==0 (
  echo === SMOKE PREP FAILED - stopping
  type %J%\idea_t2_quick.err
  exit /b 1
)
(call)
%PY% -u -W ignore -m precog.lm.idea run --quick >> %J%\idea_t2_quick.out 2>> %J%\idea_t2_quick.err
if not %errorlevel%==0 (
  echo === SMOKE RUN FAILED - stopping
  type %J%\idea_t2_quick.err
  exit /b 1
)
(call)
%PY% -u -W ignore -m precog.lm.idea summary --quick >> %J%\idea_t2_quick.out 2>> %J%\idea_t2_quick.err
if not %errorlevel%==0 (
  echo === SMOKE SUMMARY FAILED - stopping
  type %J%\idea_t2_quick.err
  exit /b 1
)
echo === %date% %time% SMOKE OK

echo === %date% %time% START full run: prep
echo === %date% %time% attempt starts >> %J%\idea_t2.out
echo === %date% %time% attempt starts >> %J%\idea_t2.err
(call)
%PY% -u -W ignore -m precog.lm.idea prep >> %J%\idea_t2.out 2>> %J%\idea_t2.err
if not %errorlevel%==0 (
  echo === PREP FAILED - stopping
  type %J%\idea_t2.err
  exit /b 1
)
echo === %date% %time% START full run: base reading, then 24 adapters trained and read
(call)
%PY% -u -W ignore -m precog.lm.idea run >> %J%\idea_t2.out 2>> %J%\idea_t2.err
if not %errorlevel%==0 (
  echo === RUN FAILED - stopping. A restart resumes where it stopped.
  type %J%\idea_t2.err
  exit /b 1
)
echo === %date% %time% START summary
(call)
%PY% -u -W ignore -m precog.lm.idea summary >> %J%\idea_t2.out 2>> %J%\idea_t2.err
if not %errorlevel%==0 (
  echo === SUMMARY FAILED - stopping. It refuses a run with readings missing.
  type %J%\idea_t2.err
  exit /b 1
)
if not exist D:\Precognition\results mkdir D:\Precognition\results
copy /Y D:\Precognition\data\lm_idea\summary.json D:\Precognition\results\lm_idea_summary.json > nul
copy /Y D:\Precognition\data\lm_idea\prereg.json D:\Precognition\results\lm_idea_prereg.json > nul
echo === %date% %time% ALL DONE
