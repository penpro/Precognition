@echo off
set ERRORLEVEL=
rem DARKTOWER job, written 2026-12-08, submitted on Wes's go 2026-12-09. The first attempt (09:35) stopped in the smoke
rem run on a prefix-count bug in the same-layout repeat (fixed in t3a_block.run; the smoke now also checks the repeat).
rem T3a's DARKTOWER block (precog.lm.t3a_block; PLAN.md 21b "T3a DARKTOWER block"): FR+, FRa, S+, solver-taught and
rem format-only, 2 models x 3 seeds = 30 adapters at 1 row x 8 passes, read on 3,200 fresh dev worlds, with the forced
rem twin-prefix readings of FR+ and S+. Expect about 20 hours on the 3090 (17 to 23; PLAN.md 21b gives the arithmetic).
rem Resumable: every finished adapter and reading is skipped on a restart; an adapter is never trained again for a stored
rem reading.
rem Needs T2's folder on this machine, D:\Precognition\data\lm_idea: prep regenerates T2's worlds and its solver-taught and
rem format-only training sets and stops if they are not byte for byte what T2 used.
rem Submit (from DARKSIDE, Git Bash):  tools/darktower/dispatch.sh submit precog_t3a_block tools/darktower/jobs/t3a_block.cmd
rem Progress lines of the long step:    tools/darktower/dispatch.sh status precog_t3a_block t3a_block.out
rem Results come back with:              tools/darktower/dispatch.sh fetch results/t3a_block ../results/t3a_block_darktower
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
set OUT=D:\Precognition\results\t3a_block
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

echo === %date% %time% START copy of the code this attempt runs with (the T3a modules are not in git)
(call)
%PY% tools\darktower\snapshot_code.py %OUT%
if not %errorlevel%==0 (
  echo === CODE SNAPSHOT FAILED - stopping
  exit /b 1
)

echo === %date% %time% START CPU tests: checker, procedures, T1b, the pilot's and the block's pipelines
rem The real-tokenizer FRa-pad test looks the models up in the Hugging Face cache by name; here they are local folders,
rem and FRa-pad is not in the block.
(call)
%PY% -W ignore -m pytest -q -p no:cacheprovider tests\test_fitrule.py tests\test_t1b.py tests\test_solvetrace.py tests\test_t3a.py tests\test_t3a_block.py -k "not real_tokenizer" > %J%\t3a_block_tests.out 2>&1
if not %errorlevel%==0 (
  echo === TESTS FAILED - stopping
  type %J%\t3a_block_tests.out
  exit /b 1
)
echo === %date% %time% TESTS OK

echo === %date% %time% START smoke run: tiny sizes, seed 0, own folder, real models (about 15 minutes)
if exist D:\Precognition\data\lm_t3a_block_quick rmdir /s /q D:\Precognition\data\lm_t3a_block_quick
(call)
%PY% -u -W ignore -m precog.lm.t3a_block prep --quick > %J%\t3a_block_quick.out 2> %J%\t3a_block_quick.err
if not %errorlevel%==0 (
  echo === SMOKE PREP FAILED - stopping
  type %J%\t3a_block_quick.err
  exit /b 1
)
(call)
%PY% -u -W ignore -m precog.lm.t3a_block run --quick >> %J%\t3a_block_quick.out 2>> %J%\t3a_block_quick.err
if not %errorlevel%==0 (
  echo === SMOKE RUN FAILED - stopping
  type %J%\t3a_block_quick.err
  exit /b 1
)
(call)
%PY% -u -W ignore -m precog.lm.t3a_block read --quick >> %J%\t3a_block_quick.out 2>> %J%\t3a_block_quick.err
if not %errorlevel%==0 (
  echo === SMOKE READ FAILED - stopping
  type %J%\t3a_block_quick.err
  exit /b 1
)
rem read exits 0 on a finished block even when its verdict is STOPPED; a same-layout repeat that differs on this card
rem must stop the job here, not after the full run. findstr exits 0 only when it finds the line.
(call)
findstr /C:"same-layout repeat qwen: identical" %J%\t3a_block_quick.out > nul
if not %errorlevel%==0 (
  echo === SMOKE: QWEN SAME-LAYOUT REPEAT NOT IDENTICAL - stopping
  type %J%\t3a_block_quick.out
  exit /b 1
)
(call)
findstr /C:"same-layout repeat smol: identical" %J%\t3a_block_quick.out > nul
if not %errorlevel%==0 (
  echo === SMOKE: SMOLLM2 SAME-LAYOUT REPEAT NOT IDENTICAL - stopping
  type %J%\t3a_block_quick.out
  exit /b 1
)
echo === %date% %time% SMOKE OK

echo === %date% %time% START prep: T2's worlds and training sets regenerated and compared, fresh dev worlds, targets, prereg
echo === %date% %time% attempt starts >> %J%\t3a_block.out
echo === %date% %time% attempt starts >> %J%\t3a_block.err
(call)
%PY% -u -W ignore -m precog.lm.t3a_block prep --t2 D:\Precognition\data\lm_idea >> %J%\t3a_block.out 2>> %J%\t3a_block.err
if not %errorlevel%==0 (
  echo === PREP FAILED - stopping
  type %J%\t3a_block.err
  exit /b 1
)
copy /Y D:\Precognition\data\lm_t3a_block\prereg.json %OUT%\prereg.json > nul
echo === %date% %time% START run: VRAM probes, then 30 adapters trained and read, seed by seed
(call)
%PY% -u -W ignore -m precog.lm.t3a_block run >> %J%\t3a_block.out 2>> %J%\t3a_block.err
if not %errorlevel%==0 (
  echo === RUN FAILED - stopping. A restart resumes where it stopped.
  type %J%\t3a_block.err
  exit /b 1
)
echo === %date% %time% START read
(call)
%PY% -u -W ignore -m precog.lm.t3a_block read > %OUT%\block_read.txt 2>> %J%\t3a_block.err
if not %errorlevel%==0 (
  echo === READ FAILED - stopping. It exits 1 while readings are missing.
  type %J%\t3a_block.err
  exit /b 1
)
for %%f in (block.json probes.json track.jsonl hashes.jsonl) do copy /Y D:\Precognition\data\lm_t3a_block\%%f %OUT%\%%f > nul
type %OUT%\block_read.txt
echo === %date% %time% ALL DONE
