@echo off
REM Universe 25 - mouse sound effects, placed by the film's cameras.
REM Usage: drag the .blend onto this file, or edit BLEND below.
cd /d "%~dp0"
set BLEND=%~1
if "%BLEND%"=="" set BLEND=..\Universe25_Sandbox05.blend
if not exist "%BLEND%" (
  echo Can't find the .blend: %BLEND%
  echo Drag Universe25_Sandbox05.blend onto make_sfx.bat, or edit BLEND in this file.
  pause
  exit /b 1
)
set BLENDER="C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
python -m pip install --quiet numpy scipy soundfile
%BLENDER% -b "%BLEND%" --python export_audio_data.py -- scene_audio.npz
python synth_sfx.py --out out --seed 25
pause
