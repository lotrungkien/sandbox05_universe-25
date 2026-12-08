@echo off
REM Universe 25 - 2D overlay layer: transparent PNG sequence, 3840x2160, frames 1-13123 (matches the film).
REM Needs Python 3.10+ with numpy and pillow:  pip install numpy pillow
REM Workers: one per logical core, capped at 60 (Windows limit). Each uses about 0.5 GB of RAM;
REM lower --workers if your RAM is under 32 GB.
cd /d "%~dp0"
python render_overlay.py --workers 60
pause
