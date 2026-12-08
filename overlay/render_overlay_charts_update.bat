@echo off
REM Re-render only the frames changed by the chart update (overwrites them in render_overlay\).
REM Needs: pip install numpy pillow
cd /d "%~dp0"
python render_overlay.py --start 5739 --end 6120 --overwrite --workers 60
python render_overlay.py --start 8982 --end 9206 --overwrite --workers 60
python render_overlay.py --start 9299 --end 9528 --overwrite --workers 60
python render_overlay.py --start 9867 --end 10147 --overwrite --workers 60
pause
