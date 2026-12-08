@echo off
cd /d "%~dp0"
echo === Universe 25 - Experiment C: can stressed mothers come back? ===
python -m pip install -r requirements.txt
python run_sweep.py --seeds 200 --workers 60
pause
