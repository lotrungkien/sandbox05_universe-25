@echo off
cd /d "%~dp0"
echo === Universe 25 - Experiment A (replica, genes frozen) ===
python -m pip install -r requirements.txt
python run_batch.py --exp A --seeds 200 --workers 60
pause
