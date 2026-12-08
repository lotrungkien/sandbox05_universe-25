@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
python lock_numbers.py
python export_replay.py --seed 41 --mouse 144
pause
