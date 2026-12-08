@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
echo === C: comeback sweep (re-run) ===
python run_sweep.py --seeds 200 --workers 60
echo === D: transfer test ===
python run_transfer.py --worlds 200 --workers 60
echo === E: story seeds ===
python export_story.py --scan 200 --pick 5 --workers 60
pause
