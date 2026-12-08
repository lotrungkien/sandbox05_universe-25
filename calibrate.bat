@echo off
cd /d "%~dp0"
echo === Universe 25 - refine replica calibration against Calhoun 1973 ===
python -m pip install -r requirements.txt
python calibrate.py --local --base calibrated_params.json --configs 600 --seeds 4 --refine 4 --workers 60
echo.
echo If the new score is lower than before, copy output\calibration\best_params.json over calibrated_params.json
pause
