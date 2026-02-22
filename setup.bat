@echo off
REM Create and activate virtual environment
python -m venv venv
call venv\Scripts\activate

REM Install required packages
python -m pip install --upgrade pip
pip install opencv-python ultralytics numpy

echo Environment setup complete!
pause
