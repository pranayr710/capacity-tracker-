@echo off
title UAC Program Analytics Dashboard
color 0B
echo.
echo ==============================================================
echo        UAC SYSTEM CAPACITY ^& CARE LOAD ANALYTICS
echo ==============================================================
echo.
echo Please wait while the analytics dashboard is starting up...
echo The dashboard will automatically open in your default browser.
echo.
echo Initializing Python virtual environment...
call .\.venv\Scripts\activate.bat
echo.
echo Starting Streamlit server...
echo.
streamlit run dashboard/app.py
pause
