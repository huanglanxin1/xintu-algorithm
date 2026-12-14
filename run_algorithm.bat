@echo off
chcp 65001 >nul
title Xintu Algorithm - Self Check
where py >nul 2>&1
if %errorlevel%==0 (
  py "%~dp0algorithm.py"
) else (
  python "%~dp0algorithm.py"
)
echo.
pause
