@echo off
set PYTHONPATH=
cd /d %~dp0
.venv\Scripts\python.exe run.py %*
