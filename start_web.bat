@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8000
D:\dev\fon-translator\.venv\Scripts\fon-translate.exe --serve --host 127.0.0.1 --port 8000
