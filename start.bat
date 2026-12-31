@echo off
chcp 65001 >nul
title ImageTo3D
cd /d "%~dp0"
set "AGAIN="

:start
set "PY=%~dp0runtime\python.exe"
if not exist "%PY%" set "PY=C:\AI\ComfyUI_windows_portable\python_embeded\python.exe"
if not exist "%PY%" goto first
"%PY%" -X utf8 app\server.py %* %AGAIN%
if %errorlevel%==42 (
  set "AGAIN=--no-browser"
  goto start
)
if errorlevel 1 pause
exit /b

:first
type app\first-run.txt
set "ANSWER="
set /p "ANSWER=[Y/N] "
if /i not "%ANSWER%"=="Y" exit /b 1
set "URL=https://www.python.org/ftp/python/3.12.9/python-3.12.9-embeddable-amd64.zip"
set "SUM=c177527b425022999aa36c993887255dd67a14ae93a74e4f6366ea9e75602287"
if not exist downloads mkdir downloads
curl.exe -fL --retry 5 -o downloads\python.zip "%URL%"
if errorlevel 1 goto failed
certutil -hashfile downloads\python.zip SHA256 | findstr /i "%SUM%" >nul
if errorlevel 1 goto failed
if not exist runtime mkdir runtime
"%SystemRoot%\System32\tar.exe" -xf downloads\python.zip -C runtime
if errorlevel 1 goto failed
> runtime\python312._pth echo python312.zip
>> runtime\python312._pth echo .
>> runtime\python312._pth echo Lib\site-packages
>> runtime\python312._pth echo import site
del downloads\python.zip
goto start

:failed
del downloads\python.zip 2>nul
type app\first-run-failed.txt
pause
exit /b 1
