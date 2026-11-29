@echo off
rem Launch the desktop GUI for the demonstration, using ONLY the separate demo
rem data folder. The project's own database (data\voice_auth.db) is never used.
setlocal

set "PROJECT=%~dp0"
rem ISOLATED COPY: the disposable demo home next to this project copy (never the protected one).
for %%I in ("%~dp0..\demo_home") do set "DEMO_HOME=%%~fI"
rem The copy has no virtual environment; the project's one is only used to run Python.
set "PYTHON=C:\Users\User\Desktop\FYP-PROJECT\.venv\Scripts\python.exe"

rem The demo folder must never be the project folder itself.
if /I "%DEMO_HOME%\"=="%PROJECT%" goto :same_folder
if /I "%DEMO_HOME%"=="C:\Users\User\Desktop\FYP-DEMO-HOME" goto :protected
if /I "%DEMO_HOME%"=="C:\Users\User\Desktop\FYP-PROJECT" goto :protected

if not exist "%DEMO_HOME%\" (
    set "MISSING=demo folder %DEMO_HOME%"
    goto :missing
)
if not exist "%DEMO_HOME%\data\voice_auth.db" (
    set "MISSING=demo database %DEMO_HOME%\data\voice_auth.db"
    goto :missing
)
if not exist "%DEMO_HOME%\artifacts\antispoof\v20261024-155856\model.keras" (
    set "MISSING=demo model %DEMO_HOME%\artifacts\antispoof\v20261024-155856\model.keras"
    goto :missing
)
if not exist "%PYTHON%" (
    set "MISSING=virtual environment %PYTHON%"
    goto :missing
)
if not exist "%PROJECT%app.py" (
    set "MISSING=application %PROJECT%app.py"
    goto :missing
)

set "VOICE_AUTH_HOME=%DEMO_HOME%"
echo Voice Biometric Authentication System - demonstration
echo Data folder: %VOICE_AUTH_HOME%
cd /d "%PROJECT%"
"%PYTHON%" app.py gui
if errorlevel 1 (
    echo.
    echo ERROR: the application stopped with an error. See the message above.
    pause
    exit /b 1
)
exit /b 0

:missing
echo.
echo ERROR: required %MISSING% was not found.
echo The demonstration was NOT started, so the project database was not used.
echo See docs\demo.md, section 2.
pause
exit /b 2

:same_folder
echo.
echo ERROR: the demo folder is the project folder. Refusing to start.
pause
exit /b 3

:protected
echo.
echo ERROR: %DEMO_HOME% is a protected folder. This isolated copy refuses to use it.
pause
exit /b 4
