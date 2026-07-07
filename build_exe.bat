@echo off
rem ===================================================================
rem  ORBITAL - build a standalone Windows .exe with PyInstaller.
rem  Double-click this file. The finished program is dist\ORBITAL.exe
rem ===================================================================
cd /d "%~dp0"

rem --- ensure the virtual environment + deps exist ---
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

echo Installing PyInstaller...
".venv\Scripts\python.exe" -m pip install --upgrade pyinstaller

echo.
echo Building ORBITAL.exe  (this takes a few minutes)...
echo.

rem  --collect-all pulls each package's data files AND native binaries
rem  (Panda3D's OpenGL/display/audio plugins + the 'direct' framework), which
rem  a plain PyInstaller run would miss and the game would crash at startup.
".venv\Scripts\python.exe" -m PyInstaller ^
  --noconfirm --clean ^
  --name ORBITAL ^
  --onefile ^
  --icon orbital.ico ^
  --add-data "orbital.ico;." ^
  --add-data "assets\earth_surface.jpg;assets" ^
  --add-data "assets\earth_night.jpg;assets" ^
  --add-data "assets\earth_spec.jpg;assets" ^
  --add-data "assets\moon_surface.jpg;assets" ^
  --add-data "assets\fonts;assets\fonts" ^
  --add-data "assets\fx;assets\fx" ^
  --add-data "assets\sounds;assets\sounds" ^
  --collect-all panda3d ^
  --collect-all direct ^
  main.py

echo.
if exist "dist\ORBITAL.exe" (
    echo ============================================
    echo  BUILD OK  ^>^>  dist\ORBITAL.exe
    echo ============================================
) else (
    echo *** BUILD FAILED - scroll up for the error ***
)
echo.
pause
