@echo off
REM Deploy Hyphal-Dream to HuggingFace Spaces
REM Handles the 'unrelated histories' issue

set SPACE_NAME=%1
if "%SPACE_NAME%"=="" set SPACE_NAME=tamerrab2003/hyphal-dream

echo 🌿 Deploying Hyphal-Dream to HuggingFace Spaces
echo Space: %SPACE_NAME%

REM Check if we're in the huggingface_spaces directory
if not exist "app.py" (
    echo [ERROR] Run this script from the huggingface_spaces/ directory
    echo   cd huggingface_spaces
    echo   deploy.bat
    exit /b 1
)

REM If git repo exists with issues, reset it
if exist ".git" (
    echo [INFO] Existing git repo found. Resetting...
    rmdir /s /q .git
)

REM Initialize fresh git repo
git init
git add .
git commit -m "Initial deployment - Hyphal-Dream v4.0"

REM Add remote
git remote add origin https://huggingface.co/spaces/%SPACE_NAME% 2>nul

REM Force push to override any existing history
echo [INFO] Pushing to HuggingFace Spaces...
git push -u origin main --force

echo.
echo ✅ Deployed successfully!
echo URL: https://huggingface.co/spaces/%SPACE_NAME%
echo.
echo Note: First build takes ~10-15 minutes (downloads model weights)
