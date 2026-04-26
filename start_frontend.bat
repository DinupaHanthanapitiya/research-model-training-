@echo off
cd /d "%~dp0frontend"

set "PORT=3002"
set "REACT_APP_API_URL=http://localhost:8001"

echo ====================================================
echo  Starting React Admin Dashboard (Port 3002)
echo  API Target: http://localhost:8001
echo  Balanced dataset workflow enabled in backend
echo ====================================================

npm start
pause
