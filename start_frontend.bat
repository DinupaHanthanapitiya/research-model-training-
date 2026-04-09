@echo off
cd /d "%~dp0frontend"
set "PORT=3002"
set "REACT_APP_API_URL=http://localhost:8001"
npm start
pause
