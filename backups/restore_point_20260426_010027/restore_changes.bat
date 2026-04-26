@echo off
setlocal
set ROOT=%~dp0..\..
copy /Y "%ROOT%\backups\restore_point_20260426_010027\Predictions.jsx.bak" "%ROOT%\frontend\src\pages\Predictions.jsx"
copy /Y "%ROOT%\backups\restore_point_20260426_010027\Summary.jsx.bak" "%ROOT%\frontend\src\pages\Summary.jsx"
echo Restored Predictions.jsx and Summary.jsx from restore_point_20260426_010027
