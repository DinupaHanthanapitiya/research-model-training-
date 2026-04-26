@echo off
setlocal
set ROOT=%~dp0..\..
copy /Y "%ROOT%\backups\restore_point_20260426_011405\backend__main.py.bak" "%ROOT%\backend/main.py"
copy /Y "%ROOT%\backups\restore_point_20260426_011405\frontend__src__pages__Predictions.jsx.bak" "%ROOT%\frontend/src/pages/Predictions.jsx"
copy /Y "%ROOT%\backups\restore_point_20260426_011405\frontend__src__pages__Summary.jsx.bak" "%ROOT%\frontend/src/pages/Summary.jsx"
copy /Y "%ROOT%\backups\restore_point_20260426_011405\frontend__src__pages__DatasetUpload.jsx.bak" "%ROOT%\frontend/src/pages/DatasetUpload.jsx"
copy /Y "%ROOT%\backups\restore_point_20260426_011405\scripts__python__label_unlabeled_contracts.py.bak" "%ROOT%\scripts/python/label_unlabeled_contracts.py"
echo Restored tracked files from restore_point_20260426_011405
