@echo off
setlocal
set ROOT=%~dp0..\..
copy /Y "%ROOT%\backups\restore_point_20260426_003846\label_unlabeled_contracts.py.bak" "%ROOT%\scripts\python\label_unlabeled_contracts.py"
echo Restored scripts/python/label_unlabeled_contracts.py from restore_point_20260426_003846
