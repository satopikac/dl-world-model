$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8='1'
$python='D:\Programs\miniconda\envs\d2l\python.exe'
& $python -u train.py @args
exit $LASTEXITCODE
