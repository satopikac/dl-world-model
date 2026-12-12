$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8='1'
& 'D:\Programs\miniconda\envs\d2l\python.exe' -u pilot.py @args
exit $LASTEXITCODE
