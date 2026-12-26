# Run from any directory; paths are relative to the caller.
$ErrorActionPreference = 'Stop'
$exe = Join-Path $PSScriptRoot 'bcno-apf.exe'
$model = Join-Path $PSScriptRoot 'models/event.packed'
if ($args.Count -lt 2) { throw 'Usage: finger.ps1 INPUT OUTPUT [CLI options]' }
if (!(Test-Path -LiteralPath $exe -PathType Leaf) -or !(Test-Path -LiteralPath $model -PathType Leaf)) { throw 'Missing executable or bundled model' }
if ($args -contains '--history-model') { throw 'Use bcno-apf.exe directly to select another model' }
& $exe @args --history-model $model
exit $LASTEXITCODE
