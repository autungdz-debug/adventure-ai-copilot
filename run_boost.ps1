param(
    [Parameter(Mandatory = $true)]
    [string]$Session,

    [ValidateSet("quick", "full")]
    [string]$Mode = "full",

    [switch]$SkipAndroid,
    [switch]$SkipVideoSmoke,

    [string]$OutDir = "outputs/boost_sessions"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PyExe = "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe"
if (-not (Test-Path $PyExe)) { $PyExe = "python" }

$pyArgs = @(
    (Join-Path $RootDir "src\boost_session.py"),
    "--session", $Session,
    "--mode", $Mode,
    "--out-dir", $OutDir
)
if ($SkipAndroid) { $pyArgs += "--skip-android" }
if ($SkipVideoSmoke) { $pyArgs += "--skip-video-smoke" }

Write-Host "=== CHAY PHIEN /BOOST: $Session (mode=$Mode) ===" -ForegroundColor Cyan
& $PyExe @pyArgs
$rc = $LASTEXITCODE
if ($rc -eq 0) {
    Write-Host "=== /BOOST PASS (exit=0) ===" -ForegroundColor Green
} else {
    Write-Host "=== /BOOST PHAT HIEN VAN DE CAN XU LY (exit=$rc) ===" -ForegroundColor Yellow
}
exit $rc
