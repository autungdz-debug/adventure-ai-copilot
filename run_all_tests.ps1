$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PyExe = "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe"
if (-not (Test-Path $PyExe)) { $PyExe = "python" }

Write-Host "=== [1/2] CHAY KIEM THU PYTHON (100M ADAS + SPECTRAL + SYNC SERVER) ===" -ForegroundColor Cyan
& $PyExe (Join-Path $RootDir "tests\test_adas_pipeline.py")
if ($LASTEXITCODE -ne 0) {
    throw "Python unit tests failed ($LASTEXITCODE)"
}

Write-Host "`n=== [2/2] CHAY KIEM THU ANDROID (DEBUG + RELEASE UNIT TESTS) ===" -ForegroundColor Cyan
$usedDrives = (Get-PSDrive -PSProvider FileSystem).Name
$drvLetter = @("Y","Z","W","V","U") | Where-Object { $_ -notin $usedDrives } | Select-Object -First 1
if (-not $drvLetter) { throw "No free drive letter for temporary subst" }
$drv = "${drvLetter}:"
& subst $drv $RootDir
try {
    Push-Location "$drv\android-app"
    try {
        & java "-Xmx64m" "-Xms64m" -cp "gradle\wrapper\gradle-wrapper.jar" org.gradle.wrapper.GradleWrapperMain testDebugUnitTest testReleaseUnitTest --console=plain
        if ($LASTEXITCODE -ne 0) {
            throw "Android unit tests failed ($LASTEXITCODE)"
        }
    } finally {
        Pop-Location
    }
} finally {
    & subst $drv /d | Out-Null
}

Write-Host "`n=== TAT CA KIEM THU DEU DAT (PASS) ===" -ForegroundColor Green
