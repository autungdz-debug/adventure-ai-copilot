$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AndroidDir = Join-Path $RootDir "android-app"
$OutDir = Join-Path $RootDir "apk_cai_dat"
$ReleaseApk = Join-Path $AndroidDir "app\build\outputs\apk\release\app-release.apk"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$targets = @(
    @{ Name = "AdventureCopilot-arm64-v8a.apk"; Abi = "arm64-v8a"; Desc = "Dien thoai Android 64-bit doi moi (Redmi Note 12 Pro, Samsung, Xiaomi...)" },
    @{ Name = "AdventureCopilot-armeabi-v7a.apk"; Abi = "armeabi-v7a"; Desc = "Dien thoai Android 32-bit doi cu" },
    @{ Name = "AdventureCopilot-universal-ARM.apk"; Abi = "arm64-v8a,armeabi-v7a"; Desc = "Ban dung chung cho moi dien thoai Android" }
)

Push-Location $AndroidDir
try {
    foreach ($t in $targets) {
        Write-Host "`n=== Dang tao $($t.Name) (ABI: $($t.Abi)) ===" -ForegroundColor Cyan
        & java "-Xmx64m" "-Xms64m" -cp "gradle\wrapper\gradle-wrapper.jar" org.gradle.wrapper.GradleWrapperMain assembleRelease "-PtargetAbi=$($t.Abi)"
        if ($LASTEXITCODE -ne 0) {
            throw "Build that bai cho $($t.Name)"
        }
        $dest = Join-Path $OutDir $t.Name
        Copy-Item -Force $ReleaseApk $dest
        $mb = [Math]::Round((Get-Item $dest).Length / 1MB, 2)
        Write-Host "Da tao: $dest ($mb MB) - $($t.Desc)" -ForegroundColor Green
    }
} finally {
    Pop-Location
}

Write-Host "`n=== HOAN TAT XUAT TAT CA FILE APK ===" -ForegroundColor Green
Get-ChildItem $OutDir -Filter "*.apk" | Select-Object Name, @{Name="SizeMB";Expression={[Math]::Round($_.Length/1MB,2)}}, LastWriteTime | Format-Table -AutoSize
