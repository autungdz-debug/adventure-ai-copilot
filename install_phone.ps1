param(
    [switch]$PushSampleVideo,
    [switch]$DebugBuild
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AndroidDir = Join-Path $RootDir "android-app"
$AdbExe = "C:\Android\Sdk\platform-tools\adb.exe"

if (-not (Test-Path $AdbExe)) {
    $cmd = Get-Command adb -ErrorAction SilentlyContinue
    if ($cmd) {
        $AdbExe = $cmd.Source
    } else {
        Write-Host "[LOI] Khong tim thay adb.exe tai C:\Android\Sdk\platform-tools\adb.exe" -ForegroundColor Red
        exit 1
    }
}

Write-Host "=== KIEM TRA KET NOI DIEN THOAI QUA CAP USB ===" -ForegroundColor Cyan
& $AdbExe start-server | Out-Null
$rawDevices = & $AdbExe devices -l
$rawDevices | ForEach-Object { Write-Host $_ }

$onlineLines = $rawDevices | Where-Object { $_ -match "\s+device(\s|$)" }
$unauthLines = $rawDevices | Where-Object { $_ -match "\s+unauthorized(\s|$)" }

if ($unauthLines.Count -gt 0 -and $onlineLines.Count -eq 0) {
    Write-Host "`n[CHO XAC NHAN] Hay mo khoa man hinh dien thoai va bam 'Cho phep go loi USB' (Allow USB debugging)!" -ForegroundColor Yellow
    exit 2
}

if ($onlineLines.Count -eq 0) {
    Write-Host @"

[CHUA THAY DIEN THOAI] Hay kiem tra cac buoc sau tren dien thoai Android:
1. Cam cap USB Data (chon che do 'Truyen tep / File Transfer' neu dien thoai hoi).
2. Vao Cai dat -> Gioi thieu dien thoai -> cham 7 lan vao 'So phien ban' (hoac Phien ban MIUI/HyperOS).
3. Vao Cai dat bo sung -> Tuy chon nha phat trien:
   - Bat 'Go loi USB' (USB debugging)
   - (Neu la Xiaomi/Redmi) Bat them 'Cai dat qua USB' (Install via USB) va 'Go loi USB (Cai dat bao mat)'.
4. Rut ra cam lai cap roi bam Cho phep tren man hinh dien thoai, sau do chay lai script nay.
"@ -ForegroundColor Yellow
    exit 2
}

$serial = ($onlineLines[0] -split "\s+")[0]
$model = (& $AdbExe -s $serial shell getprop ro.product.model).Trim()
$abi = (& $AdbExe -s $serial shell getprop ro.product.cpu.abi).Trim()
$sdk = [int]((& $AdbExe -s $serial shell getprop ro.build.version.sdk).Trim())
if (-not $abi) { $abi = "arm64-v8a" }

Write-Host "`nDa ket noi: $model ($serial) | ABI: $abi | Android API: $sdk" -ForegroundColor Green

$task = if ($DebugBuild) { "assembleDebug" } else { "assembleRelease" }
$apkPath = if ($DebugBuild) {
    Join-Path $AndroidDir "app\build\outputs\apk\debug\app-debug.apk"
} else {
    Join-Path $AndroidDir "app\build\outputs\apk\release\app-release.apk"
}

Write-Host "`n=== DANG DONG GOI APK TOI UU CHO $abi ($task) ===" -ForegroundColor Cyan
Push-Location $AndroidDir
try {
    & java "-Xmx64m" "-Xms64m" -cp "gradle\wrapper\gradle-wrapper.jar" org.gradle.wrapper.GradleWrapperMain $task "-PtargetAbi=$abi"
    if ($LASTEXITCODE -ne 0) {
        throw "Gradle build that bai (ma loi $LASTEXITCODE)"
    }
} finally {
    Pop-Location
}

if (-not (Test-Path $apkPath)) {
    throw "Khong tim thay file APK tai $apkPath"
}

$sizeMb = [Math]::Round((Get-Item $apkPath).Length / 1MB, 2)
Write-Host "APK da san sang: $apkPath ($sizeMb MB)" -ForegroundColor Green

Write-Host "`n=== DANG CAI DAT LEN DIEN THOAI QUA CAP USB ===" -ForegroundColor Cyan
& $AdbExe -s $serial install -r -d $apkPath
if ($LASTEXITCODE -ne 0) {
    Write-Host "[THU LAI] Dang go ban cu (neu khac chu ky) va cai moi..." -ForegroundColor Yellow
    & $AdbExe -s $serial uninstall com.adventure.copilot | Out-Null
    & $AdbExe -s $serial install $apkPath
}

Write-Host "`n=== CAP QUYEN CAMERA / VI TRI / BLUETOOTH ===" -ForegroundColor Cyan
$perms = @(
    "android.permission.CAMERA",
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.ACCESS_COARSE_LOCATION"
)
if ($sdk -ge 31) {
    $perms += @("android.permission.BLUETOOTH_SCAN", "android.permission.BLUETOOTH_CONNECT")
}
foreach ($p in $perms) {
    & $AdbExe -s $serial shell pm grant com.adventure.copilot $p 2>$null
}

if ($PushSampleVideo) {
    $sample = Get-ChildItem -Path $RootDir -Filter "*.mp4" -File | Sort-Object Length | Select-Object -First 1
    if ($sample) {
        Write-Host "`n=== CHEP VIDEO MAU DE TEST TREN DIEN THOAI ===" -ForegroundColor Cyan
        & $AdbExe -s $serial shell mkdir -p /sdcard/Movies/AdventureCopilot
        & $AdbExe -s $serial push $sample.FullName "/sdcard/Movies/AdventureCopilot/$($sample.Name)"
    }
}

Write-Host "`n=== MO UNG DUNG TREN DIEN THOAI ===" -ForegroundColor Cyan
& $AdbExe -s $serial shell am start -n com.adventure.copilot/.MainActivity
Write-Host "Hoan tat! App Adventure Copilot da duoc cai va mo tren $model." -ForegroundColor Green
