# Builds the q4elite chat APK without Gradle.
#
#   powershell -ExecutionPolicy Bypass -File scripts\build_apk.ps1
#
# Toolchain: Android SDK build-tools (aapt2/d8/zipalign/apksigner) + a JDK.
# The engine and the HTP skeleton are packaged as native libs so the installer extracts
# them into nativeLibraryDir, where the app can execute them.

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$AppDir   = Join-Path $RepoRoot "app"
$OutDir   = Join-Path $RepoRoot "build\apk"
$DistDir  = Join-Path $RepoRoot "dist"

function Resolve-Sdk {
    if ($env:ANDROID_HOME -and (Test-Path $env:ANDROID_HOME)) { return $env:ANDROID_HOME }
    $p = Join-Path $env:LOCALAPPDATA "Android\Sdk"
    if (Test-Path $p) { return $p }
    throw "Android SDK not found."
}

function Resolve-BuildTools([string]$Sdk) {
    $root = Join-Path $Sdk "build-tools"
    $pref = Join-Path $root "36.0.0"
    if (Test-Path $pref) { return $pref }
    $latest = Get-ChildItem $root -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if (-not $latest) { throw "No build-tools installed." }
    return $latest.FullName
}

function Resolve-Java {
    $candidates = @(
        (Join-Path $env:ProgramFiles "Android\Android Studio\jbr\bin\java.exe"),
        (Join-Path $env:ProgramFiles "Java\jdk-21\bin\java.exe")
    )
    foreach ($c in $candidates) { if (Test-Path $c) { return (Split-Path $c -Parent) } }
    $cmd = Get-Command java -ErrorAction SilentlyContinue
    if ($cmd) { return (Split-Path $cmd.Source -Parent) }
    throw "JDK not found."
}

$Sdk = Resolve-Sdk
$Bt = Resolve-BuildTools $Sdk
$JavaBin = Resolve-Java
$AndroidJar = Join-Path $Sdk "platforms\android-35\android.jar"
if (-not (Test-Path $AndroidJar)) {
    $AndroidJar = (Get-ChildItem (Join-Path $Sdk "platforms") -Directory |
        Sort-Object Name -Descending | Select-Object -First 1).FullName + "\android.jar"
}
$Aapt2 = Join-Path $Bt "aapt2.exe"
$D8 = Join-Path $Bt "d8.bat"
$ZipAlign = Join-Path $Bt "zipalign.exe"
$ApkSigner = Join-Path $Bt "apksigner.bat"

foreach ($tool in @($Aapt2, $D8, $ZipAlign, $ApkSigner, $AndroidJar)) {
    if (-not (Test-Path $tool)) { throw "Missing tool: $tool" }
}
$env:JAVA_HOME = (Split-Path $JavaBin -Parent)
$env:PATH = "$JavaBin;$env:PATH"

Write-Host "SDK        : $Sdk"
Write-Host "build-tools: $Bt"
Write-Host "JDK        : $JavaBin"

$EngineJni = Join-Path $RepoRoot "build\android-arm64\libq4elite_jni.so"
$Skel = Join-Path $RepoRoot "build\android-arm64\libq4e_htp_skel.so"
if (-not (Test-Path $EngineJni)) { throw "Missing $EngineJni (run scripts\build_engine.ps1 first)." }
if (-not (Test-Path $Skel)) { throw "Missing $Skel (run scripts\build_npu_htp.ps1 first)." }

if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path $OutDir, (Join-Path $OutDir "classes"),
    (Join-Path $OutDir "dex"), (Join-Path $OutDir "native\lib\arm64-v8a"), $DistDir | Out-Null

# 1. Resource-less link: manifest + assets (the chat UI) -> base APK.
$BaseApk = Join-Path $OutDir "base.apk"
& $Aapt2 link -o $BaseApk -I $AndroidJar --manifest (Join-Path $AppDir "AndroidManifest.xml") `
    -A (Join-Path $AppDir "assets") --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed ($LASTEXITCODE)" }

# 2. Java -> class -> dex.
$Sources = Get-ChildItem (Join-Path $AppDir "java") -Recurse -Filter *.java | ForEach-Object { $_.FullName }
$ClassDir = Join-Path $OutDir "classes"
$Javac = Join-Path $JavaBin "javac.exe"
$JavacArgs = @("--release", "11", "-encoding", "UTF-8", "-classpath", $AndroidJar, "-d", $ClassDir) + $Sources
& $Javac $JavacArgs
if ($LASTEXITCODE -ne 0) { throw "javac failed ($LASTEXITCODE)" }

$ClassFiles = Get-ChildItem $ClassDir -Recurse -Filter *.class | ForEach-Object { $_.FullName }
$D8Args = @("--lib", $AndroidJar, "--min-api", "29", "--output", (Join-Path $OutDir "dex")) + $ClassFiles
& $D8 $D8Args
if ($LASTEXITCODE -ne 0) { throw "d8 failed ($LASTEXITCODE)" }

# 3. Add classes.dex + native libs to the APK.
Push-Location (Join-Path $OutDir "dex")
try {
    & (Join-Path $JavaBin "jar.exe") uf $BaseApk classes.dex
    if ($LASTEXITCODE -ne 0) { throw "jar (dex) failed ($LASTEXITCODE)" }
} finally { Pop-Location }

Copy-Item $EngineJni (Join-Path $OutDir "native\lib\arm64-v8a\libq4elite_jni.so") -Force
Copy-Item $Skel (Join-Path $OutDir "native\lib\arm64-v8a\libq4e_htp_skel.so") -Force
Push-Location (Join-Path $OutDir "native")
try {
    & (Join-Path $JavaBin "jar.exe") uf $BaseApk lib
    if ($LASTEXITCODE -ne 0) { throw "jar (libs) failed ($LASTEXITCODE)" }
} finally { Pop-Location }

# 4. Align + sign with a local debug key.
$Aligned = Join-Path $OutDir "aligned.apk"
& $ZipAlign -f 4 $BaseApk $Aligned
if ($LASTEXITCODE -ne 0) { throw "zipalign failed ($LASTEXITCODE)" }

$Ks = Join-Path $env:USERPROFILE ".android\debug.keystore"
$KsDir = Split-Path $Ks -Parent
if (-not (Test-Path $KsDir)) { New-Item -ItemType Directory -Force -Path $KsDir | Out-Null }
if (-not (Test-Path $Ks)) {
    & (Join-Path $JavaBin "keytool.exe") -genkeypair -keystore $Ks -storepass android `
        -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 `
        -dname "CN=Android Debug,O=Android,C=US"
    if ($LASTEXITCODE -ne 0) { throw "keytool failed ($LASTEXITCODE)" }
}

$Apk = Join-Path $DistDir "q4elite-chat.apk"
& $ApkSigner sign --ks $Ks --ks-pass pass:android --key-pass pass:android --out $Apk $Aligned
if ($LASTEXITCODE -ne 0) { throw "apksigner failed ($LASTEXITCODE)" }
& $ApkSigner verify --print-certs $Apk | Select-Object -First 3

$Info = Get-Item $Apk
$Sha = (Get-FileHash $Apk -Algorithm SHA256).Hash.ToLower()
Write-Host ("`nAPK: {0} ({1:N0} bytes)`nsha256: {2}" -f $Info.FullName, $Info.Length, $Sha)
Write-Host "Install: adb install -r `"$Apk`""
