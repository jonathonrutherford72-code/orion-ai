# Builds a standalone native Windows GUI installer: dist\install.exe
# Compiles InstallerForm.cs with Windows' built-in .NET csc.exe, embedding
# orion_app.zip and orion_lyra.ico directly into a single install.exe binary.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StageDir = Join-Path $PSScriptRoot "stage"
$DistDir = Join-Path $Root "dist"
$OutExe = Join-Path $DistDir "install.exe"
$ZipPath = Join-Path $StageDir "orion_app.zip"
$CsPath = Join-Path $PSScriptRoot "InstallerForm.cs"
$IcoPath = Join-Path $Root "yggdrasil.ico"
if (-not (Test-Path $IcoPath)) { $IcoPath = Join-Path $Root "orion_lyra.ico" }

$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $Csc)) {
    throw "Could not find .NET C# compiler at $Csc"
}

if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null
New-Item -ItemType Directory -Path $DistDir -Force | Out-Null

# 1. Bundle clean ORION AI application files into orion_app.zip
$PayloadDir = Join-Path $StageDir "payload"
New-Item -ItemType Directory -Path (Join-Path $PayloadDir "static") -Force | Out-Null

$RootFiles = @(
    "main.py",
    "desktop_app.py",
    "raven_widget.py",
    "ecc_skills.py",
    "proactive_chronicle.py",
    "router.py",
    "image_gen.py",
    "pose_extract.py",
    "local_tools.py",
    "web_tools.py",
    "download_models.py",
    "yggdrasil.ico",
    "orion_lyra.ico",
    "requirements.txt",
    "run.bat",
    "setup.bat",
    "README.md"
)
foreach ($f in $RootFiles) {
    $src = Join-Path $Root $f
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $PayloadDir $f) -Force
    }
}
Copy-Item (Join-Path $Root "static\index.html") (Join-Path $PayloadDir "static\index.html") -Force
if (Test-Path (Join-Path $Root "skills")) {
    Copy-Item (Join-Path $Root "skills") (Join-Path $PayloadDir "skills") -Recurse -Force
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
[System.IO.Compression.ZipFile]::CreateFromDirectory($PayloadDir, $ZipPath, [System.IO.Compression.CompressionLevel]::Optimal, $false)

# 2. Compile native Windows GUI install.exe with embedded zip + Orion & Lyra icon
if (Test-Path $OutExe) { Remove-Item $OutExe -Force }
$cscArgs = @(
    "/nologo",
    "/optimize+",
    "/target:winexe",
    "/out:$OutExe",
    "/win32icon:$IcoPath",
    "/resource:$ZipPath,orion_app.zip",
    "/reference:System.dll",
    "/reference:System.Drawing.dll",
    "/reference:System.Windows.Forms.dll",
    "/reference:System.IO.Compression.dll",
    "/reference:System.IO.Compression.FileSystem.dll",
    $CsPath
)
& $Csc @cscArgs
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $OutExe)) {
    throw "csc.exe build failed (exit code $LASTEXITCODE)."
}

$sizeKb = [math]::Round((Get-Item $OutExe).Length / 1KB, 1)
Write-Output "BUILT_INSTALLER: $OutExe ($sizeKb KB)"
