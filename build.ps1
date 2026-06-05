# Builds Watchdog into a single Windows .exe and adds a Start Menu shortcut.
# Run this from PowerShell:  ./build.ps1

Write-Host "Installing PyInstaller (if needed)..." -ForegroundColor Cyan
pip install pyinstaller

Write-Host "Building Watchdog.exe ... this can take a few minutes." -ForegroundColor Cyan
python -m PyInstaller --noconfirm --onefile --windowed --name Watchdog `
    --icon watchdog.ico `
    --add-data "watchdog.ico;." `
    --collect-all faster_whisper `
    --collect-all ctranslate2 `
    --collect-all av `
    --collect-all soundfile `
    --collect-all sounddevice `
    gui.py

$exe = Join-Path $PSScriptRoot "dist\Watchdog.exe"
if (-not (Test-Path $exe)) {
    Write-Host "Build failed - Watchdog.exe was not created." -ForegroundColor Red
    exit 1
}

Write-Host "Creating Start Menu shortcut so you can search 'Watchdog'..." -ForegroundColor Cyan
$startMenu = [Environment]::GetFolderPath('Programs')
$lnk = Join-Path $startMenu "Watchdog.lnk"
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($lnk)
$shortcut.TargetPath = $exe
$shortcut.WorkingDirectory = (Split-Path $exe)
$shortcut.Description = "AI webcam event recorder"
$shortcut.Save()

Write-Host ""
Write-Host "Done!  Watchdog.exe is in the 'dist' folder." -ForegroundColor Green
Write-Host "Press the Windows key and type 'Watchdog' to launch it." -ForegroundColor Green
