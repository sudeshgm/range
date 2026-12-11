<#
.SYNOPSIS
  Launch the Range web viewer on Windows (e.g. a Windows Azure VM). Same behaviour as scripts/launch-viewer.sh.

  Inside a checkout:  powershell -ExecutionPolicy Bypass -File scripts\launch-viewer.ps1 [-Update] [-Stop]
  Anywhere:           clone or download the repo, then run the file above from it.

.NOTES
  Environment: PORT (default 5173), BRANCH (default generic-adapters), REF, MODE (prod|dev), FORCE_INSTALL=1.
  Needs Node >= 22.12: if it is missing or older, Node 22 LTS is downloaded into %LOCALAPPDATA%\range-node (no admin).
  If PowerShell refuses to run scripts:  Set-ExecutionPolicy -Scope Process Bypass
#>
param([switch]$Update, [switch]$Stop)
$ErrorActionPreference = "Stop"

function Log($m) { Write-Host "[viewer] $m" -ForegroundColor Cyan }
function Port { if ($env:PORT) { $env:PORT } else { "5173" } }
$Branch = if ($env:BRANCH) { $env:BRANCH } else { "generic-adapters" }
$Mode = if ($env:MODE) { $env:MODE } else { "prod" }

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not (Test-Path (Join-Path $Repo "src\range")) -or -not (Test-Path (Join-Path $Repo "vite.config.ts"))) {
  throw "$Repo is not a Range checkout (run scripts\launch-viewer.ps1 from a clone)"
}
Set-Location $Repo
$State = Join-Path $Repo ".range-viewer"
New-Item -ItemType Directory -Force -Path $State | Out-Null
$PidFile = Join-Path $State "server.pid"

function Stop-Viewer {
  if (Test-Path $PidFile) {
    $p = (Get-Content $PidFile | Select-Object -First 1)
    if ($p -and (Get-Process -Id $p -ErrorAction SilentlyContinue)) {
      Log "stopping the previous viewer server (pid $p)"
      & taskkill /PID $p /T /F | Out-Null
    }
    Remove-Item $PidFile -Force
  }
}
if ($Stop) { Stop-Viewer; Log "stopped"; exit 0 }

# ---- git
if ($Update -or $env:REF) {
  Log "fetching origin"
  git fetch --quiet origin --tags
  if ($env:REF) { git checkout --quiet --detach $env:REF }
  else {
    git checkout --quiet $Branch
    git merge --ff-only --quiet "origin/$Branch"
    if ($LASTEXITCODE -ne 0) { Log "note: cannot fast-forward $Branch; staying at $(git rev-parse --short HEAD)" }
  }
}
Log "checkout $Repo at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

# ---- Node >= 22.12
function Node-Ok {
  $node = Get-Command node -ErrorAction SilentlyContinue
  if (-not $node) { return $false }
  $v = [version]((& node -p "process.versions.node").Trim())
  return ($v.Major -gt 22) -or ($v.Major -eq 22 -and $v.Minor -ge 12)
}
if (-not (Node-Ok)) {
  $root = Join-Path $env:LOCALAPPDATA "range-node"
  $have = Get-ChildItem -Path $root -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending |
    Where-Object { Test-Path (Join-Path $_.FullName "node.exe") } | Select-Object -First 1
  if ($have) { $env:PATH = "$($have.FullName);$env:PATH" }
  if (-not (Node-Ok)) {
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
    $ver = $env:NODE_VERSION
    if (-not $ver) {
      $ver = (Invoke-RestMethod https://nodejs.org/dist/index.json | Where-Object { $_.version -like "v22.*" } |
        Select-Object -First 1).version
    }
    $dir = Join-Path $root "node-$ver-win-$arch"
    if (-not (Test-Path (Join-Path $dir "node.exe"))) {
      Log "downloading Node $ver (win-$arch) into $dir (no admin)"
      New-Item -ItemType Directory -Force -Path $dir | Out-Null
      $zip = Join-Path $env:TEMP "node-$ver-win-$arch.zip"
      Invoke-WebRequest "https://nodejs.org/dist/$ver/node-$ver-win-$arch.zip" -OutFile $zip
      Expand-Archive -Path $zip -DestinationPath $root -Force
    }
    $env:PATH = "$dir;$env:PATH"
  }
  if (-not (Node-Ok)) { throw "could not get Node >= 22.12" }
}
Log "Node $(& node -v), npm $(& npm -v)"

# ---- dependencies
$stamp = Join-Path $State "package-lock.sha"
$sha = (Get-FileHash package-lock.json -Algorithm SHA256).Hash
$need = ($env:FORCE_INSTALL -eq "1") -or -not (Test-Path "node_modules\.bin\vite.cmd") -or
  -not (Test-Path $stamp) -or ((Get-Content $stamp | Select-Object -First 1) -ne $sha)
if ($need) { Log "installing dependencies (npm ci)"; & npm ci --no-audit --no-fund; if ($LASTEXITCODE) { throw "npm ci failed" }; Set-Content $stamp $sha }
else { Log "dependencies up to date (set FORCE_INSTALL=1 to reinstall)" }

# ---- build + serve
Stop-Viewer
$P = Port
if ($Mode -eq "prod") {
  Log "building the production bundle (npm run build)"
  if (Test-Path ".vercel\output") { Remove-Item -Recurse -Force ".vercel\output" }
  & npm run build *> (Join-Path $State "build.log")
  if ($LASTEXITCODE -or -not (Test-Path ".vercel\output\nitro.json")) { Get-Content (Join-Path $State "build.log") -Tail 30; throw "build failed" }
  $args_ = @("vite", "preview", "--host", "0.0.0.0", "--port", $P, "--strictPort")
} else {
  $args_ = @("vite", "dev", "--host", "0.0.0.0", "--port", $P, "--strictPort")
}
$log = Join-Path $State "server.log"
$proc = Start-Process -FilePath "npx.cmd" -ArgumentList $args_ -WorkingDirectory $Repo -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput $log -RedirectStandardError (Join-Path $State "server.err.log")
Set-Content $PidFile $proc.Id
$ok = $false
for ($i = 0; $i -lt 120; $i++) {
  try { Invoke-WebRequest "http://127.0.0.1:$P/" -UseBasicParsing -TimeoutSec 3 | Out-Null; $ok = $true; break } catch { Start-Sleep 1 }
}
if (-not $ok) { Get-Content $log -Tail 30; throw "the server did not come up on port $P (log: $log)" }

$pub = try { (Invoke-RestMethod https://api.ipify.org -TimeoutSec 4) } catch { "" }
Write-Host ""
Log "viewer is up ($Mode, pid $($proc.Id), log $log)"
Write-Host "  Local:   http://localhost:$P/"
if ($pub) { Write-Host "  Public:  http://${pub}:$P/   (only if the Azure NSG / Windows firewall allows inbound TCP $P)" }
Write-Host "  Links (the page starts on Hellas; click the `"Underwood`" tab for the woods):"
Write-Host "    default (Hellas, Mars look nasa)   http://localhost:$P/"
Write-Host "    Mars look classic                  http://localhost:$P/?marslook=classic"
Write-Host "    woods_v2                           http://localhost:$P/?woodslook=woods_v2"
Write-Host "    woods_v2 + suv_v2                  http://localhost:$P/?woodslook=woods_v2&suvlook=suv_v2"
Write-Host ""
Write-Host "  Azure: add an inbound NSG rule for TCP $P, or use an SSH tunnel:  ssh -L ${P}:localhost:$P <user>@<vm-address>"
Write-Host "  The VM only serves files; the 3D graphics are drawn by WebGL in your browser."
Write-Host "  Update: scripts\launch-viewer.ps1 -Update     Stop: scripts\launch-viewer.ps1 -Stop"
