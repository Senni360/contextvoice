# Daily ContextVoice launcher. Flags match `contextvoice serve/desktop --help`
# on main f19e4f9 (2026-10-14). Local start leaves --asr-spend-tag and
# --asr-budget-usd at their defaults. mic-fork forwards -OutputMode and leaves
# the mic script's ASR, language, and proposal-gate defaults. This file never
# prints secrets.
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('start', 'desktop', 'mic-fork', 'review', 'stop')]
    [string]$Command,
    [ValidateSet('plain', 'raw', 'corrected', 'agent')]
    [string]$OutputMode = 'plain',
    [ValidateSet('plain', 'annotated', 'raw', 'corrected', 'agent')]
    [string]$Output = 'plain',
    [ValidateRange(1, 65535)]
    [int]$Port = 8765
)

$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = 'D:\contextvoice-data\venv\Scripts\python.exe'
$StateDir = 'D:\contextvoice-data\runs\quickstart'
$PidFile = Join-Path $StateDir 'cv-processes.json'
$MicScript = Join-Path $PSScriptRoot 't3_mic.ps1'

function Read-State {
    if (!(Test-Path -LiteralPath $PidFile)) { return @{} }
    try {
        $obj = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
    } catch {
        return @{}
    }
    $map = @{}
    if ($null -ne $obj) {
        foreach ($prop in $obj.PSObject.Properties) { $map[$prop.Name] = [int]$prop.Value }
    }
    return $map
}

function Write-State([hashtable]$Map) {
    New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
    $json = ($Map | ConvertTo-Json -Compress)
    [IO.File]::WriteAllText($PidFile, $json, [Text.UTF8Encoding]::new($false))
}

function Set-OwnedPid([string]$Name, [int]$ProcessId) {
    $map = Read-State
    $map[$Name] = $ProcessId
    Write-State $map
}

function Remove-OwnedPid([string]$Name) {
    $map = Read-State
    if ($map.ContainsKey($Name)) {
        $map.Remove($Name)
        Write-State $map
    }
}

function Test-Alive([int]$ProcessId) {
    return $null -ne (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)
}

function Stop-Owned([string]$Name) {
    $map = Read-State
    if (!$map.ContainsKey($Name)) { return }
    $owned = [int]$map[$Name]
    if (Test-Alive $owned) {
        & taskkill.exe /PID $owned /T /F 1>$null 2>$null
    }
    Remove-OwnedPid $Name
}

function Test-Listener([int]$LocalPort) {
    try {
        $hit = @(Get-NetTCPConnection -State Listen -LocalPort $LocalPort -ErrorAction Stop)
        return $hit.Count -gt 0
    } catch {
        return $false
    }
}

function Set-LauncherEnv {
    $env:PYTHONPATH = Join-Path $Repo 'src'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    if (!(Test-Path -LiteralPath $Python)) { throw "Python is missing at $Python" }
    if (!(Test-Path -LiteralPath (Join-Path $env:PYTHONPATH 'contextvoice\cli.py'))) {
        throw 'ContextVoice source is missing next to this script.'
    }
}

# Health may require a bearer when CONTEXTVOICE_API_TOKEN is already set.
# The header is sent and never written to the host.
function Test-Health([int]$LocalPort) {
    $params = @{
        Uri = "http://127.0.0.1:$LocalPort/health"
        TimeoutSec = 3
        UseBasicParsing = $true
    }
    if ($env:CONTEXTVOICE_API_TOKEN) {
        $params.Headers = @{ Authorization = "Bearer $($env:CONTEXTVOICE_API_TOKEN)" }
    }
    try {
        $response = Invoke-WebRequest @params
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

switch ($Command) {
    'start' {
        Set-LauncherEnv
        $previous = Read-State
        if ($previous.ContainsKey('start') -and (Test-Alive ([int]$previous['start']))) {
            Write-Host "ContextVoice server is already running (pid $($previous['start']))."
            Write-Host "Console: http://127.0.0.1:$Port/console/"
            break
        }
        if (Test-Listener $Port) {
            throw "Port $Port is already in use by something this launcher does not own. Free it, then run start again."
        }
        $serverArgs = @(
            '-m', 'contextvoice.cli', 'serve',
            '--host', '127.0.0.1',
            '--port', "$Port",
            '--warm-model', '--warmup', '--follow-t3',
            '--output-mode', $OutputMode
        )
        $proc = Start-Process -FilePath $Python -ArgumentList $serverArgs -WorkingDirectory $Repo -PassThru -WindowStyle Normal
        Set-OwnedPid 'start' $proc.Id
        Write-Host "Starting warm server pid $($proc.Id) on port $Port (--warm-model --warmup --follow-t3 --output-mode $OutputMode)."
        Write-Host 'The first start loads the speech model. Waiting up to two minutes for /health.'
        $ready = $false
        foreach ($i in 1..24) {
            Start-Sleep -Seconds 5
            if (!(Test-Alive $proc.Id)) { break }
            if (Test-Health $Port) { $ready = $true; break }
        }
        if (!$ready) {
            throw "Server pid $($proc.Id) did not answer /health. Read its window, then run stop if you want it closed."
        }
        Write-Host "Ready. Console: http://127.0.0.1:$Port/console/"
        Write-Host 'In another window, focus T3 and run: .\scripts\cv.ps1 desktop'
    }
    'desktop' {
        Set-LauncherEnv
        if (!(Test-Health $Port)) {
            throw "No ContextVoice health on port $Port. Run .\scripts\cv.ps1 start first."
        }
        Write-Host "Hotkey Ctrl+Alt+Space. Paste goes to the focused window. Ctrl+C stops this window."
        & $Python -m contextvoice.cli desktop `
            --server-url "http://127.0.0.1:$Port" `
            --follow-t3 `
            --paste `
            --output $Output
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    'mic-fork' {
        if (!(Test-Path -LiteralPath $MicScript)) { throw 'scripts\t3_mic.ps1 is missing.' }
        $previous = Read-State
        $micAlive = $previous.ContainsKey('mic-server') -and (Test-Alive ([int]$previous['mic-server']))
        if ((Test-Listener $Port) -and !$micAlive) {
            throw "Port $Port is in use. Run .\scripts\cv.ps1 stop if this launcher owns path A, then start mic-fork again."
        }
        if (!$micAlive) {
            $proc = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
                '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $MicScript,
                '-Action', 'Server',
                '-ContextVoiceRepo', $Repo,
                '-ContextVoicePort', "$Port",
                '-OutputMode', $OutputMode
            ) -WorkingDirectory $Repo -PassThru -WindowStyle Normal
            Set-OwnedPid 'mic-server' $proc.Id
            Write-Host "Mic server is starting in another window (pid $($proc.Id))."
        } else {
            Write-Host "Mic server already running (pid $($previous['mic-server']))."
        }
        Write-Host 'Starting the T3 mic dev instance. Ctrl+C stops it. The mic server keeps running until .\scripts\cv.ps1 stop.'
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $MicScript -Action Dev -ContextVoicePort "$Port"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    'review' {
        Set-LauncherEnv
        $previous = Read-State
        if ($previous.ContainsKey('review') -and (Test-Alive ([int]$previous['review']))) {
            Write-Host "Review pack already running (pid $($previous['review']))."
            Write-Host 'Open http://127.0.0.1:8773/'
            break
        }
        $proc = Start-Process -FilePath $Python -ArgumentList @(
            (Join-Path $Repo 'scripts\data_user_review.py'), 'serve', '--port', '8773'
        ) -WorkingDirectory $Repo -PassThru -WindowStyle Normal
        Set-OwnedPid 'review' $proc.Id
        Write-Host "Review pack pid $($proc.Id). Open http://127.0.0.1:8773/"
        Write-Host 'The page file is D:\contextvoice-data\user-review\index.html. Saving needs this server.'
        Write-Host 'With path A running, the dictation console is http://127.0.0.1:8765/console/'
    }
    'stop' {
        Stop-Owned 'start'
        Stop-Owned 'mic-server'
        Stop-Owned 'review'
        Write-Host 'Stopped launcher-owned server, mic server, and review pack processes, if they were still running.'
    }
}
