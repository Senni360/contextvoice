param(
    [ValidateSet('Setup', 'Check', 'Server', 'Dev')][string]$Action = 'Dev',
    [switch]$SkipInstall,
    [ValidateRange(1, 65535)][int]$ContextVoicePort = 8765,
    [string]$ContextVoiceRepo = 'C:\Users\senni\contextvoice',
    [switch]$AllowCloudCorrection,
    [ValidateSet('plain','raw','corrected','agent')][string]$OutputMode='plain',
    [ValidateSet('none','phonetic','acoustic')][string]$ProposalGate='none',
    [ValidateSet('auto','en','nl')][string]$AsrLanguage='auto',
    [ValidateSet('whisper','openrouter')][string]$Asr='whisper',
    [string]$AsrModel,
    [switch]$ProjectLexicon,
    [string]$PersonalMemory,
    [string]$CloudProjectPath = 'D:\contextvoice-data\t3-mic-runtime\independent-auth-repo',
    [string]$CloudThreadId
)
$ErrorActionPreference = 'Stop'
if ($ProposalGate -ne 'none' -and !$AllowCloudCorrection) { throw 'A proposal gate requires explicit -AllowCloudCorrection.' }
if ($Asr -eq 'openrouter' -and (!$AsrModel -or !$AllowCloudCorrection)) { throw 'OpenRouter audio requires -AsrModel and -AllowCloudCorrection.' }
$fork = 'D:\contextvoice-data\t3code-fork'
$runtime = 'D:\contextvoice-data\t3-mic-runtime'
$patch = Join-Path $PSScriptRoot '..\docs\patches\t3-mic.patch'
$base = '98a6246d07624432a6e6d0ab4fb87bede90a49a6'
New-Item -ItemType Directory -Force -Path $runtime, "$runtime\tmp" | Out-Null
# ContextVoice uses Windows autocrlf; normalize the exported patch before git apply.
if (Test-Path -LiteralPath $patch) {
    $normalizedPatch = "$runtime\t3-mic.patch"
    [IO.File]::WriteAllText($normalizedPatch, [IO.File]::ReadAllText($patch).Replace("`r`n", "`n"), [Text.UTF8Encoding]::new($false))
    $patch = $normalizedPatch
}
$env:COREPACK_HOME = "$runtime\corepack"
$env:npm_config_cache = "$runtime\npm-cache"
$env:PNPM_HOME = "$runtime\pnpm"
$env:npm_config_store_dir = "$runtime\pnpm-store"
$env:ELECTRON_CACHE = "$runtime\electron"
$env:TEMP = "$runtime\tmp"
$env:TMP = "$runtime\tmp"

function Assert-Exit([string]$Operation) {
    if ($LASTEXITCODE -ne 0) { throw "$Operation failed (exit $LASTEXITCODE)." }
}

function Assert-MicServer([switch]$AllowAbsent) {
    if ($AllowAbsent -and !(Get-NetTCPConnection -State Listen -LocalPort $ContextVoicePort -ErrorAction SilentlyContinue)) {
        Write-Host "No ContextVoice listener on port $ContextVoicePort yet. Start -Action Server before using the mic."
        return
    }
    $headers = @{}
    if ($env:CONTEXTVOICE_API_TOKEN) { $headers.Authorization = "Bearer $env:CONTEXTVOICE_API_TOKEN" }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$ContextVoicePort/health" -Headers $headers -TimeoutSec 5
    } catch {
        throw "ContextVoice health unavailable on port $ContextVoicePort. Start -Action Server; do not reuse an unknown listener."
    }
    $e = $health.engines
    $expectedLocal = !$AllowCloudCorrection
    $expectedResolver = if ($AllowCloudCorrection) { 'generative' } else { 'none' }
    $expectedFusion = if ($ProjectLexicon) { 'lexicon' } else { 'code-suggestions' }
    $expectedWarm = $Asr -eq 'whisper'
    $expectedAcoustic = $expectedWarm -and $ProposalGate -eq 'none'
    if ($health.local_only -ne $expectedLocal -or $e.allow_cloud -ne [bool]$AllowCloudCorrection -or
        $e.asr -ne $Asr -or $e.asr_hints -ne $true -or
        $e.fusion -ne $expectedFusion -or $e.acoustic_verify -ne $expectedAcoustic -or
        $e.keep_model_loaded -ne $expectedWarm -or $e.device -ne 'cuda' -or
        $e.output_mode -ne $OutputMode -or $e.proposal_gate -ne $ProposalGate -or $e.asr_language -ne $AsrLanguage -or
        $e.decoder -ne 'none' -or $e.resolver -ne $expectedResolver -or $e.decision -ne 'none' -or
        ($AllowCloudCorrection -and $e.model -ne 'openai/gpt-6.1-sol') -or
        $health.context_sessions_available -ne $true) {
        throw "Port $ContextVoicePort has a different ContextVoice configuration. Use -Action Server on a free port; no existing process was stopped."
    }
    Write-Host "Validated local mic preset on port $ContextVoicePort (Whisper CUDA, hints, code-suggestions, acoustic verification, warm model)."
    if ($AllowCloudCorrection) { Write-Host 'Explicit cloud generative correction is enabled; use the approved public fixture only.' }
}

if ($Action -eq 'Server') {
    # This is a fork-specific opt-in preset. ContextVoice CLI defaults remain unchanged.
    if (Get-NetTCPConnection -State Listen -LocalPort $ContextVoicePort -ErrorAction SilentlyContinue) {
        Assert-MicServer
        Write-Host 'The existing validated server remains owned by its original launcher.'
        return
    }
    $python = 'D:\contextvoice-data\venv\Scripts\python.exe'
    $source = Join-Path $ContextVoiceRepo 'src'
    if (!(Test-Path -LiteralPath "$source\contextvoice\cli.py")) { throw 'ContextVoice source is missing.' }
    $previousPythonPath = $env:PYTHONPATH
    $env:PYTHONPATH = $source
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    try {
        $help = & $python -m contextvoice.cli serve --help
        Assert-Exit 'Check server CLI'
        if (($help -join "`n") -notmatch '--acoustic-verify') {
            throw 'This source has no --acoustic-verify integration yet. Update main before starting the mic server.'
        }
        Write-Host "Starting owned local mic server on port $ContextVoicePort. Ctrl+C releases its GPU model."
        $fusion = if ($ProjectLexicon) { 'lexicon' } else { 'code-suggestions' }
        $serverArgs = @('-m', 'contextvoice.cli', 'serve', '--host', '127.0.0.1', '--port', "$ContextVoicePort", '--asr', $Asr, '--asr-language', $AsrLanguage, '--output-mode', $OutputMode, '--proposal-gate', $ProposalGate, '--device', 'cuda', '--asr-hints', '--fusion', $fusion, '--phonetic', 'none', '--decoder', 'none')
        if ($Asr -eq 'whisper') { $serverArgs += @('--warm-model', '--warmup'); if ($ProposalGate -eq 'none') { $serverArgs += '--acoustic-verify' } }
        if ($AsrModel) { $serverArgs += @('--asr-model', $AsrModel) }
        if ($ProjectLexicon) { $serverArgs += '--project-lexicon' }
        if ($PersonalMemory) { $serverArgs += @('--personal-memory', $PersonalMemory) }
        if ($AllowCloudCorrection) {
            $serverArgs += @('--resolver', 'generative', '--model', 'openai/gpt-6.1-sol', '--allow-cloud')
        } else { $serverArgs += @('--resolver', 'none') }
        & $python @serverArgs
        Assert-Exit 'Local mic server'
    } finally { $env:PYTHONPATH = $previousPythonPath }
    return
}

if ($Action -eq 'Setup' -and !(Test-Path -LiteralPath $fork)) {
    & git clone --depth 1 https://github.com/pingdotgg/t3code.git $fork
    Assert-Exit 'Clone'
}
if (!(Test-Path -LiteralPath "$fork\.git")) { throw 'Run -Action Setup first.' }
$remote = & git -C $fork remote get-url origin
Assert-Exit 'Read upstream'
if ($remote -notin @('https://github.com/pingdotgg/t3code.git', 'https://github.com/pingdotgg/t3code')) {
    throw 'The separate clone must use pingdotgg/t3code as upstream.'
}
Push-Location $fork
try {
    if ($Action -eq 'Setup') {
        $branch = & git branch --show-current
        if ($branch -ne 'contextvoice-sprint2') {
            if (& git status --porcelain) { throw 'Clone has changes; refusing to switch it.' }
            if ((& git rev-parse HEAD) -ne $base) {
                & git fetch --depth 1 origin $base
                Assert-Exit 'Fetch pinned upstream'
            }
            & git switch -c contextvoice-sprint2 $base
            Assert-Exit 'Create fork branch'
        }
        if (!(Test-Path -LiteralPath "$fork\apps\web\src\components\chat\ContextVoiceMic.tsx")) {
            & git apply --check $patch
            Assert-Exit 'Check mic patch'
            & git apply $patch
            Assert-Exit 'Apply mic patch'
        }
        & D:\contextvoice-data\venv\Scripts\python.exe (Join-Path $PSScriptRoot 'product_t3_modes.py') --fork $fork
        Assert-Exit 'Apply isolated sprint modes'
        if (!$SkipInstall) {
            # The upstream lockfile is pnpm 11; install only web/server and their dependencies.
            & corepack pnpm install --frozen-lockfile --filter '@t3tools/monorepo' --filter '@t3tools/web...' --filter 't3...' --filter '@t3tools/oxlint-plugin-t3code...' --filter '@t3tools/scripts...' --store-dir "$runtime\pnpm-store"
            Assert-Exit 'Install'
        }
        return
    }
    & D:\contextvoice-data\venv\Scripts\python.exe (Join-Path $PSScriptRoot 'product_t3_modes.py') --fork $fork
    Assert-Exit 'Apply isolated sprint modes'
    $vp = Join-Path $fork 'node_modules\.bin\vp.cmd'
    if (!(Test-Path -LiteralPath $vp)) { throw 'Dependencies are missing. Run -Action Setup.' }
    $env:PATH = "$fork\node_modules\.bin;$env:PATH"
    if ($Action -eq 'Check') {
        & $vp test run apps/web/src/lib/contextVoiceAudio.test.ts apps/web/src/lib/contextVoiceContext.test.ts apps/web/src/lib/contextVoiceResult.test.ts apps/web/vite/contextVoice.test.ts
        Assert-Exit 'Focused tests'
        & $vp lint apps/web/src/components/ChatView.tsx apps/web/src/components/chat/ChatComposer.tsx apps/web/src/components/chat/ContextVoiceMic.tsx apps/web/src/components/chat/ContextVoiceReview.tsx apps/web/src/lib/contextVoiceResult.ts apps/web/src/lib/contextVoiceResult.test.ts apps/web/src/lib/contextVoiceAudio.ts apps/web/src/lib/contextVoiceAudio.test.ts apps/web/src/lib/contextVoiceContext.ts apps/web/src/lib/contextVoiceContext.test.ts apps/web/vite.config.ts apps/web/vite/contextVoice.ts apps/web/vite/contextVoice.test.ts
        Assert-Exit 'Focused lint'
        & $vp run --filter '@t3tools/web' typecheck
        Assert-Exit 'Web typecheck'
        & $vp run --filter '@t3tools/web' build
        Assert-Exit 'Web build'
        return
    }
    Assert-MicServer -AllowAbsent
    if ($AllowCloudCorrection -and (!$CloudThreadId -or !(Test-Path -LiteralPath $CloudProjectPath))) {
        throw 'Explicit cloud correction requires -CloudThreadId and an existing approved public -CloudProjectPath.'
    }
    $env:CONTEXTVOICE_MIC = '1'
    $env:CONTEXTVOICE_PROPOSAL_GATE = $ProposalGate
    $env:CONTEXTVOICE_ASR = $Asr
    $env:CONTEXTVOICE_PROJECT_LEXICON = if ($ProjectLexicon) { '1' } else { '0' }
    $env:CONTEXTVOICE_PORT = "$ContextVoicePort"
    $env:CONTEXTVOICE_ALLOW_CLOUD_CORRECTION = if ($AllowCloudCorrection) { '1' } else { '0' }
    $env:CONTEXTVOICE_CLOUD_PROJECT_PATH = if ($AllowCloudCorrection) { (Resolve-Path -LiteralPath $CloudProjectPath).Path } else { $null }
    $env:CONTEXTVOICE_CLOUD_THREAD_ID = if ($AllowCloudCorrection) { $CloudThreadId } else { $null }
    $env:T3CODE_HOME = "$runtime\home"
    $env:T3CODE_PORT_OFFSET = '2000'
    # Bundled dev avoids thousands of simultaneous browser import requests on this large app.
    $env:T3CODE_BUNDLED_DEV = '1'
    $env:T3CODE_AUTO_BOOTSTRAP_PROJECT_FROM_CWD = 'false'
    Remove-Item Env:VITE_HTTP_URL, Env:VITE_WS_URL, Env:T3CODE_DEV_AUTH_TOKEN -ErrorAction SilentlyContinue
    # Explicit --home-dir prevents upstream defaults from ever opening the installed .t3.
    # Stay in the foreground: Ctrl+C stops the tracked runner and its children.
    & node scripts/dev-runner.ts dev --home-dir "$runtime\home" --host 127.0.0.1
    Assert-Exit 'Dev runner'
} finally {
    Pop-Location
}
