param(
    [ValidateSet('Setup', 'Check', 'Dev')][string]$Action = 'Dev',
    [switch]$SkipInstall,
    [ValidateRange(1, 65535)][int]$ContextVoicePort = 8765
)
$ErrorActionPreference = 'Stop'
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
        & git apply --reverse --check $patch 2>$null
        if ($LASTEXITCODE -ne 0) {
            & git apply --check $patch
            Assert-Exit 'Check mic patch'
            & git apply $patch
            Assert-Exit 'Apply mic patch'
        }
        if (!$SkipInstall) {
            # The upstream lockfile is pnpm 11; install only web/server and their dependencies.
            & corepack pnpm install --frozen-lockfile --filter '@t3tools/monorepo' --filter '@t3tools/web...' --filter 't3...' --filter '@t3tools/oxlint-plugin-t3code...' --filter '@t3tools/scripts...' --store-dir "$runtime\pnpm-store"
            Assert-Exit 'Install'
        }
        return
    }
    $vp = Join-Path $fork 'node_modules\.bin\vp.cmd'
    if (!(Test-Path -LiteralPath $vp)) { throw 'Dependencies are missing. Run -Action Setup.' }
    $env:PATH = "$fork\node_modules\.bin;$env:PATH"
    if ($Action -eq 'Check') {
        & $vp test run apps/web/src/lib/contextVoiceAudio.test.ts apps/web/src/lib/contextVoiceContext.test.ts apps/web/vite/contextVoice.test.ts
        Assert-Exit 'Focused tests'
        & $vp lint apps/web/src/components/ChatView.tsx apps/web/src/components/chat/ChatComposer.tsx apps/web/src/components/chat/ContextVoiceMic.tsx apps/web/src/lib/contextVoiceAudio.ts apps/web/src/lib/contextVoiceAudio.test.ts apps/web/src/lib/contextVoiceContext.ts apps/web/src/lib/contextVoiceContext.test.ts apps/web/vite.config.ts apps/web/vite/contextVoice.ts apps/web/vite/contextVoice.test.ts
        Assert-Exit 'Focused lint'
        & $vp run --filter '@t3tools/web' typecheck
        Assert-Exit 'Web typecheck'
        & $vp run --filter '@t3tools/web' build
        Assert-Exit 'Web build'
        return
    }
    $env:CONTEXTVOICE_MIC = '1'
    $env:CONTEXTVOICE_PORT = "$ContextVoicePort"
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
