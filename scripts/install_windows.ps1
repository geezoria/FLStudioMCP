<#
.SYNOPSIS
    Install fLMCP from a git checkout (developers). End users: `uvx flmcp-studio install`.

.DESCRIPTION
    Creates .venv, installs the package (editable) with the chosen extras and
    then runs `flmcp install`, which copies the FL Studio scripts, sets up the
    loopMIDI port + FL MIDI settings and registers the MCP server with Claude
    Desktop / Claude Code / Cursor / VS Code / Codex CLI.

.EXAMPLE
    PS> .\scripts\install_windows.ps1              # core + audio + gui extras
    PS> .\scripts\install_windows.ps1 -SkipAudio   # core only
    PS> .\scripts\install_windows.ps1 -Polyphonic  # + Spotify Basic Pitch
#>
param(
    [switch]$SkipAudio,
    [switch]$Polyphonic,
    [switch]$SkipClientConfig,
    [string]$PythonExe = "python"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $repo ".venv"
$py = Join-Path $venv "Scripts\python.exe"

# $ErrorActionPreference doesn't stop on a failing native command, so check each exit code.
function Assert-LastExitCode([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "fLMCP install aborted: $Step failed (exit code $LASTEXITCODE)."
    }
}

if (-not (Test-Path $py)) {
    & $PythonExe -m venv $venv
    Assert-LastExitCode "creating the virtual environment in $venv"
}
& $py -m pip install --upgrade pip --quiet
Assert-LastExitCode "upgrading pip"
$extras = if ($SkipAudio) { "" } else { "[audio,gui]" }
& $py -m pip install -e "$repo$extras" --quiet
Assert-LastExitCode "installing fLMCP$extras"
if ($Polyphonic) {
    # Basic Pitch pins an old TensorFlow; install its runtime deps from our extra
    # and Basic Pitch itself with --no-deps (inference runs on ONNX runtime).
    & $py -m pip install -e "$repo[polyphonic]" --quiet
    Assert-LastExitCode "installing the polyphonic extra"
    & $py -m pip install "basic-pitch>=0.4" --no-deps --quiet
    Assert-LastExitCode "installing basic-pitch"
}

$installArgs = @("install", "--command", "python")
if ($SkipClientConfig) { $installArgs += "--no-clients" }
& $py -m fl_studio_mcp @installArgs
Assert-LastExitCode "flmcp install"
