# Helper wrapper for Phase 3 Hexagon HTP v79 SDK builds using Qualcomm's Snapdragon Toolchain Docker image.
# Requires Docker Desktop to be running.

param(
    [string]$Image = "ghcr.io/snapdragon-toolchain/arm64-android:v0.8",
    [string]$Command = "bash"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot

$Docker = (Get-Command docker -ErrorAction SilentlyContinue).Source
if (-not $Docker) {
    throw "docker CLI not found in PATH."
}

& $Docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Docker daemon is not running. Start Docker Desktop before invoking Phase 3 Hexagon HTP builds."
}

Write-Host "Launching container $Image with workspace mounted at /workspace..."
& $Docker run --rm -it `
    --platform linux/amd64 `
    -v "${RepoRoot}:/workspace" `
    -w /workspace `
    $Image `
    bash -lc $Command
