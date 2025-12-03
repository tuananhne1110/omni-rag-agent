# Copy nvidia_rag folder to build output
# This script should be run after repo.bat build --stage-only --release

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
# Go up: source/extensions/omni.ai.langchain.agent.rag -> source/extensions -> source -> repo root
$repoRoot = (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $scriptRoot)))
$sourcePath = Join-Path $scriptRoot "nvidia_rag"
$targetPath = Join-Path $repoRoot "_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag\nvidia_rag"

if (Test-Path $sourcePath) {
    Write-Host "Copying nvidia_rag from $sourcePath to $targetPath"
    if (Test-Path $targetPath) {
        Remove-Item $targetPath -Recurse -Force
    }
    $targetParent = Split-Path $targetPath -Parent
    if (-not (Test-Path $targetParent)) {
        New-Item -ItemType Directory -Path $targetParent -Force | Out-Null
    }
    Copy-Item -Path $sourcePath -Destination $targetPath -Recurse -Force
    Write-Host "nvidia_rag copied successfully"
} else {
    Write-Host "ERROR: Source nvidia_rag folder not found at $sourcePath"
    exit 1
}

