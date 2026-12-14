[CmdletBinding()]
param(
    [string] $PromptFile = "$PSScriptRoot/../../scenes/meadow_dance/backgrounds/mani-pass-valley.prompt.txt",
    [string] $OutputDirectory = "$PSScriptRoot/../../scenes/meadow_dance/backgrounds"
)

$ErrorActionPreference = 'Stop'
$promptText = (Get-Content -LiteralPath $PromptFile -Raw -Encoding utf8)
if ([string]::IsNullOrWhiteSpace($promptText)) {
    throw "The prompt file is empty: $PromptFile"
}

$directory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
[void][System.IO.Directory]::CreateDirectory($directory)
$stem = [System.IO.Path]::GetFileNameWithoutExtension($PromptFile) -replace '\.prompt$', ''
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')
$unique = [Guid]::NewGuid().ToString('N').Substring(0, 12)
$requestedPath = Join-Path $directory "$stem-$stamp-$unique.png"

$inheritProxy = $env:HTTPS_PROXY -and -not $env:GFLOW_CLI_BROWSER_PROXY
try {
    if ($inheritProxy) { $env:GFLOW_CLI_BROWSER_PROXY = $env:HTTPS_PROXY }
    $response = & gflow image t2i ($promptText.Trim()) --model nano3 --aspect '16:9' --out-file $requestedPath --json
    if ($LASTEXITCODE -ne 0) {
        throw "gflow image t2i exited with code $LASTEXITCODE."
    }
} finally {
    if ($inheritProxy) { Remove-Item Env:GFLOW_CLI_BROWSER_PROXY -ErrorAction SilentlyContinue }
}

$result = ($response -join [Environment]::NewLine) | ConvertFrom-Json
if ($result.status -ne 'ok' -or @($result.images).Count -ne 1) {
    throw 'gflow did not report one successful image.'
}

# Flow can change the extension to match the downloaded bytes.
$savedPath = $result.images[0].local_path
if ([string]::IsNullOrWhiteSpace($savedPath)) {
    throw 'gflow returned an image without a local_path.'
}
$image = Get-Item -LiteralPath $savedPath -ErrorAction SilentlyContinue
if ($image -isnot [System.IO.FileInfo] -or $image.Length -eq 0) {
    throw "The image reported by gflow is missing or empty: $savedPath"
}
$image.FullName
