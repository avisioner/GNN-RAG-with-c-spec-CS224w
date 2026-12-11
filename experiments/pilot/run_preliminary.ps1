param(
    [string]$EmbeddingModel = 'BAAI/bge-small-en-v1.5',
    [string]$OutputName = 'reproduction',
    [ValidateSet('query_code', 'question')]
    [string]$QueryMode = 'query_code',
    [ValidateSet('none', 'operator_gloss')]
    [string]$QueryTransform = 'none',
    [string]$EmbeddingRevision = '',
    [double]$DenseWeight = 1.0,
    [switch]$SkipRerank,
    [switch]$Offline
)
$ErrorActionPreference = 'Stop'
$projectDir = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$baselineDir = Join-Path $projectDir 'baseline'
$resultsDir = Join-Path $projectDir 'experiments/reproductions/pilot_baseline'
$pythonPath = Join-Path $baselineDir '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Create baseline/.venv and install requirements-preliminary-lock.txt first (CPU PyTorch index required).'
}
$env:HF_HOME = Join-Path $baselineDir '.cache/huggingface'
$env:HF_HUB_DISABLE_XET = '1'
$env:PYTHONUTF8 = '1'
if ($Offline) { $env:HF_HUB_OFFLINE = '1' }
try {
    $rerankArgs = @()
    if (-not $SkipRerank) { $rerankArgs = @('--rerank') }
    $revisionArgs = @()
    if ($EmbeddingRevision) { $revisionArgs = @('--embedding-revision', $EmbeddingRevision) }
    & $pythonPath -u (Join-Path $baselineDir 'specgraph_baselines/retrieval_baselines.py') `
        --embedding-model $EmbeddingModel --lexical-mode content @rerankArgs @revisionArgs `
        --chunks (Join-Path $projectDir 'experiments/pilot/artifacts/corpus_v1/chunks.jsonl') `
        --queries (Join-Path $projectDir 'data/benchmark/pilot.jsonl') `
        --query-mode $QueryMode --query-transform $QueryTransform --dense-weight $DenseWeight `
        --top-k 5 10 50 --candidate-k 50 --threads 4 `
        --output-dir (Join-Path $resultsDir $OutputName)
    if ($LASTEXITCODE -ne 0) { throw "Baseline exited with code $LASTEXITCODE" }
} finally {
    if ($Offline) { Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue }
}
