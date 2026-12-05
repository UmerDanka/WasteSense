<#
.SYNOPSIS
Compile Paper/WasteSense.tex using MiKTeX pdflatex + bibtex.
#>
param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$PaperDir = Join-Path $RepoRoot "Paper"

Push-Location $PaperDir
try {
    if ($Clean) {
        Remove-Item -ErrorAction SilentlyContinue *.aux, *.bbl, *.blg, *.log, *.out, *.toc, *.fls, *.fdb_latexmk
    }

    & pdflatex -interaction=nonstopmode -halt-on-error WasteSense.tex
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & bibtex WasteSense
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & pdflatex -interaction=nonstopmode -halt-on-error WasteSense.tex
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & pdflatex -interaction=nonstopmode -halt-on-error WasteSense.tex
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "Successfully compiled Paper\WasteSense.pdf"
}
finally {
    Pop-Location
}
