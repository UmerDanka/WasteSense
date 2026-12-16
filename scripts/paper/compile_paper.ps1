<#
.SYNOPSIS
Compile Paper/WasteSense.tex (standalone) or Paper/WasteSense_modular.tex using MiKTeX pdflatex (+ bibtex when needed).
#>
param(
    [switch]$Clean,
    [string]$Target = "WasteSense.tex"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$PaperDir = Join-Path $RepoRoot "Paper"
$BaseName = [System.IO.Path]::GetFileNameWithoutExtension($Target)

Push-Location $PaperDir
try {
    if ($Clean) {
        Remove-Item -ErrorAction SilentlyContinue "$BaseName.aux", "$BaseName.bbl", "$BaseName.blg", "$BaseName.log", "$BaseName.out", "$BaseName.toc", "$BaseName.fls", "$BaseName.fdb_latexmk"
    }

    & pdflatex -interaction=nonstopmode -halt-on-error $Target
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $AuxPath = Join-Path $PaperDir "$BaseName.aux"
    $NeedsBibtex = (Test-Path $AuxPath) -and (Select-String -Path $AuxPath -Pattern '\\bibdata' -Quiet)

    if ($NeedsBibtex) {
        & bibtex $BaseName
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        & pdflatex -interaction=nonstopmode -halt-on-error $Target
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        & pdflatex -interaction=nonstopmode -halt-on-error $Target
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    else {
        & pdflatex -interaction=nonstopmode -halt-on-error $Target
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        $LogPath = Join-Path $PaperDir "$BaseName.log"
        if ((Test-Path $LogPath) -and (Select-String -Path $LogPath -Pattern 'Rerun to get cross-references right|Label\(s\) may have changed' -Quiet)) {
            & pdflatex -interaction=nonstopmode -halt-on-error $Target
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }

    Write-Host "Successfully compiled Paper\$BaseName.pdf"
}
finally {
    Pop-Location
}
