[CmdletBinding()]
param(
    [string]$Fichier,
    [string]$Retirer,
    [string]$Question,
    [switch]$Remplacer,
    [switch]$Versionner
)

$ErrorActionPreference = "Stop"
$Racine = $PSScriptRoot
$Corpus = Join-Path $Racine "data\corpus"

function Ecrire-Titre([string]$Texte) {
    Write-Host "`n=== $Texte ===" -ForegroundColor Cyan
}

function Invoke-Python([string[]]$Arguments) {
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "python $($Arguments -join ' ') a echoue (code $LASTEXITCODE)."
    }
}

function Restaurer-Document([string]$Chemin, [byte[]]$Sauvegarde, [bool]$Existait) {
    if ($Existait) {
        [IO.File]::WriteAllBytes($Chemin, $Sauvegarde)
    } elseif (Test-Path $Chemin) {
        Remove-Item -LiteralPath $Chemin
    }
    Invoke-Python @("-m", "rag.ingest", "--vider")
}

if (-not (Test-Path (Join-Path $Racine "rag\ingest.py")) -or -not (Test-Path $Corpus)) {
    throw "Lancer ce script depuis le depot : rag et data\corpus sont requis."
}
if ([bool]$Fichier -eq [bool]$Retirer) {
    throw "Choisir -Fichier ou -Retirer, mais pas les deux."
}
if ($Remplacer -and -not $Fichier) {
    throw "-Remplacer ne s'utilise qu'avec -Fichier."
}

Set-Location $Racine
if (-not $env:VIRTUAL_ENV) {
    $Activation = Join-Path $Racine ".venv\Scripts\Activate.ps1"
    if (-not (Test-Path $Activation)) {
        throw "Environnement .venv introuvable. Activez un environnement Python avant de continuer."
    }
    . $Activation
}

$Nom = $null
$CheminCible = $null
$ExistaitAvant = $false
$Sauvegarde = $null

if ($Fichier) {
    Ecrire-Titre "Verifier le document"
    if (-not (Test-Path -LiteralPath $Fichier -PathType Leaf)) {
        throw "Fichier introuvable : $Fichier"
    }
    $Source = (Resolve-Path -LiteralPath $Fichier).Path
    $Nom = [IO.Path]::GetFileName($Source)
    if ([IO.Path]::GetExtension($Nom) -ine ".md") {
        throw "Le corpus accepte uniquement les fichiers Markdown (.md)."
    }

    $Texte = [IO.File]::ReadAllText($Source, [Text.Encoding]::UTF8)
    if ($Texte -notmatch "(?m)^#{1,3} ") {
        Write-Warning "Aucun titre Markdown : les citations risquent d'etre moins precises."
    }
    if ($Nom -notmatch "TP\d+") {
        Write-Warning "Le nom ne contient pas de numero de TP ; le filtre TP ne le trouvera pas."
    }
    if ($Texte.Contains("<!--")) {
        Write-Warning "Le document contient des commentaires HTML ; verifiez qu'ils ne cachent pas d'instructions."
    }

    $CheminCible = Join-Path $Corpus $Nom
    $ExistaitAvant = Test-Path -LiteralPath $CheminCible
    if ($ExistaitAvant -and -not $Remplacer) {
        throw "$Nom existe deja. Relancez avec -Remplacer pour le mettre a jour."
    }
    if ($ExistaitAvant) {
        $Sauvegarde = [IO.File]::ReadAllBytes($CheminCible)
    }

    Ecrire-Titre "Copier et indexer"
    try {
        Copy-Item -LiteralPath $Source -Destination $CheminCible -Force
        if ($Remplacer) {
            Invoke-Python @("-m", "rag.ingest", "--vider")
        } else {
            Invoke-Python @("-m", "rag.ingest")
        }
    } catch {
        $ErreurInitiale = $_
        try {
            Restaurer-Document $CheminCible $Sauvegarde $ExistaitAvant
        } catch {
            throw "L'ingestion a echoue ($ErreurInitiale) et la restauration de l'index a aussi echoue : $_"
        }
        throw "Ingestion annulee ; le document et l'index ont ete restaures. $ErreurInitiale"
    }
} else {
    Ecrire-Titre "Retirer le document"
    $Nom = [IO.Path]::GetFileName($Retirer)
    if ([IO.Path]::GetExtension($Nom) -ine ".md") {
        throw "Seuls les fichiers Markdown (.md) peuvent etre retires du corpus."
    }
    $CheminCible = Join-Path $Corpus $Nom
    if (-not (Test-Path -LiteralPath $CheminCible -PathType Leaf)) {
        $Presents = (Get-ChildItem -LiteralPath $Corpus -File | ForEach-Object Name) -join ", "
        throw "Document introuvable dans data\corpus : $Nom. Documents presents : $Presents"
    }
    $Sauvegarde = [IO.File]::ReadAllBytes($CheminCible)
    try {
        Remove-Item -LiteralPath $CheminCible
        Invoke-Python @("-m", "rag.ingest", "--vider")
    } catch {
        $ErreurInitiale = $_
        try {
            Restaurer-Document $CheminCible $Sauvegarde $true
        } catch {
            throw "Le retrait a echoue ($ErreurInitiale) et la restauration de l'index a aussi echoue : $_"
        }
        throw "Retrait annule ; le document et l'index ont ete restaures. $ErreurInitiale"
    }
}

Ecrire-Titre "API et corpus"
Write-Host "Document traite : $Nom"
Write-Host "L'index local est a jour. Redemarrez l'API si elle etait deja lancee."

if ($Question) {
    Read-Host "Redemarrez l'API dans son terminal, puis appuyez sur Entree pour tester la question" | Out-Null
    Invoke-Python @("scripts\t5_recherche.py", $Question)
    if (Get-Command Ask-Rag -ErrorAction SilentlyContinue) {
        Ask-Rag $Question
    } else {
        Write-Host "Pour tester la reponse generee, chargez . .\outils_tp7.ps1 puis lancez Ask-Rag."
    }
}

Ecrire-Titre "Verification du seuil"
$Sortie = & python -m rag.eval --recherche
if ($LASTEXITCODE -ne 0) {
    throw "L'evaluation de recherche a echoue (code $LASTEXITCODE)."
}
$Sortie | Select-String "^(rappel@k|score_top_min_in|score_top_max_out)" |
    ForEach-Object { Write-Host $_.Line }

$FichierEnv = Join-Path $Racine ".env"
$MinMatch = ($Sortie | Select-String "score_top_min_in\s+([\d.]+)" | Select-Object -First 1)
$SeuilMatch = if (Test-Path $FichierEnv) {
    Select-String -Path $FichierEnv -Pattern "^RAG_SEUIL=([\d.]+)" | Select-Object -First 1
}
if ($MinMatch -and $SeuilMatch) {
    $Culture = [Globalization.CultureInfo]::InvariantCulture
    $MinIn = [double]::Parse($MinMatch.Matches[0].Groups[1].Value, $Culture)
    $Seuil = [double]::Parse($SeuilMatch.Matches[0].Groups[1].Value, $Culture)
    if ($Seuil -ge $MinIn) {
        $Nouveau = ([math]::Round($MinIn - 0.02, 2)).ToString("0.00", $Culture)
        $Reponse = Read-Host "RAG_SEUIL ($Seuil) doit etre sous $MinIn. Le remplacer par $Nouveau ? (o/n)"
        if ($Reponse -eq "o") {
            $ContenuEnv = [IO.File]::ReadAllText($FichierEnv)
            $ContenuEnv = [regex]::Replace(
                $ContenuEnv,
                "(?m)^RAG_SEUIL=[^\r\n]*",
                "RAG_SEUIL=$Nouveau"
            )
            [IO.File]::WriteAllText(
                $FichierEnv,
                $ContenuEnv,
                [Text.UTF8Encoding]::new($false)
            )
            Write-Host "RAG_SEUIL mis a jour. Redemarrez l'API pour appliquer le changement."
        }
    } else {
        Write-Host "RAG_SEUIL ($Seuil) est sous score_top_min_in ($MinIn)."
    }
} else {
    Write-Warning "Impossible de comparer RAG_SEUIL et score_top_min_in."
}

if ($Versionner) {
    $ModificationsPreexistantes = & git -C $Racine diff --cached --name-only
    if ($LASTEXITCODE -ne 0) {
        throw "Impossible d'inspecter l'index Git."
    }
    if ($ModificationsPreexistantes) {
        throw "L'index Git contient deja des changements ; videz-le avant d'utiliser -Versionner."
    }
    $CheminRelatif = "data/corpus/$Nom"
    & git -C $Racine add -A -- $CheminRelatif
    if ($LASTEXITCODE -ne 0) {
        throw "git add a echoue."
    }
    & git -C $Racine commit -m "Corpus: ajout ou retrait de $Nom"
    if ($LASTEXITCODE -ne 0) {
        throw "git commit a echoue."
    }
    Write-Host "N'oubliez pas git push. L'index et .env ne sont pas versionnes."
}

Ecrire-Titre "Termine"
