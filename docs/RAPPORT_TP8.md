# Rapport du TP 8 : pipeline Kubeflow

**Binôme :** Yazid HABBACHI et Mustapha LEKRARI

**Date :** 23 décembre 2026

**Environnement :** Docker Desktop 29.8.1, conteneur Python 3.12, KFP 2.18.3

## T0 : environnement

L'image `tp8-kfp` a été construite avec le `Dockerfile` du kit. Elle contient
KFP 2.18.3, pandas 3.1.2, scikit-learn 1.10.0 et joblib 1.6.0. Les données,
le pipeline compilé, le journal et les sorties locales restent montés ou
stockés dans `tp8/`, et ne sont pas copiés dans l'image.

Le fichier `tp8/data/demo_reviews.csv` est celui du kit étudiant. Il contient
290 avis et ses colonnes sont `text` et `label`. Le jeu local DVC du projet
n'a pas ce même schéma : le kit TP8 doit donc être exécuté avec son propre CSV.

## T1 : pipeline au seuil 0,80

Avec les trois essais initiaux (`ngram_max` 1, 2 et 3), le pipeline a produit :

```text
train : 217 avis, test : 73 avis
ngram_max = 1 : F1 macro = 0.8445
ngram_max = 2 : F1 macro = 0.8368
ngram_max = 3 : F1 macro = 0.7693
Meilleur F1 : 0.8445
Modèle promu (F1 = 0.8445)
```

Le résultat correspond aux valeurs de référence du TP. L'artefact du modèle
retenu est écrit sous `tp8/local_outputs/`, dans la tâche `promouvoir`.

## T2 : graphe du pipeline

La compilation finale de `tp8/pipeline.py` produit cinq images de composants
et deux conditions (la promotion et son alternative). Le graphe est :

```mermaid
flowchart TD
    P[preparer] --> L{ParallelFor : ngram_max}
    L --> T1[entrainer : 1]
    L --> T2[entrainer : 2]
    L --> T3[entrainer : 3]
    L --> T4[entrainer : 4]
    T1 --> C[choisir le meilleur F1]
    T2 --> C
    T3 --> C
    T4 --> C
    C --> D{F1 >= seuil ?}
    D -- oui --> M[promouvoir]
    D -- non --> R[signaler_refus]
```

La liste finale compilée est `[1, 2, 3, 4]`. La préparation précède les essais,
les quatre essais précèdent la sélection, puis une seule des deux branches est
exécutée.

## T3 : refus au seuil 0,85

Le meilleur score reste 0.8445. Le pipeline termine en `SUCCESS`, mais exécute
`signaler_refus` et n'exécute pas la promotion :

```text
Refus : F1 = 0.8445, sous le seuil 0.85
Pipeline 'sentiment-app' finished with status SUCCESS
```

Le statut `SUCCESS` indique que l'exécution technique s'est terminée sans
erreur ; il ne signifie pas que le modèle satisfait le seuil. Le signal de
refus évite de confondre ces deux résultats. Un éventuel artefact champion
restant dans `local_outputs` peut provenir d'une exécution précédente qui,
elle, avait atteint le seuil.

## T4 : mesures du cache

Mesures relevées dans le conteneur, avec `--cache` :

| Lancement | Étapes exécutées | Durée observée |
|---|---|---:|
| Liste `[1, 2, 3]`, cache froid | Préparation, trois entraînements, sélection, promotion | 13,5 s |
| Même liste, paramètres inchangés | Aucune tâche recalculée | 0,8 s |
| Liste étendue à `[1, 2, 3, 4]` | Essai 4, sélection et promotion ; préparation et essais 1 à 3 repris du cache | 6,1 s |

Les durées varient avec la machine. Le quatrième essai donne un F1 macro de
0.7564 et ne change pas le modèle retenu.

## T5 : branche de refus

Le composant ajouté rend le refus visible sans faire échouer le pipeline :

```python
@dsl.component(base_image=IMAGE)
def signaler_refus(f1: float, seuil: float):
    print(f"Refus : F1 = {f1:.4f}, sous le seuil {seuil:.2f}")
```

Il est appelé dans `dsl.Else()` juste après `dsl.If()`. Les deux cas ont été
exécutés : seuil 0,85, refus à 0.8445 ; seuil 0,80, promotion à 0.8445. Ils ne
s'affichent pas ensemble.

## Réponses de discussion

Le guide fourni renvoie aux cinq questions d'un artefact externe, dont le texte
n'est pas inclus dans les deux ZIP et n'a pas pu être récupéré. Les réponses
suivantes couvrent les notions centrales du TP ; leurs intitulés sont à
rapprocher des questions exactes avant le rendu final.

1. **Pourquoi `ParallelFor` ?** Les essais ne dépendent que du même découpage
   train/test et de leur valeur `ngram_max`. Ils peuvent donc être exécutés
   indépendamment, puis comparés par `choisir`.
2. **Pourquoi le F1 macro ?** Il calcule le F1 de chaque classe puis en fait la
   moyenne, ce qui évite qu'une classe plus fréquente domine seule l'évaluation.
   Le découpage stratifié conserve la répartition des classes dans train et test.
3. **Pourquoi une condition de promotion ?** Un bon score ne suffit pas à
   promouvoir automatiquement le modèle : le seuil 0,80 exprime le critère
   d'acceptation. La branche alternative rend le refus explicite.
4. **À quoi sert le cache ?** Une tâche inchangée peut réutiliser sa sortie.
   Ajouter l'essai 4 ne demande alors de recalculer que cet essai et les tâches
   qui dépendent de la liste complète des scores.
5. **Pourquoi des artefacts KFP typés ?** `Dataset`, `Model` et `Metrics`
   déclarent les fichiers échangés entre composants. Le composant de promotion
   ne reçoit que le modèle sélectionné et produit l'artefact champion.

## Reproduction

Depuis la racine du dépôt, dans PowerShell :

```powershell
Set-Location tp8
docker build -t tp8-kfp .
docker run --rm -v "${PWD}:/app" tp8-kfp python lancer.py
docker run --rm -v "${PWD}:/app" tp8-kfp python lancer.py 0.85
docker run --rm -v "${PWD}:/app" tp8-kfp python pipeline.py
```

Le cache se mesure avec deux lancements identiques de `python lancer.py --cache`.
Les résultats complets des exécutions sont écrits dans `tp8/journal.txt`.
