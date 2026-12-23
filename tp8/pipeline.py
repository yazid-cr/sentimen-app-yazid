"""TP 8 : pipeline sentiment-app décrit avec Kubeflow Pipelines."""
from pathlib import Path
from typing import List

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

IMAGE = "tp8-kfp"
NGRAM_VALUES = [1, 2, 3, 4]


@dsl.component(base_image=IMAGE)
def preparer(source: str, train: Output[Dataset], test: Output[Dataset]):
    """Nettoie les avis, retire les doublons, découpe train et test."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(source).dropna(subset=["text", "label"])
    df["text"] = df["text"].str.split().str.join(" ")
    df = df[df["text"] != ""].drop_duplicates(subset=["text"])
    a, b = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["label"]
    )
    a.to_csv(train.path, index=False)
    b.to_csv(test.path, index=False)
    print(f"train : {len(a)} avis, test : {len(b)} avis")


@dsl.component(base_image=IMAGE)
def entrainer(
    ngram_max: int,
    train: Input[Dataset],
    test: Input[Dataset],
    modele: Output[Model],
    metriques: Output[Metrics],
) -> float:
    """Entraîne TF-IDF et la régression logistique, puis renvoie le F1 macro."""
    import json

    import joblib
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline

    if ngram_max < 1:
        raise ValueError("ngram_max doit être supérieur ou égal à 1")
    a, b = pd.read_csv(train.path), pd.read_csv(test.path)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, ngram_max), min_df=2),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    model.fit(a["text"], a["label"])
    f1 = float(f1_score(b["label"], model.predict(b["text"]), average="macro"))
    joblib.dump(model, modele.path)
    metriques.log_metric("f1_macro", f1)
    with open(metriques.path, "w", encoding="utf-8") as metrics_file:
        json.dump({"f1_macro": f1}, metrics_file)
    print(f"ngram_max = {ngram_max} : F1 macro = {f1:.4f}")
    return f1


@dsl.component(base_image=IMAGE)
def choisir(
    scores: List[float],
    modeles: Input[List[Model]],
    meilleur: Output[Model],
) -> float:
    """Garde le modèle dont le F1 macro est le plus élevé."""
    import shutil

    if not scores or len(scores) != len(modeles):
        raise ValueError("Les scores et les modèles doivent être présents et alignés")
    meilleur_f1 = max(scores)
    shutil.copy(modeles[scores.index(meilleur_f1)].path, meilleur.path)
    print(f"Meilleur F1 : {meilleur_f1:.4f}")
    return meilleur_f1


@dsl.component(base_image=IMAGE)
def promouvoir(candidat: Input[Model], f1: float, champion: Output[Model]):
    """Copie le modèle retenu dans l'artefact champion."""
    import shutil

    shutil.copy(candidat.path, champion.path)
    print(f"Modèle promu (F1 = {f1:.4f})")


@dsl.component(base_image=IMAGE)
def signaler_refus(f1: float, seuil: float):
    """Signale explicitement qu'aucun modèle n'atteint le seuil."""
    print(f"Refus : F1 = {f1:.4f}, sous le seuil {seuil:.2f}")


@dsl.pipeline(name="sentiment-app")
def pipeline_sentiment(
    source: str = "/app/data/demo_reviews.csv",
    seuil: float = 0.80,
):
    donnees = preparer(source=source)
    with dsl.ParallelFor(NGRAM_VALUES) as ngram_max:
        essai = entrainer(
            ngram_max=ngram_max,
            train=donnees.outputs["train"],
            test=donnees.outputs["test"],
        )
    choix = choisir(
        scores=dsl.Collected(essai.outputs["Output"]),
        modeles=dsl.Collected(essai.outputs["modele"]),
    )
    with dsl.If(choix.outputs["Output"] >= seuil):
        promouvoir(
            candidat=choix.outputs["meilleur"],
            f1=choix.outputs["Output"],
        )
    with dsl.Else():
        signaler_refus(f1=choix.outputs["Output"], seuil=seuil)


if __name__ == "__main__":
    pipeline_path = Path(__file__).with_name("pipeline.yaml")
    compiler.Compiler().compile(
        pipeline_func=pipeline_sentiment,
        package_path=str(pipeline_path),
    )
    print(f"pipeline.yaml écrit : {pipeline_path}")
