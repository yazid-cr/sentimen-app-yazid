"""Exécute le pipeline localement sans cluster et filtre la sortie utile."""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import TextIO

ROOT = Path(__file__).resolve().parent
DISPLAY = re.compile(
    r"avis, test|ngram_max\s*=|Meilleur F1|Modèle promu|Refus\s*:|"
    r"finished with|Skipping|Durée|Error|Traceback|SUCCESS",
    re.IGNORECASE,
)


class Filtre:
    """Journalise tout et n'affiche que les lignes utiles."""

    def __init__(self, screen: TextIO, journal: TextIO):
        self.screen = screen
        self.journal = journal
        self.pending = ""

    def write(self, text: str) -> int:
        self.journal.write(text)
        lines = (self.pending + text).split("\n")
        self.pending = lines.pop()
        for line in lines:
            if DISPLAY.search(line):
                self.screen.write(line.strip() + "\n")
        return len(text)

    def flush(self) -> None:
        if self.pending and DISPLAY.search(self.pending):
            self.screen.write(self.pending.strip() + "\n")
        self.pending = ""
        self.screen.flush()
        self.journal.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seuil", nargs="?", type=float, default=0.80)
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seuil <= 1:
        parser.error("seuil doit être compris entre 0 et 1")

    original_stdout, original_stderr = sys.stdout, sys.stderr
    journal_path = ROOT / "journal.txt"
    output_dir = ROOT / "local_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        with journal_path.open("w", encoding="utf-8") as journal:
            sys.stdout = Filtre(original_stdout, journal)
            sys.stderr = Filtre(original_stderr, journal)
            from kfp import local

            from pipeline import pipeline_sentiment

            local.init(
                runner=local.SubprocessRunner(use_venv=False),
                enable_caching=args.cache,
                pipeline_root=str(output_dir),
            )
            pipeline_sentiment(seuil=args.seuil)
            elapsed = time.perf_counter() - started
            print(
                f"Durée : {elapsed:.1f} s "
                f"(seuil {args.seuil:.2f}, cache "
                f"{'actif' if args.cache else 'inactif'})"
            )
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr


if __name__ == "__main__":
    main()
