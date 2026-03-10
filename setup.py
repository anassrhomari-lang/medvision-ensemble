"""
setup.py — Vérification des composants du système MedVision
Vérifie : Ollama, MedGemma et le modèle MedSAM
"""

import os
import sys
import httpx
import asyncio
from pathlib import Path

# Constantes de configuration
OLLAMA_URL = "http://localhost:11434"
MEDGEMMA_MODEL = "dcarrascosa/medgemma-1.5-4b-it"
MEDSAM_WEIGHTS = Path("models/medsam_vit_b.pth")


def check_ollama() -> bool:
    """Vérifie qu'Ollama tourne sur localhost:11434."""
    try:
        response = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        return response.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False


def check_medgemma() -> bool:
    """Vérifie que le modèle MedGemma est disponible dans Ollama."""
    try:
        response = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        if response.status_code != 200:
            return False
        models = response.json().get("models", [])
        # Recherche du modèle par nom (partiel ou exact)
        return any(MEDGEMMA_MODEL in m.get("name", "") for m in models)
    except (httpx.ConnectError, httpx.TimeoutException, KeyError):
        return False


def check_medsam_weights() -> bool:
    """Vérifie que le fichier de poids MedSAM existe."""
    return MEDSAM_WEIGHTS.exists() and MEDSAM_WEIGHTS.stat().st_size > 0


def print_status(label: str, ok: bool) -> None:
    """Affiche le statut d'un composant avec icône."""
    icon = "✅" if ok else "❌"
    status = "OK" if ok else "MANQUANT"
    print(f"  {icon}  {label:<35} [{status}]")


def run_checks() -> bool:
    """Lance toutes les vérifications et retourne True si tout est prêt."""
    print("\n" + "=" * 55)
    print("   🏥  MedVision — Vérification des composants")
    print("=" * 55)

    # ── 1. Ollama ──────────────────────────────────────────
    ollama_ok = check_ollama()
    print_status(f"Ollama (localhost:11434)", ollama_ok)

    # ── 2. MedGemma ───────────────────────────────────────
    medgemma_ok = check_medgemma() if ollama_ok else False
    print_status(f"MedGemma ({MEDGEMMA_MODEL})", medgemma_ok)

    # ── 3. Poids MedSAM ───────────────────────────────────
    medsam_ok = check_medsam_weights()
    print_status(f"MedSAM ({MEDSAM_WEIGHTS})", medsam_ok)

    # ── Résultat global ───────────────────────────────────
    print("=" * 55)
    all_ok = ollama_ok and medgemma_ok and medsam_ok

    if all_ok:
        print("  ✅  Tous les composants sont prêts. Bonne analyse !")
    else:
        print("  ❌  Des composants sont manquants. Voir les erreurs ci-dessus.")
        if not ollama_ok:
            print("\n  💡 Démarrez Ollama : ollama serve")
        if not medgemma_ok and ollama_ok:
            print(f"\n  💡 Téléchargez le modèle : ollama pull {MEDGEMMA_MODEL}")
        if not medsam_ok:
            print(f"\n  💡 Placez medsam_vit_b.pth dans : {MEDSAM_WEIGHTS.parent}/")
    print("=" * 55 + "\n")

    return all_ok


if __name__ == "__main__":
    ok = run_checks()
    sys.exit(0 if ok else 1)
