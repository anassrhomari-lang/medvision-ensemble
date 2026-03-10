"""
pipeline.py — Pipeline complet MedSAM → MedGemma
Lance la segmentation, génère le rapport et sauvegarde les résultats dans /outputs/.
"""

import cv2
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# Import des modules locaux
from medsam_segment import load_medsam, segment_image
from medgemma_report import generate_report

# ── Constantes ─────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("outputs")


def ensure_output_dir() -> Path:
    """Crée le répertoire de sortie s'il n'existe pas."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def save_annotated_image(image, timestamp: str) -> Path:
    """
    Sauvegarde l'image annotée avec un horodatage.

    Args:
        image: Image BGR (numpy array)
        timestamp: Chaîne de l'horodatage format YYYYMMDD_HHMMSS

    Returns:
        Chemin de l'image sauvegardée
    """
    output_path = OUTPUT_DIR / f"image_annotee_{timestamp}.jpg"
    cv2.imwrite(str(output_path), image)
    return output_path


def save_report(report: dict, timestamp: str) -> Path:
    """
    Sauvegarde le rapport JSON avec un horodatage.

    Args:
        report: Dictionnaire du rapport radiologique
        timestamp: Chaîne de l'horodatage format YYYYMMDD_HHMMSS

    Returns:
        Chemin du fichier JSON sauvegardé
    """
    output_path = OUTPUT_DIR / f"rapport_{timestamp}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return output_path


def run_pipeline(image_path: str) -> dict:
    """
    Lance le pipeline complet d'analyse radiologique.

    Étapes :
    1. Segmentation MedSAM → image annotée + coordonnées
    2. Génération rapport MedGemma → JSON structuré
    3. Sauvegarde dans /outputs/

    Args:
        image_path: Chemin vers l'image radio à analyser (JPG/PNG)

    Returns:
        Dictionnaire contenant le rapport et les métadonnées de sortie
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    # Prépare le répertoire de sortie et l'horodatage
    ensure_output_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "=" * 55)
    print("  🏥  MedVision — Pipeline d'analyse radiologique")
    print("=" * 55)
    print(f"  📁  Image d'entrée : {image_path}")
    print(f"  🕐  Horodatage     : {timestamp}\n")

    # ── ÉTAPE 1 : Segmentation MedSAM ─────────────────────────────────────────
    print("── ÉTAPE 1 : Segmentation MedSAM ─────────────────────")
    predictor = load_medsam()
    annotated_image, coordinates = segment_image(str(image_path), predictor)
    print("  ✅  MedSAM terminé\n")

    # Sauvegarde temporaire de l'image annotée pour MedGemma
    annotated_path = save_annotated_image(annotated_image, timestamp)

    # ── ÉTAPE 2 : Génération rapport MedGemma ─────────────────────────────────
    print("── ÉTAPE 2 : Génération rapport MedGemma ─────────────")
    report = generate_report(
        original_image_path=image_path,
        annotated_image_path=annotated_path,
    )
    print("  ✅  MedGemma terminé\n")

    # Enrichissement du rapport avec les métadonnées MedSAM
    report["medsam_zones"] = coordinates
    report["image_originale"] = str(image_path)
    report["image_annotee"] = str(annotated_path)
    report["timestamp"] = timestamp

    # ── ÉTAPE 3 : Sauvegarde ──────────────────────────────────────────────────
    print("── ÉTAPE 3 : Sauvegarde des résultats ────────────────")
    rapport_path = save_report(report, timestamp)
    print(f"  💾  Rapport JSON    : {rapport_path}")
    print(f"  🖼️   Image annotée  : {annotated_path}")
    print("  ✅  Rapport sauvegardé\n")

    # ── Résumé terminal ───────────────────────────────────────────────────────
    print("=" * 55)
    print(f"  🚨  Urgence   : {report.get('urgence', 'NORMAL')}")
    print(f"  🎯  Confiance : {report.get('confiance', 0.0):.0%}")
    print(f"  📍  Zones     : {len(coordinates)} zone(s) détectée(s)")
    print("=" * 55 + "\n")

    return {
        "rapport": report,
        "rapport_path": str(rapport_path),
        "image_annotee_path": str(annotated_path),
        "timestamp": timestamp,
    }


# ── Entrée standalone ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python pipeline.py <chemin_image>")
        print("Exemple : python pipeline.py radio_thorax.jpg")
        sys.exit(1)

    results = run_pipeline(sys.argv[1])
    print("\n📋  Rapport final :")
    print(json.dumps(results["rapport"], indent=2, ensure_ascii=False))
