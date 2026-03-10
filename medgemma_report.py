"""
medgemma_report.py — Génération de rapport radiologique via MedGemma (Ollama local)
Envoie l'image originale + l'image annotée à MedGemma et parse la réponse JSON.
"""

import base64
import json
import re
import httpx
from pathlib import Path
from typing import Any

# ── Constantes ────────────────────────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434"
MEDGEMMA_MODEL = "dcarrascosa/medgemma-1.5-4b-it:Q8_0"

# Timeout généreux pour l'inférence locale (modèle 4B peut être lent sur CPU)
REQUEST_TIMEOUT = 300.0  # secondes

# ── Prompt système ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Tu es un radiologue expert.
Analyse ces 2 images et retourne UNIQUEMENT ce JSON :
{
  "impression": "résumé en 2 phrases",
  "findings": ["liste des observations"],
  "localisation": {"zone": "nom zone", "x": 0, "y": 0, "width": 0, "height": 0},
  "recommandations": ["liste des recommandations"],
  "urgence": "NORMAL | ATTENTION | URGENT",
  "confiance": 0.0
}"""

USER_PROMPT = (
    "Voici deux images radiologiques :\n"
    "1. L'image originale\n"
    "2. L'image avec les zones suspectes détectées par MedSAM (en rouge)\n\n"
    "Génère le rapport JSON demandé."
)


# ── Utilitaires ────────────────────────────────────────────────────────────────

def image_to_base64(image_path: str | Path) -> str:
    """Encode une image en base64 pour l'API Ollama multimodal."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {path}")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_json_from_text(text: str) -> dict[str, Any]:
    """
    Extrait le bloc JSON de la réponse du modèle.
    MedGemma peut parfois ajouter du texte autour du JSON.

    Args:
        text: Réponse brute du modèle

    Returns:
        Dictionnaire JSON parsé

    Raises:
        ValueError: Si aucun JSON valide n'est trouvé
    """
    # Tentative 1 : parse direct
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Tentative 2 : extraction par regex (bloc entre accolades)
    pattern = r"\{[\s\S]*\}"
    match = re.search(pattern, text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Tentative 3 : extraction entre balises markdown ```json ... ```
    md_pattern = r"```(?:json)?\s*([\s\S]*?)```"
    md_match = re.search(md_pattern, text)
    if md_match:
        try:
            return json.loads(md_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    raise ValueError(
        f"Impossible d'extraire un JSON valide de la réponse MedGemma.\n"
        f"Réponse reçue :\n{text[:500]}"
    )


def validate_report(report: dict[str, Any]) -> dict[str, Any]:
    """
    Valide et complète le rapport JSON avec des valeurs par défaut si nécessaire.

    Args:
        report: Dictionnaire extrait de la réponse

    Returns:
        Rapport validé et normalisé
    """
    defaults: dict[str, Any] = {
        "impression": "Rapport non disponible.",
        "findings": [],
        "localisation": {"zone": "non précisée", "x": 0, "y": 0, "width": 0, "height": 0},
        "recommandations": [],
        "urgence": "NORMAL",
        "confiance": 0.0,
    }

    # Fusion avec les valeurs par défaut pour les clés manquantes
    for key, default_val in defaults.items():
        if key not in report:
            report[key] = default_val

    # Normalisation du champ urgence
    urgence = str(report.get("urgence", "NORMAL")).upper()
    if urgence not in ("NORMAL", "ATTENTION", "URGENT"):
        urgence = "NORMAL"
    report["urgence"] = urgence

    # Clamp de la confiance entre 0 et 1
    try:
        report["confiance"] = max(0.0, min(1.0, float(report["confiance"])))
    except (ValueError, TypeError):
        report["confiance"] = 0.0

    return report


# ── Appel principal ────────────────────────────────────────────────────────────

def generate_report(
    original_image_path: str | Path,
    annotated_image_path: str | Path,
) -> dict[str, Any]:
    """
    Génère un rapport radiologique structuré via MedGemma (Ollama local).

    Args:
        original_image_path: Chemin vers l'image radio originale
        annotated_image_path: Chemin vers l'image annotée par MedSAM (zones en rouge)

    Returns:
        Dictionnaire structuré du rapport radiologique :
        {
            impression, findings, localisation,
            recommandations, urgence, confiance
        }
    """
    print("  🧠  Encodage des images en base64…")
    img_original_b64 = image_to_base64(original_image_path)
    img_annotated_b64 = image_to_base64(annotated_image_path)

    # Construction du payload Ollama (API /api/chat avec images)
    payload = {
        "model": MEDGEMMA_MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": USER_PROMPT,
                # Les images sont passées en base64 dans la liste "images"
                "images": [img_original_b64, img_annotated_b64],
            },
        ],
        "options": {
            "temperature": 0.1,      # Réponse déterministe pour un JSON fiable
            "top_p": 0.9,
            "num_predict": 512,      # Suffisant pour le JSON structuré
        },
    }

    print(f"  🚀  Envoi à MedGemma ({MEDGEMMA_MODEL})…")
    print(f"       URL : {OLLAMA_URL}/api/chat")

    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
            response = client.post(
                f"{OLLAMA_URL}/api/chat",
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
    except httpx.ConnectError:
        raise ConnectionError(
            f"Impossible de joindre Ollama sur {OLLAMA_URL}.\n"
            "Vérifiez qu'Ollama est démarré : ollama serve"
        )
    except httpx.HTTPStatusError as e:
        raise RuntimeError(
            f"Erreur HTTP {e.response.status_code} d'Ollama : {e.response.text}"
        )

    # Extraction du texte généré
    response_data = response.json()
    raw_text = response_data["message"]["content"]
    print("  ✅  Réponse MedGemma reçue. Extraction du JSON…")

    # Parsing et validation du rapport
    report = extract_json_from_text(raw_text)
    report = validate_report(report)

    return report


# ── Entrée standalone ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage : python medgemma_report.py <image_originale> <image_annotee>")
        sys.exit(1)

    rapport = generate_report(sys.argv[1], sys.argv[2])
    print("\n📋  Rapport radiologique :")
    print(json.dumps(rapport, indent=2, ensure_ascii=False))
