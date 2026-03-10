"""
app.py — API REST FastAPI pour MedVision
- POST /analyze : accepte une image → retourne JSON + image annotée
- GET  /health  : vérifie la disponibilité de MedSAM et MedGemma
"""

import base64
import io
import json
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
import uvicorn

# Import des modules locaux
from medsam_segment import load_medsam, segment_image
from medgemma_report import generate_report, OLLAMA_URL, MEDGEMMA_MODEL
from medsam_segment import MEDSAM_CHECKPOINT

# ── Configuration ──────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Répertoire temporaire pour les uploads
TEMP_DIR = Path(tempfile.gettempdir()) / "medvision"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# État global de l'application (chargé au démarrage)
app_state: dict[str, Any] = {}


# ── Lifecycle FastAPI ─────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestion du cycle de vie de l'application.
    Charge MedSAM au démarrage pour éviter les délais à la première requête.
    """
    print("\n  🚀  Démarrage de MedVision API…")
    try:
        app_state["predictor"] = load_medsam()
        print("  ✅  MedSAM chargé et prêt.")
    except (FileNotFoundError, RuntimeError) as e:
        print(f"  ⚠️   MedSAM non disponible : {e}")
        app_state["predictor"] = None

    print("  🏥  API MedVision disponible sur http://localhost:8000\n")
    yield
    # Nettoyage à l'arrêt
    app_state.clear()
    print("\n  🛑  MedVision API arrêtée.")


# ── Application FastAPI ───────────────────────────────────────────────────────

app = FastAPI(
    title="MedVision — Analyse Radiologique",
    description=(
        "API d'analyse radiologique 100% locale combinant "
        "MedSAM (segmentation) et MedGemma (rapport). "
        "Aucune donnée ne quitte votre infrastructure."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Utilitaires ────────────────────────────────────────────────────────────────

def image_to_base64_str(image_bgr: np.ndarray) -> str:
    """Encode une image NumPy BGR en base64 JPEG pour la réponse JSON."""
    success, buffer = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise RuntimeError("Échec de l'encodage JPEG de l'image annotée.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def check_ollama_available() -> bool:
    """Vérifie qu'Ollama répond."""
    try:
        resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3.0)
        return resp.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False


def check_medgemma_available() -> bool:
    """Vérifie que MedGemma est chargé dans Ollama."""
    try:
        resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3.0)
        if resp.status_code != 200:
            return False
        models = resp.json().get("models", [])
        return any(MEDGEMMA_MODEL in m.get("name", "") for m in models)
    except Exception:
        return False


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    summary="Vérification de l'état du système",
    response_description="État de chaque composant",
)
async def health_check():
    """
    Vérifie la disponibilité de MedSAM et MedGemma.
    Retourne le statut de chaque composant et l'état global.
    """
    medsam_ready = app_state.get("predictor") is not None
    ollama_ready = check_ollama_available()
    medgemma_ready = check_medgemma_available() if ollama_ready else False

    all_ready = medsam_ready and medgemma_ready

    return JSONResponse(
        status_code=status.HTTP_200_OK if all_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "ready" if all_ready else "degraded",
            "components": {
                "medsam": {
                    "ready": medsam_ready,
                    "checkpoint": str(MEDSAM_CHECKPOINT),
                },
                "ollama": {
                    "ready": ollama_ready,
                    "url": OLLAMA_URL,
                },
                "medgemma": {
                    "ready": medgemma_ready,
                    "model": MEDGEMMA_MODEL,
                },
            },
            "timestamp": datetime.utcnow().isoformat() + "Z",
        },
    )


@app.post(
    "/analyze",
    summary="Analyse d'une image radiologique",
    response_description="Rapport structuré + image annotée en base64",
)
async def analyze_image(file: UploadFile = File(..., description="Image radio JPG ou PNG")):
    """
    Analyse une image radiologique via le pipeline MedSAM → MedGemma.

    **Pipeline :**
    1. Segmentation MedSAM → détection des zones suspectes
    2. Génération du rapport MedGemma → JSON structuré
    3. Retour du rapport + image annotée encodée en base64

    **Format de la réponse :**
    ```json
    {
      "rapport": { "impression": ..., "findings": [...], ... },
      "image_annotee_base64": "...",
      "medsam_zones": [ { "x": 10, "y": 20, "width": 50, "height": 60, "confidence": 0.87 } ],
      "timestamp": "20260309_212805"
    }
    ```
    """
    # ── Vérification des prérequis ─────────────────────────────────────────
    if app_state.get("predictor") is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MedSAM non disponible. Vérifiez que models/medsam_vit_b.pth existe.",
        )

    # ── Validation du type de fichier ─────────────────────────────────────
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Type de fichier non supporté : {file.content_type}. Utilisez JPG ou PNG.",
        )

    # ── Sauvegarde temporaire de l'image uploadée ─────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = ".jpg" if "jpeg" in (file.content_type or "") else ".png"
    temp_input = TEMP_DIR / f"upload_{timestamp}{suffix}"

    contents = await file.read()
    with open(temp_input, "wb") as f:
        f.write(contents)

    try:
        # ── ÉTAPE 1 : Segmentation MedSAM ─────────────────────────────────
        annotated_image, coordinates = segment_image(
            str(temp_input),
            predictor=app_state["predictor"],
        )

        # Sauvegarde de l'image annotée dans /outputs/
        annotated_path = OUTPUT_DIR / f"image_annotee_{timestamp}.jpg"
        cv2.imwrite(str(annotated_path), annotated_image)

        # ── ÉTAPE 2 : Génération rapport MedGemma ─────────────────────────
        rapport = generate_report(
            original_image_path=temp_input,
            annotated_image_path=annotated_path,
        )

        # Enrichissement du rapport
        rapport["medsam_zones"] = coordinates
        rapport["timestamp"] = timestamp

        # Sauvegarde du rapport JSON
        rapport_path = OUTPUT_DIR / f"rapport_{timestamp}.json"
        with open(rapport_path, "w", encoding="utf-8") as rp:
            json.dump(rapport, rp, indent=2, ensure_ascii=False)

        # Encodage de l'image annotée pour la réponse
        image_b64 = image_to_base64_str(annotated_image)

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "rapport": rapport,
                "image_annotee_base64": image_b64,
                "medsam_zones": coordinates,
                "timestamp": timestamp,
                "fichiers_sauvegardes": {
                    "rapport_json": str(rapport_path),
                    "image_annotee": str(annotated_path),
                },
            },
        )

    except ConnectionError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    finally:
        # Nettoyage du fichier temporaire d'entrée
        if temp_input.exists():
            temp_input.unlink()


# ── Démarrage ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,       # False pour la production locale
        log_level="info",
    )
