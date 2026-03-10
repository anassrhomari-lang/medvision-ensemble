"""
medsam_segment.py — Segmentation d'images radiologiques avec MedSAM
Charge le modèle ViT-B depuis models/medsam_vit_b.pth et retourne
l'image annotée + les coordonnées des zones suspectes.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from dataclasses import dataclass, asdict
from typing import List, Tuple

# ── Import MedSAM / Segment Anything ──────────────────────────────────────────
# MedSAM est basé sur SAM (Segment Anything Model) de Meta.
# Référentiel officiel : https://github.com/bowang-lab/MedSAM
try:
    from segment_anything import sam_model_registry, SamPredictor
except ImportError:
    raise ImportError(
        "Le package 'segment-anything' est requis. "
        "Installez-le avec : pip install git+https://github.com/facebookresearch/segment-anything.git"
    )

# ── Constantes ────────────────────────────────────────────────────────────────
MEDSAM_CHECKPOINT = Path("models/medsam_vit_b.pth")
MODEL_TYPE = "vit_b"
IMAGE_SIZE = 1024  # Taille d'entrée standard de MedSAM
DEVICE = "cpu"  # Forcé sur CPU — pas de GPU disponible

# Seuil de confiance minimal pour inclure une zone suspecte
CONFIDENCE_THRESHOLD = 0.5


@dataclass
class BoundingBox:
    """Boîte englobante d'une zone suspecte détectée."""
    x: int
    y: int
    width: int
    height: int
    confidence: float


def load_medsam(checkpoint: Path = MEDSAM_CHECKPOINT) -> SamPredictor:
    """
    Charge le modèle MedSAM depuis le fichier de poids.

    Args:
        checkpoint: Chemin vers medsam_vit_b.pth

    Returns:
        SamPredictor initialisé et prêt à l'emploi
    """
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Poids MedSAM introuvables : {checkpoint}\n"
            "Téléchargez-les depuis : https://drive.google.com/file/d/1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_/view"
        )

    print(f"  📦  Chargement MedSAM sur CPU…")

    # Patch torch.load pour forcer map_location='cpu'.
    # sam_model_registry appelle torch.load() en interne sans map_location,
    # ce qui échoue si le checkpoint a été sauvegardé sur GPU.
    _original_torch_load = torch.load

    def _cpu_load(*args, **kwargs):
        kwargs.setdefault("map_location", torch.device("cpu"))
        return _original_torch_load(*args, **kwargs)

    torch.load = _cpu_load
    try:
        sam = sam_model_registry[MODEL_TYPE](checkpoint=str(checkpoint))
    finally:
        torch.load = _original_torch_load  # Restauration du torch.load original

    sam.to(device=torch.device("cpu"))
    sam.eval()

    predictor = SamPredictor(sam)
    print("  ✅  MedSAM chargé avec succès sur CPU.")
    return predictor


def preprocess_image(image_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prétraite l'image radiologique pour MedSAM.

    Args:
        image_path: Chemin vers l'image JPG ou PNG

    Returns:
        (image_rgb, image_original) en tableau NumPy
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")

    image_original = img.copy()
    # MedSAM travaille en RGB
    image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return image_rgb, image_original


def generate_grid_prompts(h: int, w: int, grid_size: int = 4) -> np.ndarray:
    """
    Génère une grille de points-indices pour l'inférence sans prompt manuel.
    MedSAM peut fonctionner avec une grille de points couvrant l'image entière.

    Args:
        h, w: Dimensions de l'image
        grid_size: Nombre de divisions par axe

    Returns:
        Tableau de points (N, 2) en coordonnées pixel
    """
    xs = np.linspace(w * 0.1, w * 0.9, grid_size, dtype=int)
    ys = np.linspace(h * 0.1, h * 0.9, grid_size, dtype=int)
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return points


def masks_to_bboxes(masks: np.ndarray, scores: np.ndarray) -> List[BoundingBox]:
    """
    Convertit les masques binaires en boîtes englobantes filtrées.

    Args:
        masks: Tableau (N, H, W) de masques booléens
        scores: Tableau (N,) de scores de confiance

    Returns:
        Liste de BoundingBox triées par confiance décroissante
    """
    bboxes: List[BoundingBox] = []

    for mask, score in zip(masks, scores):
        if float(score) < CONFIDENCE_THRESHOLD:
            continue

        # Calcul de la boîte englobante via les coordonnées non-nulles
        ys, xs = np.where(mask)
        if len(xs) == 0 or len(ys) == 0:
            continue

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        bboxes.append(BoundingBox(
            x=x_min,
            y=y_min,
            width=x_max - x_min,
            height=y_max - y_min,
            confidence=round(float(score), 4),
        ))

    # Tri par confiance décroissante
    bboxes.sort(key=lambda b: b.confidence, reverse=True)
    return bboxes


def draw_annotations(image: np.ndarray, bboxes: List[BoundingBox]) -> np.ndarray:
    """
    Dessine les zones suspectes en rouge sur l'image originale.

    Args:
        image: Image BGR (copie de l'originale)
        bboxes: Liste des boîtes englobantes

    Returns:
        Image annotée avec rectangles et labels rouges
    """
    annotated = image.copy()
    RED = (0, 0, 255)        # BGR → rouge
    FONT = cv2.FONT_HERSHEY_SIMPLEX

    for i, bbox in enumerate(bboxes):
        x, y, w, h = bbox.x, bbox.y, bbox.width, bbox.height
        label = f"Zone {i+1} ({bbox.confidence:.2f})"

        # Rectangle principal
        cv2.rectangle(annotated, (x, y), (x + w, y + h), RED, 2)

        # Fond du label pour lisibilité
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        cv2.rectangle(annotated, (x, y - th - 8), (x + tw + 4, y), RED, -1)

        # Texte blanc sur fond rouge
        cv2.putText(annotated, label, (x + 2, y - 4), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


def segment_image(
    image_path: str,
    predictor: SamPredictor | None = None,
) -> Tuple[np.ndarray, List[dict]]:
    """
    Segmente une image radiologique et retourne l'image annotée + les coordonnées.

    Args:
        image_path: Chemin vers l'image JPG/PNG
        predictor: SamPredictor déjà chargé (optionnel, sera créé sinon)

    Returns:
        (image_annotee_bgr, liste_coordonnees)
        Exemple de coordonnée : {"x": 10, "y": 20, "width": 50, "height": 60, "confidence": 0.87}
    """
    # Chargement du modèle si pas fourni
    if predictor is None:
        predictor = load_medsam()

    # Prétraitement
    image_rgb, image_original = preprocess_image(image_path)
    h, w = image_rgb.shape[:2]

    print(f"  🔍  Analyse de l'image ({w}x{h} px)…")

    # Définition de l'image dans le prédicteur
    predictor.set_image(image_rgb)

    # Génération de la grille de prompts (inférence dense)
    grid_points = generate_grid_prompts(h, w, grid_size=4)
    point_labels = np.ones(len(grid_points), dtype=int)  # 1 = point d'intérêt

    all_masks: List[np.ndarray] = []
    all_scores: List[float] = []

    # Prédiction par batch de points
    for pt, lbl in zip(grid_points, point_labels):
        masks, scores, _ = predictor.predict(
            point_coords=pt[np.newaxis],
            point_labels=np.array([lbl]),
            multimask_output=True,
        )
        # Sélection du masque avec le score le plus élevé
        best_idx = scores.argmax()
        all_masks.append(masks[best_idx])
        all_scores.append(scores[best_idx])

    all_masks_arr = np.array(all_masks)
    all_scores_arr = np.array(all_scores)

    # Conversion masques → boîtes englobantes
    bboxes = masks_to_bboxes(all_masks_arr, all_scores_arr)
    print(f"  📍  {len(bboxes)} zone(s) suspecte(s) détectée(s).")

    # Annotation de l'image
    annotated = draw_annotations(image_original, bboxes)

    # Conversion en liste de dicts pour sérialisation JSON
    coords = [asdict(b) for b in bboxes]

    return annotated, coords


# ── Entrée standalone ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage : python medsam_segment.py <chemin_image>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = "output_segmented.jpg"

    annotated_img, coordinates = segment_image(input_path)
    cv2.imwrite(output_path, annotated_img)

    print(f"\n  💾  Image annotée sauvegardée : {output_path}")
    print(f"  📊  Coordonnées :\n{json.dumps(coordinates, indent=2, ensure_ascii=False)}")
