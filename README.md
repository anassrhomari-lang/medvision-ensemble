# 🏥 MedVision — Système d'Analyse Radiologique Local

Système d'analyse radiologique **100% local** combinant :
- **MedSAM** (ViT-B) — Segmentation et détection de zones suspectes
- **MedGemma 4B** via **Ollama** — Génération de rapports structurés

> Aucune donnée ne quitte votre infrastructure. Aucune clé API requise.

---

## 📋 Prérequis

| Composant | Version |
|-----------|---------|
| Python | ≥ 3.11 |
| CUDA (recommandé) | ≥ 11.8 |
| RAM | ≥ 16 Go |
| VRAM (GPU) | ≥ 8 Go |
| Disque | ≥ 10 Go |

---

## 🚀 Installation

### 1. Installer les dépendances Python

```bash
pip install -r requirements.txt

# MedSAM (segment-anything n'est pas sur PyPI)
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### 2. Télécharger les poids MedSAM

```bash
mkdir models
# Télécharger depuis : https://drive.google.com/file/d/1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_/view
# → Placer dans models/medsam_vit_b.pth
```

### 3. Installer et configurer Ollama

```bash
# Installer Ollama : https://ollama.ai
ollama serve

# Télécharger MedGemma
ollama pull dcarrascosa/medgemma-1.5-4b-it
```

### 4. Vérifier la configuration

```bash
python setup.py
```

Résultat attendu :
```
✅  Ollama (localhost:11434)              [OK]
✅  MedGemma (dcarrascosa/...)           [OK]
✅  MedSAM (models/medsam_vit_b.pth)    [OK]
```

---

## 🔧 Utilisation

### Mode CLI — Pipeline complet

```bash
python pipeline.py radio_thorax.jpg
```

Résultats sauvegardés dans `outputs/` :
```
outputs/
  rapport_20260309_212805.json
  image_annotee_20260309_212805.jpg
```

### Mode API — FastAPI

```bash
python app.py
# → API disponible sur http://localhost:8000
# → Documentation : http://localhost:8000/docs
```

**Endpoints :**

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| `GET` | `/health` | Vérifie MedSAM et MedGemma |
| `POST` | `/analyze` | Analyse une image radio |

**Exemple d'appel API :**

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@radio_thorax.jpg"
```

**Réponse JSON :**
```json
{
  "rapport": {
    "impression": "Opacité nodulaire détectée en lobe supérieur droit...",
    "findings": ["Nodule de 12mm en LSD", "Médiastin non élargi"],
    "localisation": {"zone": "lobe supérieur droit", "x": 320, "y": 180, "width": 45, "height": 40},
    "recommandations": ["Scanner thoracique sans injection", "Avis pneumologique"],
    "urgence": "ATTENTION",
    "confiance": 0.82
  },
  "image_annotee_base64": "...",
  "medsam_zones": [{"x": 320, "y": 180, "width": 45, "height": 40, "confidence": 0.85}],
  "timestamp": "20260309_212805"
}
```

---

## 🗂️ Structure du projet

```
medvision-ensemble/
├── setup.py              # Vérification des composants
├── medsam_segment.py     # Module de segmentation MedSAM
├── medgemma_report.py    # Module de rapport MedGemma
├── pipeline.py           # Pipeline orchestrateur
├── app.py                # API FastAPI
├── requirements.txt      # Dépendances Python
├── models/
│   └── medsam_vit_b.pth  # Poids MedSAM (à télécharger)
└── outputs/              # Résultats (auto-créé)
    ├── rapport_*.json
    └── image_annotee_*.jpg
```

---

## ⚙️ Architecture technique

```
Image JPG/PNG
     │
     ▼
┌─────────────┐
│   MedSAM    │  ← models/medsam_vit_b.pth (local)
│  (ViT-B)   │
└──────┬──────┘
       │  Image annotée + coordonnées
       ▼
┌─────────────┐
│  MedGemma   │  ← Ollama localhost:11434 (local)
│    4B IT    │
└──────┬──────┘
       │  Rapport JSON structuré
       ▼
   outputs/
```

---

## ⚠️ Avertissement médical

> Ce système est un **outil d'aide à la décision** à des fins de recherche uniquement.
> Il ne remplace en aucun cas l'expertise d'un radiologue qualifié.
> Ne pas utiliser pour des décisions médicales cliniques.
