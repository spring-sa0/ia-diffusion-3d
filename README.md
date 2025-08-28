# 🧠 IA Diffusion 3D

Implémentation d’un **modèle de diffusion probabiliste 3D (DDPM)** pour la génération et reconstruction d’IRM cérébrales.  
Ce projet utilise PyTorch Lightning, MONAI et Hydra pour un pipeline complet de traitement 3D.

---

## 📂 Structure du projet

```

ia-diffusion-3d/
│── configs/
│   └── default.yaml          # Configuration Hydra
│── scripts/                  # Scripts bash
│   ├── train.sh
│   ├── sample.sh
│   └── eval.sh
│── src/iadiff/
│   ├── **init**.py
│   ├── data.py               # Dataset & DataLoaders
│   ├── models.py             # U-Net 3D
│   ├── diffusion.py          # Processus de diffusion gaussien
│   ├── system.py             # LightningModule
│   ├── cli.py                # CLI Typer
│   └── eval.py               # Évaluation (PSNR / SSIM)
│── train.py                  # Entrée principale CLI
│── eval.py                   # Wrapper pour évaluation
│── pyproject.toml
│── README.md
│── .pre-commit-config.yaml

````

---

## 🚀 Installation

```bash
git clone https://github.com/spring-sa0/ia-diffusion-3d.git
cd ia-diffusion-3d
pip install -e .
pre-commit install
````

---

## 🏋️ Entraînement

```bash
python train.py train --cfg_path configs/default.yaml
```

* Hydra permet de surcharger les paramètres facilement :

```bash
python train.py train model.base_channels=128 trainer.max_epochs=50 data.batch_size=2
```

---

## 🎨 Génération d’échantillons

```bash
python train.py sample --n 4
```

Les échantillons générés seront sauvegardés dans `outputs/`.

---

## 📊 Évaluation

```bash
python -m iadiff.eval
```

Calcule automatiquement **PSNR** et **SSIM** sur le dataset test.

---

## ⚡ Outils et bonnes pratiques

* **Hydra** : configuration flexible
* **PyTorch Lightning** : boucle d’entraînement simplifiée
* **MONAI** : preprocessing IRM 3D et DataLoader optimisé
* **Typer** : interface CLI
* **Pre-commit** : Black, Isort et hooks pour maintenir le code propre

---

## ✍️ Auteur

**Succes ATCHEMI** – [succes.atchemi@laposte.tg](mailto:succes.atchemi@laposte.tg)

