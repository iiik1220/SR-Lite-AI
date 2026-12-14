# SR-Lite AI — Super-résolution à faible coût ×4
**Benyahya Alae et Islam Berhil — Projet 3, IA générative visuelle**

## Objectif
Comparer bicubique, SRCNN résiduel compact, GAN inspiré de SRGAN et diffusion conditionnelle compacte (prédiction du bruit, échantillonnage DDIM). Mesurer PSNR, SSIM, LPIPS, latence, pic de VRAM et étudier les faux détails.

## Installation
Python 3.11 recommandé en local. Sur Colab, sélectionner un GPU. Les commandes ci-dessous sont à lancer depuis la racine du projet. Utiliser un couple torch/torchvision compatible avec le runtime CUDA (Colab fournit généralement les deux).
```bash
pip install -r requirements.txt
python -m pytest -q
python data/download.py
python -m src.evaluate --methods bicubic --out results/baseline
python -m src.train srcnn
python -m src.train gan
python -m src.train diffusion
python -m src.evaluate
python -m src.catalogue
python -m src.plots
python -m demo.app
```
Sur Colab, utiliser les notebooks numérotés; copier régulièrement checkpoints et résultats vers Drive (la session est temporaire). Ne pas publier les checkpoints, données brutes ou vidéos lourdes dans Git. Placer la vidéo courte dans demo/ localement et un lien autorisé dans demo/VIDEO.md.

## Protocole
DIV2K HR officiel : IDs 0001–0300 train, 0801–0850 validation. Le script télécharge une archive HR à la fois, extrait seulement les images nécessaires, puis la supprime. Prévoir plusieurs Go temporaires; aucune collection d'images 2K n'est chargée en RAM. Set5/Set14 réservés à l'évaluation. Patches HR 128, LR 32; bicubique PyTorch antialias, RGB. Les scores PSNR/SSIM sont calculés en RGB avec retrait d'une bordure de 4 pixels, et ne sont pas directement comparables aux scores MATLAB/Y publiés. LPIPS AlexNet en RGB normalisé [-1,1], sur CPU. Mesure de latence synchronisée, hors E/S et métriques, une inférence par image après warm-up; VRAM = mémoire réservée par l'allocateur PyTorch (pas toute la mémoire du pilote), maximum par jeu. Pour le coût total, relever aussi nvidia-smi pendant les expériences. Le budget de 12 Go est ciblé par une limite d'allocateur et doit être vérifié en pratique.

## Résultats principaux
Pas encore de scores scientifiques. Les tests techniques sur tenseurs/images synthétiques ne sont pas une évaluation de qualité. Voir results/README.md et compléter après les vrais entraînements et tests.

## Organisation
- notebooks/ : parcours Colab numéroté
- src/ : données, modèles, entraînement, évaluation, catalogue
- configs/ : paramètres
- data/ : téléchargement et fiche dataset
- results/ : mesures et figures, à produire
- demo/ : application Gradio et lien vidéo
- report/ : plan du rapport et soutenance
- docs/ : licences, fiche modèle, éthique et tâches
