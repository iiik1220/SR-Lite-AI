# SR-Lite AI V2 — Super-résolution ×4
Benyahya Alae et Islam Berhil

## Reproduire
Dans Colab, activer le GPU et ouvrir le notebook complet V2. Aucun poids de super-résolution externe. Depuis la racine du dépôt (code V2 exporté):
```bash
pip install -r requirements-v2.txt
python -m pytest -q tests/test_v2.py
python data/prepare_v2.py
python -m src.v2_train cnn --run checkpoints/v2
python -m src.v2_train gan --run checkpoints/v2
python -m src.v2_train diffusion --run checkpoints/v2
python -m src.v2_evaluate --run checkpoints/v2 --out results/v2
python -m src.v2_analysis --run checkpoints/v2 --out results/v2
python -m demo.app_v2 --run checkpoints/v2 --out results/v2
```
Les scripts d'entraînement et de démo requièrent CUDA. Voir docs/V2_PROTOCOL.md et docs/V2_MODEL_CARD.md. La sauvegarde des checkpoints est hors Git. La V1 reste distincte.

## Résultats mesurés (ce run)

```text
dataset    method  psnr_rgb  ssim_rgb  lpips  latency_ms  parameters  peak_reserved_gb  driver_sampled_gb
   Set5   bicubic   26.9006    0.7941 0.3418      0.3111           0            0.0273             0.1709
  Set14   bicubic   24.5916    0.6910 0.4432      0.4833           0            0.0440             0.1709
   Set5       cnn   28.8630    0.8532 0.2008      1.4826       84480            0.0273             0.1751
  Set14       cnn   25.9377    0.7404 0.3164      2.1909       84480            0.0440             0.1751
   Set5       gan   29.1981    0.8563 0.1532     10.0175      926723            0.1992             0.4687
  Set14       gan   26.0148    0.7318 0.2527     18.1629      926723            0.3376             0.4687
   Set5 diffusion   27.1883    0.8011 0.3312     47.1216      531568            0.0671             0.2108
  Set14 diffusion   24.7567    0.6991 0.4312     79.8357      531568            0.0965             0.2108
```

Les mesures mémoire PyTorch et nvidia-smi sont distinctes. Les faux détails doivent être annotés manuellement. La vidéo courte et les contributions réelles restent à finaliser.
