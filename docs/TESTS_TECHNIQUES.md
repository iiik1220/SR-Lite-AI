# Validation technique initiale
- Environnement de vérification : PyTorch 2.10.0 CPU, Gradio 6.5.1.
- `python -m pytest -q` : 8 tests réussis (une alerte attendue : PSNR infini pour deux images identiques).
- Smoke test sur images aléatoires 32×32 : 3 époques pour chacun des trois réseaux, passage adversarial du GAN, benchmark des quatre méthodes, 76 lignes générées. Aucun score synthétique n'est conservé comme résultat scientifique.
- Construction de l'interface Gradio : réussie; interaction navigateur non vérifiée.
- Téléchargement réseau, LPIPS, entraînement DIV2K complet, VRAM et benchmark officiel à vérifier sur Colab. Aucun résultat final ni poids pré-entraîné n'est fourni.
