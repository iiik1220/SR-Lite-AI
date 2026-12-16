# Fiche modèle V2
- Usage: super-résolution RGB ×4, images dégradées par bicubique; démonstration et comparaison académique.
- CNN: 5 convolutions, prédiction résiduelle sur grille LR et PixelShuffle ×4.
- GAN: 8 blocs résiduels, deux PixelShuffle ×2, discriminateur convolutionnel, L1 + gradients + BCE adversariale.
- Diffusion: U-Net compact sur résidu HR transformé en 48 canaux LR par PixelUnshuffle; bruit gaussien, estimation x0, DDIM conditionnel 20 étapes.
- Apprentissage: tous les réseaux initialisés aléatoirement, aucun poids externe de super-résolution; LPIPS utilise un réseau de mesure externe.
- Limites: détails potentiellement inventés, métriques de fidélité nécessitent HR, pas de restauration universelle de photos. Vérifier qualité, ressources et faux détails sur les résultats effectifs.
- Reproductibilité: config x4_v2.yaml, logs, versions de bibliothèques, checkpoints best/last sauvegardés hors Git. Analyse des performances issue des CSV du run, pas de chiffres prédéfinis.
