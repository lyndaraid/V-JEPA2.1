# V-JEPA 2.1 sur Moving MNIST : perte target-token contre perte dense

Projet d'évaluation du module Deep Learning, Master 2 CNS – Systèmes Autonomiques, Université d'Évry Paris-Saclay (2026–2027).
Réalisé en binôme par **Lynda RAID** et **Wissam SADOK**.

*English summary: we read the V-JEPA 2.1 paper (Meta FAIR, 2026), adapted the official code and pretrained ViT-B model to the Moving MNIST video dataset, and compared the original target-token loss with the new dense loss in four experiments (3 seeds each). On fine-tuning, the dense loss raised digit-localisation IoU from 0.391 to 0.504.*

## Objectif

L'article V-JEPA 2.1 propose une perte « dense » qui supervise aussi les tokens visibles, et pas seulement les tokens masqués, pour que chaque token garde une information locale. Nous avons voulu vérifier cet effet à petite échelle, sur des vidéos simples où l'on sait exactement où sont les objets.

- Article : *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*, Mur-Labadia et al., FAIR at Meta, arXiv 2603.14482
- Code officiel utilisé : https://github.com/facebookresearch/vjepa2 (masquage, modèle pré-entraîné `vjepa2_1_vitb_dist_vitG_384`)

## Données

Moving MNIST : 10 000 vidéos de deux chiffres qui se déplacent sur 64 × 64 pixels. Nous gardons 16 frames par vidéo, découpées en **8 000 vidéos d'entraînement, 1 000 de validation et 1 000 de test**. Chaque vidéo donne 512 tokens (8 × 8 × 8). Le notebook télécharge les données lui-même.

## Méthode

- **A (target-token)** : perte L1 sur les tokens masqués seulement, comme dans V-JEPA 2.
- **B (dense)** : perte A plus une perte sur les tokens visibles, pondérée par λ/√d (d = distance au trou) avec le warm-up de l'article.
- Masques : 8 petits blocs, 2 grands blocs, et un masque « futur » (deuxième moitié de la vidéo cachée).
- Évaluation par sonde linéaire sur les features gelées : IoU de la position des chiffres, mIoU, R² du mouvement, écart-type des features.
- Chaque configuration est entraînée avec **3 graines** ; les résultats sont donnés en moyenne ± écart-type.

## Résultats

| Expérience | Mesure | A (target-token) | B (dense) |
|---|---|---|---|
| 1. Fine-tuning du modèle officiel | IoU chiffres | 0,391 ± 0,010 | **0,504 ± 0,008** |
| | mIoU | 0,677 ± 0,005 | **0,737 ± 0,004** |
| | R² mouvement | 0,951 ± 0,002 | **0,966 ± 0,004** |
| 2. Petit ViT entraîné de zéro | IoU chiffres | 0,893 ± 0,010 | **0,919 ± 0,003** |
| | R² mouvement | 0,393 ± 0,033 | **0,726 ± 0,051** |
| 3. Prédiction du futur | Erreur L1 futur (recopier la dernière frame : 0,27) | 0,210 ± 0,001 | **0,206 ± 0,001** |

**Expérience 4 (Table 2 de l'article)** : nous avons remplacé la pondération 1/√d par un poids uniforme λ ∈ {0,05 ; 0,2 ; 0,5 ; 1,0}. L'IoU des chiffres monte de 0,40 (λ = 0) à 0,51 (λ = 1), et la perte officielle B tombe sur cette courbe. À notre échelle, c'est surtout la valeur de λ qui compte, plus que la pondération par la distance.

Le notebook contient aussi les visualisations : courbes d'entraînement, PCA des features en couleurs, cartes de similarité entre tokens et prédictions de la sonde linéaire.

## Lancer le notebook

1. Ouvrir `VJEPA2_1_Moving_MNIST.ipynb` dans Jupyter ou Google Colab, avec un GPU (testé sur Tesla T4, 16 Go).
2. Exécuter les cellules dans l'ordre. La première installe les dépendances, puis le notebook télécharge Moving MNIST, le dépôt officiel et le modèle pré-entraîné.
3. Compter environ 1 heure par expérience avec 3 graines sur T4.

## Contenu

- `VJEPA2_1_Moving_MNIST.ipynb` : code, résultats et figures
- `Rapport_VJEPA2-1.pdf` : rapport complet (27 pages)
- `Presentation_VJEPA2-1.pptx` : diapositives de la soutenance (15 diapositives)
- `reference/VJEPA2.1_Mur-Labadia_et_al_2026_arXiv2603.14482.pdf` : article de référence

## Référence

L. Mur-Labadia, M. Muckley, A. Bar, M. Assran, K. Sinha, M. Rabbat, Y. LeCun, N. Ballas, A. Bardes. *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*. FAIR at Meta, arXiv:2603.14482, 2026. https://arxiv.org/abs/2603.14482

L'article est redistribué sans modification sous sa licence d'origine, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Tous les droits restent à ses auteurs.

Données : Moving MNIST, Srivastava et al. (2015), Université de Toronto.

Le code du dossier `src/` et `app/` de V-JEPA 2 appartient à Meta et reste sous sa licence d'origine ; il n'est pas copié ici, le notebook le télécharge.
