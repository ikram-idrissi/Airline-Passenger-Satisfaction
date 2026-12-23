# Airline Passenger Satisfaction

## Présentation simple

Ce projet estime si un passager aérien sera **Satisfied** ou appartiendra à la classe **Neutral or dissatisfied**, à partir de son profil, de son voyage, des retards et de son évaluation des services à bord et au sol. Il a été réalisé comme projet de classification supervisée en Machine Learning.

Un visiteur peut essayer le modèle dans une application web locale. Une personne qui souhaite comprendre la méthode peut consulter le rapport, les graphiques et les tableaux de résultats. Une personne qui souhaite reproduire l’expérience peut installer les dépendances et lancer l’entraînement.

> **Limite du résultat :** les données regroupent les passagers neutres et insatisfaits dans une seule classe. L’application affiche `Dissatisfied` pour cette classe afin d’avoir un libellé court, mais le modèle ne sait pas séparer un passager neutre d’un passager réellement insatisfait.

## Comment fonctionne le projet

1. Les trois classeurs Excel fournissent les données d’entraînement, de validation et de test. Chaque ligne décrit un passager et sa classe de satisfaction.
2. Le programme vérifie la qualité et la séparation des données. Il explore ensuite le jeu d’entraînement.
3. Quatre familles de modèles sont comparées : régression logistique, arbre de décision, forêt aléatoire et k plus proches voisins. La validation croisée sert à comparer leurs réglages sur les données d’entraînement.
4. Le jeu de validation aide à choisir le modèle final. Le jeu de test est gardé à l’écart de cette sélection et sert à l’évaluation finale.
5. Le modèle retenu et ses métadonnées sont sauvegardés dans `models/`.
6. L’application Streamlit et le script `predict.py` chargent ce même modèle sauvegardé et appliquent le même prétraitement aux nouvelles entrées.

### Les informations utilisées

Le modèle reçoit **22 colonnes brutes** :

- 4 informations catégorielles : genre, type de client, type de voyage et classe du siège ;
- 4 valeurs numériques : âge, distance du vol, retard au départ et retard à l’arrivée ;
- 14 notes de service, de 0 à 5.

Les quatre colonnes catégorielles sont encodées, ce qui donne **23 variables numériques au total** dans l’ordre défini dans `config/config.yaml`. Pour les notes, `0` veut dire **Not applicable**, et non « service très mauvais ».

### Modèle et résultats de test

Le modèle livré est une **Random Forest** de 300 arbres, avec une profondeur maximale de 30. Le réglage final traite les notes `0` comme « non applicable » à l’aide de la transformation incluse dans le pipeline sauvegardé. Les résultats sur le jeu de test fourni sont :

| Mesure | Résultat |
|---|---:|
| Accuracy | 96,35 % |
| Precision | 97,28 % |
| Recall | 94,33 % |
| F1 | 95,78 % |

Ces résultats décrivent les données de test du projet ; ils ne garantissent pas la même performance sur d’autres compagnies, périodes ou populations.

## Démarrer l’application

Toutes les commandes se lancent depuis la racine du projet, c’est-à-dire le dossier qui contient ce fichier `README.md`.

### Windows PowerShell

Le projet est configuré pour Python 3.14 en 64 bits.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app/launch.py
```

Ouvre ensuite http://localhost:8501. Laisse PowerShell ouvert pendant la démonstration ; `Ctrl+C` arrête le serveur.

### Linux ou macOS

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app/launch.py
```

### Autres commandes utiles

| Besoin | Windows PowerShell | Linux ou macOS |
|---|---|---|
| Prédire les profils d’exemple | `.venv\Scripts\python.exe predict.py` | `.venv/bin/python predict.py` |
| Prédire un fichier JSON | `.venv\Scripts\python.exe predict.py examples/passengers.json` | `.venv/bin/python predict.py examples/passengers.json` |
| Lancer les tests | `.venv\Scripts\python.exe -m pytest` | `.venv/bin/python -m pytest` |
| Réentraîner et recalculer les résultats | `.venv\Scripts\python.exe train.py` | `.venv/bin/python train.py` |

Le réentraînement peut durer environ 15 minutes sur une machine à quatre cœurs. Il met à jour le modèle, les tableaux de métriques et les figures.

## Utiliser les prédictions

`examples/passengers.json` contient quatre profils complets. Pour afficher leurs prédictions dans PowerShell :

```powershell
.venv\Scripts\python.exe predict.py examples/passengers.json
```

Pour un nouveau fichier, chaque passager doit fournir toutes les colonnes brutes attendues, avec les catégories et les plages définies dans `config/config.yaml`. Le JSON peut contenir un seul objet passager ou une liste d’objets. Les notes de service doivent être des nombres entiers de 0 à 5, et au moins une note doit être différente de zéro. Le script affiche une prédiction par profil.

## Inventaire détaillé des fichiers

### À la racine

- `README.md` — ce guide : objectif, fonctionnement, commandes et description du contenu.
- `requirements.txt` — versions exactes des bibliothèques Python requises, dont Streamlit, pandas, NumPy, scikit-learn, matplotlib, joblib, PyYAML et pytest.
- `train.py` — point d’entrée unique du réentraînement. Il orchestre les contrôles, l’exploration, la validation croisée, le choix du modèle, les diagnostics et l’évaluation finale.
- `predict.py` — point d’entrée de prédiction en ligne de commande. Il lit un profil ou une liste depuis un fichier JSON et affiche les classes prédites.
- `pytest.ini` — indique à pytest que les tests sont dans `tests/` et que le projet courant est sur le chemin d’import Python.
- `.gitignore` — exclut les caches Python, les caches pytest et l’environnement virtuel `.venv` du suivi Git.

### Interface et réglages visuels

- `app/launch.py` — démarre l’application Streamlit `streamlit_app.py` et transmet les options de lancement.
- `app/streamlit_app.py` — construit le formulaire, vérifie les notes renseignées, appelle le modèle sauvegardé et affiche la prédiction.
- `app/styles.css` — styles visuels du formulaire, des sections et du résultat.
- `app/assets/header_airplane.png` — image d’en-tête affichée en haut de l’application.
- `.streamlit/config.toml` — couleurs, thème, adresse locale du serveur et réglage de collecte des statistiques Streamlit.

### Configuration, données et modèle

- `config/config.yaml` — source centrale des chemins, catégories, plages numériques, 14 notes, ordre des 23 variables, graine aléatoire, familles de modèles, réglages étudiés et profil d’exemple utilisé dans les diagnostics.
- `data/train_final.xlsx` — jeu d’entraînement utilisé pour ajuster les modèles et effectuer la validation croisée.
- `data/validation.xlsx` — jeu de validation utilisé pour comparer les candidats et décider du modèle retenu.
- `data/test_nettoye.xlsx` — jeu de test réservé à l’évaluation finale des performances.
- `models/selected_model.joblib` — pipeline scikit-learn entraîné : encodage, transformations et classifieur final. Il est utilisé par l’application et `predict.py`.
- `models/model_metadata.json` — famille et réglages du modèle, noms et ordre des variables, versions de bibliothèques, empreintes des fichiers et informations de sélection.
- `examples/passengers.json` — quatre entrées JSON complètes prêtes à prédire.
- `docs/ML_Project_Report_final.docx` — rapport écrit du projet.

### Code source dans `src/`

- `src/__init__.py` — marque `src` comme paquet Python.
- `src/config.py` — lit `config/config.yaml` et expose les chemins, variables et paramètres communs.
- `src/data.py` — ouvre les classeurs Excel, sépare les variables explicatives de la cible et charge chaque partition.
- `src/analysis.py` — contrôle les données et réalise l’exploration descriptive à partir du jeu d’entraînement.
- `src/preprocessing.py` — définit l’encodage des catégories, le traitement de la note zéro et la standardisation nécessaire à certains modèles.
- `src/models.py` — construit le pipeline de prétraitement et l’un des quatre classifieurs comparés.
- `src/training.py` — calcule les métriques, effectue la validation croisée, compare les candidats sur validation et sauvegarde le modèle avec ses métadonnées.
- `src/evaluation.py` — calcule les diagnostics, les performances par sous-groupes, la stabilité et les résultats finaux sur le jeu de test.
- `src/inference.py` — charge le pipeline sauvegardé, valide les entrées d’un passager et produit une prédiction.
- `src/plots.py` — fabrique et enregistre les graphiques du rapport dans `outputs/figures/`.

### Tests dans `tests/`

- `tests/__init__.py` — marque le dossier des tests comme paquet Python.
- `tests/conftest.py` — prépare les modèles, profils et données de validation partagés par les tests.
- `tests/test_preprocessing.py` — vérifie l’ordre et l’encodage des variables, ainsi que le sens de la note zéro.
- `tests/test_predictions.py` — vérifie le modèle sauvegardé, la cohérence des prédictions, les métriques reproduites et le rejet des entrées invalides ou incomplètes.
- `tests/test_app.py` — vérifie que l’application affiche la prédiction du modèle et avertit lorsque toutes les notes sont à zéro.

### Automatisation dans `.github/`

- `.github/workflows/windows.yml` — workflow GitHub Actions pour Windows. À chaque push ou lancement manuel, il installe Python 3.14 et les dépendances, lance les tests et les exemples de prédiction, puis vérifie que l’application démarre.

### Tableaux dans `outputs/metrics/`

- `data_quality.csv` — nombre de lignes, valeurs manquantes ou invalides, doublons et proportion de passagers satisfaits pour chaque partition.
- `descriptive_statistics.csv` — statistiques descriptives des variables numériques d’entraînement.
- `correlation_spearman.csv` — corrélations de Spearman entre les variables transformées.
- `ratings_and_zero.csv` — fréquences des notes 0 à 5 par service et taux de satisfaction associé à chaque note.
- `feature_relevance.csv` — pertinence des variables selon l’information mutuelle et les coefficients d’une régression logistique parcimonieuse.
- `pca_continuous.csv` — contributions des variables continues aux composantes principales et variance expliquée.
- `cross_validation.csv` — scores moyens et variabilité F1 des réglages comparés en validation croisée.
- `validation_comparison.csv` — comparaison des modèles candidats et du modèle de référence sur validation.
- `test_metrics.json` — métriques finales sur test, taille de l’échantillon et nombres de vrais et faux positifs/négatifs.
- `permutation_importance.csv` — baisse du F1 quand une variable est mélangée, mesure de son importance par permutation.
- `learning_curve.csv` — F1 d’entraînement et de validation croisée selon le nombre de lignes d’entraînement.
- `subgroups_validation.csv` — métriques et erreurs par catégories, classes d’âge et type de voyage combiné à la note Wi-Fi sur validation.
- `subgroups_test.csv` — même analyse par sous-groupes sur le jeu de test.
- `seed_stability.csv` — comparaison du F1 et du test de McNemar pour différents réentraînements avec d’autres graines.
- `profile_sensitivity.csv` — prédiction et score de satisfaction lorsque certains champs du profil signalé sont modifiés.
- `profile_hard_segment.csv` — résultats de modèles ajustés sur le segment proche du profil étudié.
- `profile_similar_train.csv` — nombre et taux de satisfaction de profils similaires trouvés dans l’entraînement.
- `profile_similar_validation.csv` — comparaison du profil avec les profils similaires de validation.
- `profile_similar_test.csv` — comparaison du profil avec les profils similaires de test.

### Figures dans `outputs/figures/`

- `target_distribution.png` — répartition des deux classes de satisfaction.
- `continuous_distributions.png` — distributions des variables continues.
- `ratings_by_class.png` — notes de service comparées entre les classes.
- `correlation_spearman.png` — visualisation de la matrice de corrélation.
- `satisfaction_by_travel_and_wifi.png` — satisfaction selon le type de voyage et la note Wi-Fi.
- `model_comparison.png` — comparaison des modèles sur validation.
- `confusion_matrix_test.png` — prédictions correctes et erreurs du modèle sur test.
- `learning_curve.png` — évolution des scores selon la taille de l’échantillon d’entraînement.
- `permutation_importance.png` — importance des variables mesurée par permutation.

## Notes d’interprétation

- `Satisfied` correspond à la classe positive du modèle.
- `Dissatisfied` représente la classe regroupée `neutral or dissatisfied` ; ce libellé ne permet pas de conclure qu’un passager est précisément insatisfait.
- Une note de service `0` signifie « Not applicable ».
- Le modèle sauvegardé vérifie la version de scikit-learn inscrite dans `requirements.txt` et dans ses métadonnées. Pour recréer l’environnement attendu, installe les versions épinglées avec `pip install -r requirements.txt`.
