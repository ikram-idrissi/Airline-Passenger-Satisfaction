# Airline Passenger Satisfaction

Classification binaire de la satisfaction des passagers aériens (`satisfied` ou `neutral or dissatisfied`) à partir de 8 informations sur le passager et le vol, et de 14 notes de service. Le projet comprend l'entraînement, un script d'inférence et une application Streamlit.

Le rapport complet est dans [docs/Rapport.pdf](docs/Rapport.pdf) ([version Word](docs/Rapport.docx)).

## Installation

Prérequis : Python 3.14 en 64 bits. Toutes les commandes se lancent **depuis la racine du projet**, le dossier qui contient ce README.

### Windows 11 (PowerShell)

Installer Python depuis [python.org](https://www.python.org/downloads/windows/), puis vérifier sa présence :

```powershell
py -3.14 --version
```

Créer l'environnement et installer les dépendances :

```powershell
py -3.14 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

L'environnement n'a pas besoin d'être activé, ce qui évite l'erreur PowerShell « l'exécution de scripts est désactivée ».

### Linux et macOS

```bash
python3.14 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## Utilisation

Le modèle entraîné est fourni : l'application et l'inférence fonctionnent sans réentraînement. Sous Linux et macOS, remplacer `.venv\Scripts\python.exe` par `.venv/bin/python`.

| Action | Commande Windows |
|---|---|
| Lancer l'application | `.venv\Scripts\python.exe app/launch.py` |
| Prédire les exemples | `.venv\Scripts\python.exe predict.py` |
| Prédire un fichier JSON | `.venv\Scripts\python.exe predict.py examples/passengers.json` |
| Lancer tous les tests | `.venv\Scripts\python.exe -m pytest` |
| Réentraîner | `.venv\Scripts\python.exe train.py` |

L'application s'ouvre à l'adresse http://localhost:8501. `Ctrl+C` dans le terminal l'arrête. Si le port est occupé, ajouter `--server.port=8502`.

`train.py` est le seul point d'entrée de l'entraînement (environ 15 minutes sur 4 cœurs). Il remplace le modèle, les métriques et les figures. `examples/passengers.json` montre le format attendu : un passager ou une liste.

## Résultats

Modèle retenu : Random Forest de 300 arbres.

| Ensemble | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Validation | 0,9650 | 0,9743 | 0,9442 | 0,9590 |
| Test | 0,9635 | 0,9728 | 0,9433 | 0,9578 |

## Structure

```text
app/streamlit_app.py     application (launch.py la démarre)
config/config.yaml       chemins, variables, modèles et hyperparamètres
data/                    Train, Validation et Test (Excel)
docs/                    rapport (PDF et Word)
examples/                passagers d'exemple pour predict.py
models/                  modèle officiel et ses métadonnées
outputs/metrics/         tableaux de résultats
outputs/figures/         figures du rapport
src/
  config.py              lecture de la configuration
  data.py                lecture des fichiers Excel
  analysis.py            qualité des données et exploration
  preprocessing.py       encodage, notes « Not applicable », standardisation
  models.py              les quatre classifieurs
  training.py            validation croisée, sélection, sauvegarde
  evaluation.py          erreurs, sous-groupes, profil étudié, Test
  inference.py           contrôle des entrées et prédiction
  plots.py               figures
tests/                   preprocessing, prédictions, application
train.py                 entraînement
predict.py               inférence indépendante
```

## À savoir

- **Affichage :** l'application montre `Dissatisfied` pour la classe interne `neutral or dissatisfied`. Le modèle ne distingue pas un passager neutre d'un passager insatisfait.
- **Note 0 :** elle signifie « Not applicable », pas « mauvais ».
- **Versions :** le modèle sauvegardé exige la version de scikit-learn indiquée dans `requirements.txt`. Sinon, l'application affiche un message explicite.
