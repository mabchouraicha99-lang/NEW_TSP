# TSP Casablanca — version corrigée

## Installation

Python 3.10 ou plus récent est recommandé.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Fonctionnalités

- Carte OpenStreetMap interactive de Casablanca.
- Placement manuel de 5 à 14 clients par clic sur la carte.
- Dépôt modifiable (coordonnées GPS).
- Import CSV ou données de démonstration.
- Distances et durées routières calculées par OSRM.
- Aucun remplacement par des distances à vol d'oiseau si OSRM échoue.
- Algorithme génétique : tournoi, crossover OX, mutation par inversion, élitisme.
- Meilleur chemin de la génération 0 et de la génération finale.
- Courbes de distance et de temps de conduite.
- Cartes des deux tournées et export CSV de l'évolution.

## Format CSV

Colonnes obligatoires : `lat`, `lng`.
Colonne facultative : `client` (ou `name`).

Exemple :

```csv
client,lat,lng
Client 1,33.5831,-7.6324
Client 2,33.5912,-7.6645
Client 3,33.6085,-7.5332
Client 4,33.5562,-7.6781
Client 5,33.5358,-7.6489
```

## Précisions méthodologiques

- Le dépôt est l'indice 0 de la matrice ; les clients sont indexés de 1 à N.
- Le circuit revient au dépôt si l'option « Retour obligatoire au dépôt » est activée.
- La génération 0 est la population initiale, évaluée avant toute reproduction.
- La courbe « meilleure solution » suit le meilleur individu trouvé jusqu'à chaque génération.
- Si OSRM ne répond pas ou si une paire de points n'est pas routable, le calcul est arrêté : aucune distance Haversine n'est utilisée.
- Le serveur public `router.project-osrm.org` est destiné à la démonstration. Pour un déploiement fiable, utiliser une instance OSRM dédiée ou un fournisseur de routage avec conditions de service adaptées.
