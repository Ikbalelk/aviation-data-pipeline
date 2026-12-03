# ✈️ Aviation Data Pipeline

Pipeline **ETL de bout en bout** sur les données publiques de vols du Bureau of Transportation Statistics américain (BTS) : ingestion, **contrôles qualité**, data lake bronze/silver/gold (local ou **AWS S3**), **détection d'anomalies**, **prédiction des retards** et export d'un modèle en étoile pour **Power BI**.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange) ![AWS S3](https://img.shields.io/badge/Storage-AWS%20S3-yellow) ![Power BI](https://img.shields.io/badge/BI-Power%20BI-gold) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

## Architecture

```mermaid
flowchart LR
    A[BTS On-Time<br/>Performance<br/>zip mensuels] --> B[Extract<br/>renommage schéma]
    B --> C{Contrôles<br/>qualité}
    C -- critique --> X[Arrêt du pipeline]
    C -- ok / warnings --> D[(Bronze<br/>brut)]
    D --> E[(Silver<br/>nettoyé + features)]
    E --> F[(Gold<br/>schéma en étoile)]
    E --> G[Détection<br/>d'anomalies]
    E --> H[Benchmark<br/>modèles de retard]
    F & G & H --> I[Export CSV<br/>Power BI]
    D & E & F -.- S[(Local ou<br/>AWS S3)]
```

| Étape | Ce qui est fait |
|---|---|
| **Extract** | Téléchargement des fichiers mensuels BTS, lecture zip/csv, mapping vers un schéma snake_case |
| **Qualité** | Colonnes obligatoires, taux de nulls, doublons sur la clé vol, bornes de valeurs, cohérence annulé/retard. Les échecs *critiques* bloquent le pipeline. |
| **Transform** | Typage, dédoublonnage, filtrage des valeurs aberrantes, features calendaires et horaires, statut du vol, cause principale du retard |
| **Gold** | `fact_flights` + `dim_date`, `dim_airport`, `dim_carrier` |
| **Anomalies** | Profil quotidien par aéroport → z-score robuste (médiane/MAD) par aéroport + Isolation Forest |
| **Prédiction** | Arrivée ≥ 15 min de retard, uniquement avec des variables connues **avant le départ** ; split chronologique ; benchmark de 4 modèles |
| **Power BI** | Export CSV, mesures DAX et maquette du rapport dans [`docs/powerbi.md`](docs/powerbi.md) |

## Démarrage rapide

```bash
git clone https://github.com/<ton-user>/aviation-data-pipeline.git
cd aviation-data-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

# Données réelles : janvier et février 2024 (~1 million de vols)
python -m flight_pipeline.pipeline --bts 2024-01 2024-02

# Ou démo hors ligne sur données synthétiques au même schéma
python -m flight_pipeline.pipeline --sample

# Figures d'analyse
python -m flight_pipeline.report
```

Stockage sur **AWS S3** (identifiants AWS dans l'environnement) :

```bash
python -m flight_pipeline.pipeline --bts 2024-01 --lake s3://mon-bucket/flights
```

Avec Docker :

```bash
docker build -t flight-pipeline .
docker run -v $(pwd)/powerbi:/app/powerbi flight-pipeline --bts 2024-01
```

## Résultats

> Les chiffres et figures ci-dessous viennent du jeu **synthétique** (`--sample`, 24 000 vols sur 60 jours) qui sert aux tests. Relance le pipeline avec `--bts` pour obtenir les résultats sur données réelles.

### Prédiction des retards

Test sur les 20 % de jours les plus récents. Le seuil de décision est choisi sur une période de validation distincte.

| Modèle | ROC AUC | PR AUC | F1 |
|---|---|---|---|
| Random Forest | 0.600 | 0.357 | 0.476 |
| Régression logistique | 0.599 | 0.356 | 0.482 |
| HistGradientBoosting | 0.597 | 0.353 | 0.475 |
| Baseline (classe majoritaire) | 0.500 | 0.297 | 0.458 |

La PR AUC est la métrique principale, car les vols en retard sont minoritaires (~30 %). Le retard reste difficile à prédire **avant le départ**. Le signal vient surtout de l'heure (propagation des retards dans la journée), de la compagnie et de la congestion de l'aéroport.

![Retard par heure](docs/figures/delay_by_hour.png)

### Détection d'anomalies

Les perturbations météo injectées dans les données (forte hausse des retards et des annulations sur un aéroport et une journée) sont toutes détectées (6 sur 6). Au total, 16 journées-aéroport sont signalées sur environ 720.

![Anomalies](docs/figures/anomalies.png)

## Choix techniques

- **Pas de fuite de données** : le retard au départ, le taxi-out et les causes de retard ne sont connus qu'après le départ. Ils sont exclus des features du modèle, et un test le vérifie.
- **Split chronologique** plutôt qu'aléatoire : on prédit le futur à partir du passé, comme en production.
- **Z-score robuste par aéroport** : un hub structurellement congestionné (ORD, JFK) n'est pas signalé tous les jours. Seules ses journées anormales le sont.
- **Contrôles qualité bloquants ou non** : un schéma cassé arrête tout, alors que des doublons sont signalés puis corrigés.
- **Stockage abstrait** : le même code écrit en local ou sur S3, en Parquet si `pyarrow` est installé, sinon en CSV.

## Structure

```
src/flight_pipeline/
├── schema.py        # mapping BTS → schéma, bornes de valeurs
├── extract.py       # téléchargement BTS, lecture zip/csv
├── quality.py       # contrôles qualité
├── transform.py     # nettoyage, features, schéma en étoile
├── anomalies.py     # z-score robuste + Isolation Forest
├── model.py         # benchmark des modèles de retard
├── storage.py       # data lake local / S3
├── pipeline.py      # orchestration + CLI
├── report.py        # figures matplotlib
└── sample_data.py   # générateur synthétique (tests, démo)
docs/powerbi.md      # import, relations, mesures DAX, pages du rapport
tests/
```

## Tests

```bash
pytest -q
```

Les tests couvrent : le mapping BTS, la détection des défauts injectés, le blocage sur les erreurs critiques, les clés du schéma en étoile, la détection des perturbations injectées, l'absence de fuite, le split chronologique, la supériorité des modèles sur la baseline et l'exécution complète.

## Source des données

[Bureau of Transportation Statistics – Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/) (domaine public, données US).

## Licence

MIT
