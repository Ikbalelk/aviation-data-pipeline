# Rapport Power BI

Le pipeline exporte un **schéma en étoile** dans `powerbi/data/` :

| Table | Rôle | Clé |
|---|---|---|
| `fact_flights` | 1 ligne par vol | `flight_id` |
| `dim_date` | calendrier | `date_key` |
| `dim_airport` | aéroports | `airport_code` |
| `dim_carrier` | compagnies | `carrier_code` |
| `airport_day_anomalies` | 1 ligne par aéroport et par jour, avec score d'anomalie | `origin` + `flight_date` |
| `delay_predictions` | probabilité de retard sur la période de test | vol |
| `model_leaderboard` | benchmark des modèles | `model` |
| `data_quality_report` | résultat des contrôles qualité | `name` |

## Import

1. **Obtenir les données** → Texte/CSV → importer les fichiers de `powerbi/data/`.
2. Dans Power Query, vérifier que `flight_date` est de type *Date*, et que `is_delayed`, `cancelled` et `diverted` sont de type *Nombre entier*.
3. Créer les relations (vue Modèle) :
   - `fact_flights[date_key]` → `dim_date[date_key]` (plusieurs à un)
   - `fact_flights[origin]` → `dim_airport[airport_code]` (plusieurs à un, active)
   - `fact_flights[dest]` → `dim_airport[airport_code]` (plusieurs à un, **inactive**, utilisée avec `USERELATIONSHIP`)
   - `fact_flights[carrier]` → `dim_carrier[carrier_code]`
4. Marquer `dim_date` comme table de dates.

## Mesures DAX

```dax
Vols = COUNTROWS ( fact_flights )

Vols annulés = CALCULATE ( [Vols], fact_flights[cancelled] = 1 )

Taux d'annulation = DIVIDE ( [Vols annulés], [Vols] )

Vols opérés = CALCULATE ( [Vols], fact_flights[cancelled] = 0, fact_flights[diverted] = 0 )

Vols en retard = CALCULATE ( [Vols], fact_flights[is_delayed] = 1 )

Taux de ponctualité (OTP) = 1 - DIVIDE ( [Vols en retard], [Vols opérés] )

Retard moyen arrivée (min) =
    CALCULATE ( AVERAGE ( fact_flights[arr_delay] ), fact_flights[arr_delay] > 0 )

Minutes de retard météo = SUM ( fact_flights[weather_delay] )

Part retard météo =
    DIVIDE (
        [Minutes de retard météo],
        SUM ( fact_flights[carrier_delay] ) + SUM ( fact_flights[weather_delay] )
            + SUM ( fact_flights[nas_delay] ) + SUM ( fact_flights[security_delay] )
            + SUM ( fact_flights[late_aircraft_delay] )
    )

OTP mois précédent =
    CALCULATE ( [Taux de ponctualité (OTP)], DATEADD ( dim_date[flight_date], -1, MONTH ) )

Évolution OTP (pts) = ( [Taux de ponctualité (OTP)] - [OTP mois précédent] ) * 100

Vols à l'arrivée =
    CALCULATE ( [Vols], USERELATIONSHIP ( fact_flights[dest], dim_airport[airport_code] ) )

Journées anormales = CALCULATE ( COUNTROWS ( airport_day_anomalies ), airport_day_anomalies[is_anomaly] = 1 )

Précision du modèle =
    DIVIDE (
        CALCULATE ( COUNTROWS ( delay_predictions ),
                    delay_predictions[predicted_delayed] = 1, delay_predictions[actual_delayed] = 1 ),
        CALCULATE ( COUNTROWS ( delay_predictions ), delay_predictions[predicted_delayed] = 1 )
    )
```

## Pages proposées

1. **Vue d'ensemble** : cartes KPI (Vols, OTP, Taux d'annulation, Retard moyen), courbe de l'OTP par jour, barres de l'OTP par compagnie.
2. **Causes de retard** : barres empilées des minutes par cause et par compagnie, matrice heure × jour de la semaine colorée par taux de retard.
3. **Aéroports & anomalies** : carte ou barres par aéroport, nuage de points `mean_dep_delay` × `cancel_rate` coloré par `is_anomaly`, table des journées anormales avec `reason`.
4. **Modèle prédictif** : leaderboard des modèles, distribution de `delay_probability`, matrice de confusion (prédit × réel).
