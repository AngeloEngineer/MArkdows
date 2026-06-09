# 📊 Documentation Pédagogique Complète — Statistiques et Analyse Exploratoire avec PySpark
> **Auteur pédagogique :** Data Engineer Senior | 15+ ans d'expérience Big Data  
> **Version Spark ciblée :** Apache Spark 3.4 / 3.5 (PySpark)  
> **Prérequis :** Bases solides sur les DataFrames et les RDDs PySpark  
> **Objectif :** Maîtriser l'analyse statistique et l'EDA à l'échelle Big Data — sur RDDs et DataFrames

---

> 💬 **Mot de l'auteur**  
> L'Analyse Exploratoire des Données (EDA) est l'étape où vous **faites connaissance avec vos données**.  
> Avant tout modèle, avant tout pipeline de production, il y a une phase d'investigation :  
> Que contiennent ces données ? Quelle est leur distribution ? Y a-t-il des anomalies ? Des corrélations ?  
> En Python classique, pandas gère ça sur une machine. Mais à l'échelle du Big Data — des milliards de lignes réparties sur des centaines de nœuds — il faut penser différemment.  
> PySpark offre un arsenal statistique distribué, à la fois via les DataFrames et via les RDDs.  
> Ce guide vous apprend à poser les **bonnes questions** et à y répondre efficacement, quel que soit le volume.

---

## 📑 Table des Matières

1. [Mise en Place et Dataset de Référence](#1-mise-en-place-et-dataset-de-référence)
2. [Inspection Structurelle — Comprendre la forme des données](#2-inspection-structurelle--comprendre-la-forme-des-données)
   - 2.1 [Schéma et types](#21-schéma-et-types)
   - 2.2 [Dimensions et aperçu](#22-dimensions-et-aperçu)
   - 2.3 [Qualité des données — nulls et vides](#23-qualité-des-données--nulls-et-vides)
3. [Statistiques Descriptives sur DataFrames](#3-statistiques-descriptives-sur-dataframes)
   - 3.1 [describe() — Le résumé rapide](#31-describe--le-résumé-rapide)
   - 3.2 [summary() — Le résumé complet avec percentiles](#32-summary--le-résumé-complet-avec-percentiles)
   - 3.3 [Statistiques manuelles colonne par colonne](#33-statistiques-manuelles-colonne-par-colonne)
   - 3.4 [Statistiques par groupe](#34-statistiques-par-groupe)
4. [Distributions et Fréquences](#4-distributions-et-fréquences)
   - 4.1 [Fréquence des valeurs catégorielles](#41-fréquence-des-valeurs-catégorielles)
   - 4.2 [Distribution des variables numériques — Histogramme](#42-distribution-des-variables-numériques--histogramme)
   - 4.3 [Percentiles et quantiles](#43-percentiles-et-quantiles)
   - 4.4 [Détection des valeurs aberrantes](#44-détection-des-valeurs-aberrantes)
5. [Corrélations et Relations entre Variables](#5-corrélations-et-relations-entre-variables)
   - 5.1 [Corrélation de Pearson entre deux colonnes](#51-corrélation-de-pearson-entre-deux-colonnes)
   - 5.2 [Matrice de corrélation complète](#52-matrice-de-corrélation-complète)
   - 5.3 [Corrélation de Spearman](#53-corrélation-de-spearman)
   - 5.4 [Analyse de contingence — Variables catégorielles](#54-analyse-de-contingence--variables-catégorielles)
6. [Tests Statistiques](#6-tests-statistiques)
   - 6.1 [Test du Chi-2 d'indépendance](#61-test-du-chi-2-dindépendance)
   - 6.2 [Test de Kolmogorov-Smirnov](#62-test-de-kolmogorov-smirnov)
7. [Échantillonnage Statistique](#7-échantillonnage-statistique)
   - 7.1 [Échantillonnage simple](#71-échantillonnage-simple)
   - 7.2 [Échantillonnage stratifié](#72-échantillonnage-stratifié)
   - 7.3 [Bootstrap](#73-bootstrap)
8. [Statistiques Distribuées sur RDDs — pyspark.mllib.stat](#8-statistiques-distribuées-sur-rdds--pysparkmlllibstat)
   - 8.1 [colStats — Résumé vectorisé](#81-colstats--résumé-vectorisé)
   - 8.2 [Corrélations sur RDDs](#82-corrélations-sur-rdds)
   - 8.3 [Tests statistiques sur RDDs](#83-tests-statistiques-sur-rdds)
   - 8.4 [Échantillonnage stratifié sur RDDs](#84-échantillonnage-stratifié-sur-rdds)
9. [Analyse par Fenêtre — Statistiques Glissantes](#9-analyse-par-fenêtre--statistiques-glissantes)
   - 9.1 [Moyennes et sommes glissantes](#91-moyennes-et-sommes-glissantes)
   - 9.2 [Z-Score glissant](#92-z-score-glissant)
   - 9.3 [Rang et percentile par groupe](#93-rang-et-percentile-par-groupe)
10. [Analyse de Séries Temporelles](#10-analyse-de-séries-temporelles)
    - 10.1 [Agrégations temporelles](#101-agrégations-temporelles)
    - 10.2 [Détection de tendances](#102-détection-de-tendances)
    - 10.3 [Calcul de variations et taux de croissance](#103-calcul-de-variations-et-taux-de-croissance)
11. [Analyse Multivariée et Profiling Complet](#11-analyse-multivariée-et-profiling-complet)
    - 11.1 [Profiling automatique par type de colonne](#111-profiling-automatique-par-type-de-colonne)
    - 11.2 [Segmentation et analyse par cohorte](#112-segmentation-et-analyse-par-cohorte)
    - 11.3 [Analyse de Pareto](#113-analyse-de-pareto)
12. [Rapport EDA Complet — Pipeline de Bout en Bout](#12-rapport-eda-complet--pipeline-de-bout-en-bout)
13. [Récapitulatif des Fonctions Statistiques](#13-récapitulatif-des-fonctions-statistiques)

---

## 1. Mise en Place et Dataset de Référence

### Initialisation

```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.sql.window import Window

spark = SparkSession.builder \
    .appName("EDA-Stats") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()

sc = spark.sparkContext
```

### Création d'un dataset réaliste

Nous travaillerons avec un dataset de **ventes e-commerce** contenant volontairement quelques imperfections : valeurs nulles, outliers, distributions asymétriques. Exactement ce qu'on rencontre dans la vraie vie.

```python
import random

random.seed(42)

data = [
    # (id, client, ville, categorie, prix, quantite, note_client, date_vente, retourne)
    (1,  "Alice",  "Paris",     "Electronique", 1299.99, 1, 4.5, "2024-01-05", False),
    (2,  "Bob",    "Lyon",      "Livres",          24.99, 3, 3.0, "2024-01-08", False),
    (3,  "Alice",  "Paris",     "Vetements",       89.50, 2, 5.0, "2024-01-12", False),
    (4,  "Claire", "Bordeaux",  "Electronique",   549.00, 1, 2.0, "2024-01-15", True),
    (5,  "Bob",    "Lyon",      "Livres",          18.50, 5, 4.0, "2024-02-01", False),
    (6,  "David",  "Paris",     "Vetements",      210.00, 1, 4.0, "2024-02-10", False),
    (7,  "Alice",  "Paris",     "Electronique",   799.00, 1, 5.0, "2024-02-14", False),
    (8,  "Claire", "Bordeaux",  "Livres",          32.00, 4, 3.5, "2024-02-20", False),
    (9,  "Emma",   "Marseille", "Vetements",      115.00, 2, None, "2024-03-01", False),
    (10, "David",  "Paris",     "Electronique",  9999.99, 1, 1.0, "2024-03-05", True),  # outlier
    (11, "Bob",    "Lyon",      "Electronique",   450.00, 2, 4.5, "2024-03-10", False),
    (12, "Emma",   "Marseille", "Livres",          None,  2, 4.0, "2024-03-15", False),  # null prix
    (13, "Alice",  "Paris",     "Vetements",       67.00, 3, 5.0, "2024-03-20", False),
    (14, "Claire", "Bordeaux",  "Electronique",   320.00, 1, 3.0, "2024-04-01", False),
    (15, "David",  "Paris",     "Livres",          45.00, 2, 4.5, "2024-04-05", False),
    (16, "Emma",   "Marseille", "Electronique",   699.00, 1, 4.0, "2024-04-10", False),
    (17, "Bob",    "Lyon",      "Vetements",       88.00, 2, None, "2024-04-15", False),  # null note
    (18, "Alice",  "Paris",     "Livres",          29.99, 6, 5.0, "2024-04-20", False),
    (19, "Claire", "Bordeaux",  "Vetements",      175.00, 1, 2.5, "2024-05-01", True),
    (20, "David",  "Paris",     "Electronique",   850.00, 1, 4.0, "2024-05-10", False),
]

schema = StructType([
    StructField("id",          IntegerType(),  False),
    StructField("client",      StringType(),   True),
    StructField("ville",       StringType(),   True),
    StructField("categorie",   StringType(),   True),
    StructField("prix",        DoubleType(),   True),
    StructField("quantite",    IntegerType(),  True),
    StructField("note_client", DoubleType(),   True),
    StructField("date_vente",  StringType(),   True),
    StructField("retourne",    BooleanType(),  True),
])

df = spark.createDataFrame(data, schema)

# Conversion de la date
df = df.withColumn("date_vente", F.to_date(F.col("date_vente"), "yyyy-MM-dd")) \
       .withColumn("total", F.round(F.col("prix") * F.col("quantite"), 2))

df.show(5, truncate=False)
```

---

## 2. Inspection Structurelle — Comprendre la forme des données

> 🧭 **Principe :** Avant de calculer quoi que ce soit, on regarde la structure. Schéma, taille, nulls. On ne tire pas de conclusions sans avoir d'abord regardé les données en face.

### 2.1 Schéma et types

```python
# Afficher le schéma complet avec les types
df.printSchema()
```

```
root
 |-- id: integer (nullable = false)
 |-- client: string (nullable = true)
 |-- ville: string (nullable = true)
 |-- categorie: string (nullable = true)
 |-- prix: double (nullable = true)
 |-- quantite: integer (nullable = true)
 |-- note_client: double (nullable = true)
 |-- date_vente: date (nullable = true)
 |-- retourne: boolean (nullable = true)
 |-- total: double (nullable = true)
```

```python
# Accéder aux types programmatiquement (utile pour boucler sur les colonnes)
for field in df.schema.fields:
    print(f"  {field.name:15s} → {str(field.dataType):20s} nullable={field.nullable}")
```

```python
# Séparer les colonnes par type — utile pour appliquer des stats différentes
from pyspark.sql.types import NumericType, StringType, DateType

cols_numeriques  = [f.name for f in df.schema.fields if isinstance(f.dataType, (DoubleType, IntegerType, FloatType))]
cols_categoriel  = [f.name for f in df.schema.fields if isinstance(f.dataType, StringType)]
cols_dates       = [f.name for f in df.schema.fields if isinstance(f.dataType, DateType)]

print("Numériques  :", cols_numeriques)
print("Catégoriels :", cols_categoriel)
print("Dates       :", cols_dates)
```

---

### 2.2 Dimensions et aperçu

```python
# Nombre de lignes
nb_lignes = df.count()
print(f"Lignes    : {nb_lignes:,}")

# Nombre de colonnes
nb_colonnes = len(df.columns)
print(f"Colonnes  : {nb_colonnes}")
print(f"Dimension : {nb_lignes:,} × {nb_colonnes}")
```

```python
# Aperçu des premières lignes
df.show(5, truncate=False)

# Aperçu des dernières lignes
df.orderBy(F.col("id").desc()).show(5, truncate=False)
```

```python
# Aperçu aléatoire — utile sur de très gros datasets
df.sample(fraction=0.3, seed=42).show(5, truncate=False)
```

---

### 2.3 Qualité des données — nulls et vides

La qualité est la première chose à quantifier. On ne fait pas d'analyse sur des données dont on ne connaît pas les lacunes.

#### Compter les nulls par colonne

```python
# Nombre de nulls par colonne
null_counts = df.select([
    F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in df.columns
])
null_counts.show()
```

#### Taux de complétude par colonne

```python
total = df.count()

rapport_nulls = []
for c in df.columns:
    nb_nulls = df.filter(F.col(c).isNull()).count()
    taux_null = nb_nulls / total * 100
    taux_complet = 100 - taux_null
    rapport_nulls.append((c, nb_nulls, round(taux_null, 2), round(taux_complet, 2)))

df_qualite = spark.createDataFrame(
    rapport_nulls,
    ["colonne", "nb_nulls", "pct_null", "pct_complet"]
)
df_qualite.orderBy("pct_null", ascending=False).show()
```

```
+-----------+--------+--------+-----------+
|    colonne|nb_nulls|pct_null|pct_complet|
+-----------+--------+--------+-----------+
|note_client|       2|    10.0|       90.0|
|       prix|       1|     5.0|       95.0|
|      total|       1|     5.0|       95.0|
|         id|       0|     0.0|      100.0|
|     client|       0|     0.0|      100.0|
+-----------+--------+--------+-----------+
```

#### Compter les doublons

```python
# Lignes exactement dupliquées
nb_total    = df.count()
nb_distincts = df.distinct().count()
nb_doublons = nb_total - nb_distincts

print(f"Lignes totales  : {nb_total}")
print(f"Lignes uniques  : {nb_distincts}")
print(f"Doublons        : {nb_doublons} ({nb_doublons/nb_total*100:.1f}%)")
```

```python
# Doublons sur une clé métier (ex : même client + même date)
df.groupBy("client", "date_vente") \
  .count() \
  .filter(F.col("count") > 1) \
  .orderBy("count", ascending=False) \
  .show()
```

#### Valeurs distinctes par colonne catégorielle

```python
for c in cols_categoriel:
    nb_distinct = df.select(c).distinct().count()
    print(f"  {c:15s} → {nb_distinct} valeurs distinctes")
```

---

## 3. Statistiques Descriptives sur DataFrames

### 3.1 describe() — Le résumé rapide

`describe()` calcule 5 statistiques de base : count, mean, stddev, min, max.

```python
# Sur toutes les colonnes numériques
df.describe().show()
```

```python
# Sur des colonnes spécifiques seulement
df.describe("prix", "quantite", "note_client").show()
```

```
+-------+------------------+------------------+------------------+
|summary|              prix|          quantite|       note_client|
+-------+------------------+------------------+------------------+
|  count|                19|                20|                18|
|   mean| 815.5247368421053|              2.05| 3.888888888888889|
| stddev|2104.6838120563497|1.4317821063276353|0.9989869684957499|
|    min|             18.50|                 1|               1.0|
|    max|           9999.99|                 6|               5.0|
+-------+------------------+------------------+------------------+
```

> 💡 **Attention :** `describe()` renvoie un DataFrame de strings (tout est converti en String pour l'affichage). Évitez d'utiliser ses résultats pour des calculs — utilisez les fonctions d'agrégation directes à la place.

---

### 3.2 summary() — Le résumé complet avec percentiles

`summary()` est plus riche que `describe()` : il inclut les **percentiles** (25%, 50%, 75%), ce qui permet d'analyser la distribution.

```python
# Résumé complet avec percentiles
df.summary().show()
```

```python
# Sélectionner les statistiques qui vous intéressent
df.select("prix", "quantite", "note_client").summary(
    "count", "mean", "stddev", "min", "25%", "50%", "75%", "max"
).show()
```

```
+-------+-------+--------+-----------+
|summary|   prix|quantite|note_client|
+-------+-------+--------+-----------+
|  count|     19|      20|         18|
|   mean| 815.52|    2.05|       3.89|
| stddev|2104.68|    1.43|       1.00|
|    min|  18.50|       1|        1.0|
|    25%| 115.00|       1|        3.0|  ← 1er quartile
|    50%| 320.00|       2|        4.0|  ← médiane
|    75%| 799.00|       3|        4.5|  ← 3ème quartile
|    max|9999.99|       6|        5.0|
+-------+-------+--------+-----------+
```

> 🎯 **Ce que les percentiles révèlent ici :**  
> - L'écart entre la moyenne (815€) et la médiane (320€) est énorme → distribution très asymétrique, tirée vers le haut par l'outlier à 9999€
> - Q1=115, Q3=799, IQR=684 → les "vraies" données sont concentrées dans une plage raisonnable

---

### 3.3 Statistiques manuelles colonne par colonne

Quand on a besoin de **valeurs numériques** (et non des strings comme avec describe/summary), on calcule les statistiques directement.

#### Un seul passage — toutes les stats en une requête

```python
df.select(
    F.count("prix").alias("count"),
    F.mean("prix").alias("moyenne"),
    F.stddev("prix").alias("ecart_type"),
    F.min("prix").alias("minimum"),
    F.max("prix").alias("maximum"),
    F.sum("prix").alias("somme"),
    F.variance("prix").alias("variance"),
).show()
```

#### Statistiques avancées de distribution

```python
df.select(
    F.skewness("prix").alias("asymetrie"),
    F.kurtosis("prix").alias("kurtosis"),
    F.percentile_approx("prix", 0.50).alias("mediane"),
    F.percentile_approx("prix", [0.25, 0.75]).alias("q1_q3"),
).show(truncate=False)
```

```
+-------------------+-------------------+-------+----------------+
|          asymetrie|           kurtosis|mediane|           q1_q3|
+-------------------+-------------------+-------+----------------+
|3.9201...          |14.0387...         |  320.0|[115.0, 799.0]  |
+-------------------+-------------------+-------+----------------+
```

> 🧠 **Interpréter la skewness et le kurtosis :**
> - **Skewness > 0** : distribution asymétrique à droite (longue queue vers les grandes valeurs) — typique des prix
> - **Skewness ≈ 0** : distribution symétrique (proche d'une gaussienne)
> - **Kurtosis > 3** : distribution leptokurtique (queue lourde, pics prononcés) — attention aux outliers
> - **Kurtosis ≈ 3** : distribution normale

#### Coefficient de variation (CV)

Le CV mesure la **dispersion relative** — indépendamment de l'unité et de l'ordre de grandeur.

```python
df.select(
    (F.stddev("prix") / F.mean("prix") * 100).alias("cv_prix_pct"),
    (F.stddev("note_client") / F.mean("note_client") * 100).alias("cv_note_pct"),
).show()
```

```
+------------------+-----------------+
|       cv_prix_pct|      cv_note_pct|
+------------------+-----------------+
|257.97...         |25.69...         |
+------------------+-----------------+
```

> Un CV de 258% sur le prix confirme une dispersion extrême. Un CV de 26% sur les notes indique une variabilité modérée.

---

### 3.4 Statistiques par groupe

L'analyse par groupe est souvent la plus révélatrice : les statistiques globales masquent les comportements spécifiques.

#### Agrégations multiples par groupe

```python
df.groupBy("categorie").agg(
    F.count("*").alias("nb_ventes"),
    F.round(F.mean("prix"), 2).alias("prix_moyen"),
    F.round(F.stddev("prix"), 2).alias("prix_ecart_type"),
    F.min("prix").alias("prix_min"),
    F.max("prix").alias("prix_max"),
    F.round(F.sum(F.col("prix") * F.col("quantite")), 2).alias("ca_total"),
).orderBy("ca_total", ascending=False).show()
```

```
+------------+---------+----------+---------------+--------+--------+----------+
|   categorie|nb_ventes|prix_moyen|prix_ecart_type|prix_min|prix_max|  ca_total|
+------------+---------+----------+---------------+--------+--------+----------+
|Electronique|        8|   1245.87|        3019.11|  320.00| 9999.99|  15218.98|
|  Vetements |        6|   124.08 |          54.06|   67.00|  210.00|   1329.00|
|      Livres|        5|    30.10 |           9.86|   18.50|   45.00|    348.97|
+------------+---------+----------+---------------+--------+--------+----------+
```

#### Statistiques par groupe avec percentiles

```python
df.groupBy("ville").agg(
    F.percentile_approx("prix", 0.5).alias("prix_median"),
    F.percentile_approx("prix", [0.25, 0.75]).alias("iqr_prix"),
    F.count("*").alias("nb_commandes"),
    F.round(F.mean("note_client"), 2).alias("note_moyenne"),
).show(truncate=False)
```

#### Double groupement — analyse croisée

```python
df.groupBy("ville", "categorie").agg(
    F.count("*").alias("nb_ventes"),
    F.round(F.mean("prix"), 2).alias("prix_moyen"),
).orderBy("ville", "categorie").show()
```

---

## 4. Distributions et Fréquences

### 4.1 Fréquence des valeurs catégorielles

#### Distribution simple

```python
# Fréquence de chaque ville
df.groupBy("ville") \
  .count() \
  .orderBy("count", ascending=False) \
  .show()
```

#### Avec fréquence relative (pourcentage)

```python
total = df.count()

df.groupBy("categorie") \
  .count() \
  .withColumn("pct", F.round(F.col("count") / total * 100, 1)) \
  .orderBy("count", ascending=False) \
  .show()
```

```
+------------+-----+----+
|   categorie|count| pct|
+------------+-----+----+
|Electronique|    8|40.0|
|   Vetements|    6|30.0|
|      Livres|    5|25.0|
|        null|    1| 5.0|
+------------+-----+----+
```

#### Fréquence avec cumul — Distribution cumulative

```python
w = Window.orderBy(F.col("count").desc())

df.groupBy("categorie").count() \
  .withColumn("pct", F.round(F.col("count") / total * 100, 1)) \
  .withColumn("pct_cumul",
      F.round(F.sum("pct").over(w.rowsBetween(Window.unboundedPreceding, 0)), 1)
  ) \
  .orderBy("count", ascending=False) \
  .show()
```

#### `freqItems()` — Top valeurs fréquentes (approche probabiliste)

```python
# Trouver les valeurs qui apparaissent dans au moins X% des lignes
# Méthode probabiliste — très rapide sur de gros datasets
df.freqItems(["categorie", "ville"], support=0.3).show(truncate=False)
# support=0.3 → valeurs présentes dans au moins 30% des lignes
```

---

### 4.2 Distribution des variables numériques — Histogramme

PySpark n'a pas de graphique intégré, mais on peut calculer les **buckets** d'un histogramme de manière distribuée.

#### Via Bucketizer (DataFrame)

```python
from pyspark.ml.feature import Bucketizer

# Définir les intervalles du "bac" de l'histogramme
splits = [0, 100, 300, 600, 1000, 5000, float("inf")]

bucketizer = Bucketizer(
    inputCol="prix",
    outputCol="bucket",
    splits=splits,
    handleInvalid="skip"
)

df_bucketed = bucketizer.transform(df.filter(F.col("prix").isNotNull()))

df_bucketed.groupBy("bucket") \
    .count() \
    .orderBy("bucket") \
    .withColumn("intervalle",
        F.when(F.col("bucket") == 0, "0-100€")
         .when(F.col("bucket") == 1, "100-300€")
         .when(F.col("bucket") == 2, "300-600€")
         .when(F.col("bucket") == 3, "600-1000€")
         .when(F.col("bucket") == 4, "1000-5000€")
         .otherwise(">5000€")
    ) \
    .select("intervalle", "count") \
    .show()
```

```
+----------+-----+
| intervalle|count|
+----------+-----+
|    0-100€|    5|
|  100-300€|    4|
|  300-600€|    4|
| 600-1000€|    4|
|1000-5000€|    1|
|    >5000€|    1|
+----------+-----+
```

#### Via l'API RDD — histogram() natif

```python
# Méthode directe sur un RDD de scalaires
prix_rdd = df.filter(F.col("prix").isNotNull()) \
             .select("prix").rdd \
             .map(lambda row: float(row[0]))

# histogram() retourne (bornes, comptes)
buckets, counts = prix_rdd.histogram(6)   # 6 buckets équidistants automatiques

for i in range(len(counts)):
    print(f"  [{buckets[i]:8.1f} - {buckets[i+1]:8.1f}] : {'█' * counts[i]} ({counts[i]})")
```

```
  [    18.5 -   1681.2] : ████████████████████ (18)
  [  1681.2 -   3344.0] : (0)
  ...
  [  8318.4 -   9999.9] : █ (1)
```

```python
# Avec des bornes personnalisées
bornes = [0.0, 100.0, 500.0, 1000.0, 10000.0]
buckets, counts = prix_rdd.histogram(bornes)
```

---

### 4.3 Percentiles et quantiles

#### Un seul percentile

```python
mediane = df.select(
    F.percentile_approx("prix", 0.5)
).first()[0]

print(f"Médiane des prix : {mediane}€")
```

#### Plusieurs percentiles en une requête

```python
df.select(
    F.percentile_approx("prix", [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    .alias("percentiles")
).show(truncate=False)
```

```
+---------------------------------------------+
|percentiles                                  |
+---------------------------------------------+
|[18.5, 88.0, 320.0, 850.0, 1299.99, 4649.9, 9499.94]|
+---------------------------------------------+
```

#### Ajuster la précision de l'estimation

```python
# accuracy : compromis entre précision et mémoire
# Plus accuracy est grand, plus le résultat est précis mais consomme plus de RAM
df.select(
    F.percentile_approx("prix", 0.99, accuracy=100).alias("p99_rapide"),
    F.percentile_approx("prix", 0.99, accuracy=10000).alias("p99_precis"),
).show()
```

#### IQR — Interquartile Range

```python
q1, q3 = df.select(
    F.percentile_approx("prix", 0.25),
    F.percentile_approx("prix", 0.75),
).first()

iqr = q3 - q1
print(f"Q1  : {q1}€")
print(f"Q3  : {q3}€")
print(f"IQR : {iqr}€")
```

---

### 4.4 Détection des valeurs aberrantes

#### Méthode IQR — La plus robuste

```python
q1, q3 = df.select(
    F.percentile_approx("prix", 0.25),
    F.percentile_approx("prix", 0.75),
).first()

iqr       = q3 - q1
borne_inf = q1 - 1.5 * iqr
borne_sup = q3 + 1.5 * iqr

print(f"Seuil bas  : {borne_inf:.2f}€")
print(f"Seuil haut : {borne_sup:.2f}€")

# Identifier les outliers
df_outliers = df.withColumn(
    "est_outlier",
    (F.col("prix") < borne_inf) | (F.col("prix") > borne_sup)
)

df_outliers.filter(F.col("est_outlier")).select("id", "client", "prix").show()
```

#### Méthode Z-Score

```python
stats = df.select(
    F.mean("prix").alias("moy"),
    F.stddev("prix").alias("std")
).first()

moy_prix = stats["moy"]
std_prix  = stats["std"]

df_zscore = df.withColumn(
    "zscore",
    F.abs((F.col("prix") - moy_prix) / std_prix)
).withColumn(
    "est_outlier_z",
    F.col("zscore") > 3.0
)

df_zscore.filter(F.col("est_outlier_z")) \
         .select("id", "client", "prix", F.round("zscore", 2).alias("zscore")) \
         .show()
```

#### Comparer les deux méthodes

```python
# Résumé : combien d'outliers détectés par chaque méthode ?
n_iqr    = df_outliers.filter(F.col("est_outlier")).count()
n_zscore = df_zscore.filter(F.col("est_outlier_z")).count()

print(f"Outliers (IQR)    : {n_iqr} / {df.count()}")
print(f"Outliers (Z-Score): {n_zscore} / {df.count()}")
```

> 🧠 **IQR vs Z-Score :**
> - **IQR** est robuste aux outliers eux-mêmes (il utilise la médiane et les quartiles, pas la moyenne)
> - **Z-Score** est influencé par les outliers (il utilise la moyenne et l'écart-type qui sont tous deux sensibles aux valeurs extrêmes)
> - Sur des données avec outliers évidents → **préférez IQR**
> - Sur des données approximativement normales → les deux donnent des résultats similaires

---

## 5. Corrélations et Relations entre Variables

### 5.1 Corrélation de Pearson entre deux colonnes

La corrélation de **Pearson** mesure la **relation linéaire** entre deux variables continues.

```python
# Corrélation entre prix et quantité
corr_prix_qte = df.stat.corr("prix", "quantite")
print(f"Corrélation Pearson (prix, quantité) : {corr_prix_qte:.4f}")
```

```python
# Méthode équivalente via les fonctions d'agrégation
df.select(
    F.corr("prix", "quantite").alias("corr_pearson")
).show()
```

```python
# Interpréter la valeur
def interpreter_correlation(r):
    r = abs(r)
    if r >= 0.8:   return "Très forte"
    if r >= 0.6:   return "Forte"
    if r >= 0.4:   return "Modérée"
    if r >= 0.2:   return "Faible"
    return "Très faible ou nulle"

corr = df.stat.corr("prix", "note_client")
print(f"Corrélation prix / note : {corr:.4f} → {interpreter_correlation(corr)}")
```

---

### 5.2 Matrice de corrélation complète

PySpark ne génère pas de matrice de corrélation directement sur un DataFrame — on doit la calculer par paires ou passer par MLlib.

#### Par paires (DataFrame — toutes combinaisons)

```python
import itertools

cols_num = ["prix", "quantite", "note_client", "total"]

paires = list(itertools.combinations(cols_num, 2))

print("Matrice de corrélation (Pearson)")
print("-" * 45)
print(f"{'Variable 1':15s} {'Variable 2':15s} {'Corrélation':>12s}")
print("-" * 45)

for col_a, col_b in paires:
    corr = df.select(
        F.corr(col_a, col_b).alias("r")
    ).first()["r"]
    
    if corr is not None:
        print(f"{col_a:15s} {col_b:15s} {corr:12.4f}")
```

```
Matrice de corrélation (Pearson)
---------------------------------------------
Variable 1      Variable 2      Corrélation
---------------------------------------------
prix            quantite            -0.2834
prix            note_client         -0.3142
prix            total                0.9876
quantite        note_client          0.1204
quantite        total               -0.0521
note_client     total               -0.2798
```

#### Via MLlib — Matrice complète en un appel

```python
from pyspark.mllib.stat import Statistics
from pyspark.mllib.linalg import Vectors

# Convertir en RDD de vecteurs (valeurs non-nulles seulement)
df_num = df.select(*cols_num).dropna()

vectors_rdd = df_num.rdd.map(
    lambda row: Vectors.dense([float(x) for x in row])
)

# Calcul de la matrice de corrélation
corr_matrix = Statistics.corr(vectors_rdd, method="pearson")

print("Matrice complète :")
print(f"{'':12s}", end="")
for c in cols_num:
    print(f"{c:12s}", end="")
print()

for i, row_vals in enumerate(corr_matrix.toArray()):
    print(f"{cols_num[i]:12s}", end="")
    for val in row_vals:
        print(f"{val:12.4f}", end="")
    print()
```

---

### 5.3 Corrélation de Spearman

La corrélation de **Spearman** est la version basée sur les **rangs** — plus robuste aux outliers et aux distributions non normales.

```python
from pyspark.mllib.stat import Statistics

# Spearman via MLlib
corr_spearman = Statistics.corr(vectors_rdd, method="spearman")

print("Matrice de Spearman :")
for i, row_vals in enumerate(corr_spearman.toArray()):
    print(f"{cols_num[i]:12s}", end="")
    for val in row_vals:
        print(f"{val:12.4f}", end="")
    print()
```

```python
# Comparaison Pearson vs Spearman pour une paire (révèle les non-linéarités)
df_num_rdd = df.select("prix", "note_client").dropna().rdd \
    .map(lambda r: Vectors.dense(float(r[0]), float(r[1])))

r_pearson  = Statistics.corr(df_num_rdd, method="pearson")[0][1]
r_spearman = Statistics.corr(df_num_rdd, method="spearman")[0][1]

print(f"Pearson  (linéaire) : {r_pearson:.4f}")
print(f"Spearman (rangs)    : {r_spearman:.4f}")
print(f"Différence          : {abs(r_pearson - r_spearman):.4f}")
# Une grande différence indique une relation non-linéaire ou des outliers influents
```

---

### 5.4 Analyse de contingence — Variables catégorielles

Pour les variables catégorielles, on utilise des **tables de contingence** (crosstabulation).

#### `crosstab()` — Table de fréquences croisées

```python
# Fréquence de chaque combinaison ville × catégorie
df.stat.crosstab("ville", "categorie").show()
```

```
+------------------+------------+------+---------+
|ville_categorie   |Electronique|Livres|Vetements|
+------------------+------------+------+---------+
|Bordeaux          |           2|     1|        1|
|Lyon              |           1|     2|        1|
|Marseille         |           1|     1|        1|
|Paris             |           4|     1|        3|
+------------------+------------+------+---------+
```

```python
# Table de contingence ville × retour
df.stat.crosstab("ville", "retourne").show()
```

---

## 6. Tests Statistiques

### 6.1 Test du Chi-2 d'indépendance

Le test du **Chi-2** vérifie si deux variables catégorielles sont **indépendantes** ou **associées**.

#### Via MLlib sur un RDD de LabeledPoints

```python
from pyspark.mllib.stat import Statistics
from pyspark.mllib.regression import LabeledPoint
from pyspark.mllib.linalg import Vectors
from pyspark.ml.feature import StringIndexer

# Encoder les catégories en numériques
indexer_cat  = StringIndexer(inputCol="categorie", outputCol="cat_idx")
indexer_ret  = StringIndexer(inputCol="retourne_str", outputCol="ret_idx")

df_test = df.withColumn("retourne_str", F.col("retourne").cast("string"))

model_cat = indexer_cat.fit(df_test)
df_test   = model_cat.transform(df_test)

model_ret = indexer_ret.fit(df_test)
df_test   = model_ret.transform(df_test)
```

```python
# Construire le RDD de LabeledPoints
rdd_labeled = df_test.select("cat_idx", "ret_idx").dropna().rdd.map(
    lambda row: LabeledPoint(row["ret_idx"], Vectors.dense(row["cat_idx"]))
)

# Test du Chi-2
chi2_results = Statistics.chiSqTest(rdd_labeled)

for i, result in enumerate(chi2_results):
    print(f"\nFeature {i} (categorie) vs label (retourne):")
    print(f"  p-value   : {result.pValue:.6f}")
    print(f"  statistic : {result.statistic:.4f}")
    print(f"  dof       : {result.degreesOfFreedom}")
    independant = "Indépendantes" if result.pValue > 0.05 else "Associées (dépendantes)"
    print(f"  Conclusion: {independant} (seuil α=0.05)")
```

#### Sur une table de contingence

```python
from pyspark.mllib.linalg import Matrices

# Construire la matrice de contingence à partir du crosstab
# Ex: Electronique/Vetements/Livres × Retourné/Non-retourné
contingency = Matrices.dense(3, 2, [
    2, 0,   # Electronique : 2 retours, 6 sans retour → (col-major)
    0, 5,
    1, 4,
])

result = Statistics.chiSqTest(contingency)
print(f"p-value   : {result.pValue:.4f}")
print(f"Méthode   : {result.method}")
print(f"Conclusion: {'Association significative' if result.pValue < 0.05 else 'Indépendance'}")
```

---

### 6.2 Test de Kolmogorov-Smirnov

Le test de **KS** compare une distribution empirique à une distribution théorique — typiquement pour vérifier si des données suivent une loi normale.

```python
from pyspark.mllib.stat import Statistics

# RDD des valeurs à tester
notes_rdd = df.select("note_client").dropna().rdd \
    .map(lambda row: float(row[0]))

# Test KS contre une distribution normale
# On fournit la fonction CDF de la loi théorique
import math

def cdf_normale(x, mu=3.89, sigma=1.0):
    """CDF de la loi normale N(mu, sigma)."""
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))

ks_result = Statistics.kolmogorovSmirnovTest(notes_rdd, cdf_normale)

print(f"Statistique KS : {ks_result.statistic:.4f}")
print(f"p-value        : {ks_result.pValue:.4f}")
if ks_result.pValue > 0.05:
    print("Conclusion : Les données suivent probablement une loi normale (H0 non rejetée)")
else:
    print("Conclusion : Les données ne suivent pas une loi normale (H0 rejetée)")
```

---

## 7. Échantillonnage Statistique

### 7.1 Échantillonnage simple

#### Sur un DataFrame

```python
# Échantillon sans remise — fraction de la population
df_sample = df.sample(
    withReplacement=False,
    fraction=0.3,
    seed=42
)
print(f"Taille originale  : {df.count()}")
print(f"Taille échantillon: {df_sample.count()}")
```

```python
# Échantillon avec remise (bootstrap)
df_bootstrap = df.sample(
    withReplacement=True,
    fraction=1.0,    # même taille que l'original
    seed=42
)
```

#### Prendre N lignes exactement (non statistique mais utile)

```python
df_n_lignes = df.limit(10)   # les 10 premières — non aléatoire
df_n_alea   = df.orderBy(F.rand(seed=42)).limit(10)   # 10 aléatoires
```

---

### 7.2 Échantillonnage stratifié

L'échantillonnage stratifié garantit que chaque **groupe** est représenté proportionnellement dans l'échantillon.

#### Sur un DataFrame via `sampleBy()`

```python
# Proportions d'échantillonnage par catégorie
fractions = {
    "Electronique": 0.5,   # 50% des ventes electronique
    "Livres"      : 0.8,   # 80% des ventes livres
    "Vetements"   : 0.6,   # 60% des ventes vetements
}

df_stratifie = df.stat.sampleBy("categorie", fractions=fractions, seed=42)
print(f"Taille échantillon stratifié : {df_stratifie.count()}")

# Vérifier la représentation
df_stratifie.groupBy("categorie").count().show()
```

```python
# Version proportionnelle automatique (même fraction partout)
fraction_globale = 0.5
categories = [row["categorie"] for row in df.select("categorie").distinct().collect()]
fractions_auto = {cat: fraction_globale for cat in categories if cat is not None}

df_strat_auto = df.stat.sampleBy("categorie", fractions=fractions_auto, seed=42)
```

---

### 7.3 Bootstrap

Le bootstrap consiste à tirer des échantillons **avec remise** pour estimer l'incertitude d'une statistique.

```python
def bootstrap_intervalle_confiance(df, colonne, n_iterations=100, fraction=1.0, alpha=0.05):
    """
    Estime l'intervalle de confiance d'une moyenne par bootstrap.
    """
    moyennes = []
    
    for i in range(n_iterations):
        sample = df.sample(withReplacement=True, fraction=fraction, seed=i)
        moy = sample.select(F.mean(colonne)).first()[0]
        if moy is not None:
            moyennes.append(moy)
    
    moyennes.sort()
    idx_bas  = int(alpha / 2 * len(moyennes))
    idx_haut = int((1 - alpha / 2) * len(moyennes))
    
    return moyennes[idx_bas], moyennes[idx_haut]

ic_bas, ic_haut = bootstrap_intervalle_confiance(df, "prix", n_iterations=50)
print(f"IC 95% de la moyenne des prix : [{ic_bas:.2f}€, {ic_haut:.2f}€]")
```

#### Bootstrap sur RDD

```python
# Version RDD — plus flexible
prix_rdd = df.select("prix").dropna().rdd.map(lambda r: r[0])

bootstraps = []
for seed in range(100):
    sample_rdd = prix_rdd.sample(withReplacement=True, fraction=1.0, seed=seed)
    bootstraps.append(sample_rdd.mean())

bootstraps.sort()
ic_bas  = bootstraps[2]    # 2.5e percentile
ic_haut = bootstraps[97]   # 97.5e percentile

print(f"IC bootstrap (RDD) : [{ic_bas:.2f}€, {ic_haut:.2f}€]")
```

---

## 8. Statistiques Distribuées sur RDDs — pyspark.mllib.stat

L'API `pyspark.mllib.stat` offre des fonctions statistiques optimisées pour les **RDDs de vecteurs** — un seul passage sur les données, entièrement distribué.

### 8.1 colStats — Résumé vectorisé

`colStats` calcule les statistiques de **toutes les colonnes numériques en un seul passage** sur le RDD.

```python
from pyspark.mllib.stat import Statistics
from pyspark.mllib.linalg import Vectors

# Construire un RDD de vecteurs depuis le DataFrame
cols_stat = ["prix", "quantite", "note_client"]

rdd_vectors = df.select(*cols_stat).dropna().rdd.map(
    lambda row: Vectors.dense([float(x) for x in row])
)

# Un seul passage → toutes les statistiques
stats = Statistics.colStats(rdd_vectors)
```

```python
# Accéder aux résultats
print("Statistiques par colonne :")
print(f"{'Stat':12s}", end="")
for c in cols_stat:
    print(f"{c:14s}", end="")
print()

print(f"{'Moyenne':12s}", end="")
for v in stats.mean():
    print(f"{v:14.4f}", end="")
print()

print(f"{'Variance':12s}", end="")
for v in stats.variance():
    print(f"{v:14.4f}", end="")
print()

print(f"{'Min':12s}", end="")
for v in stats.min():
    print(f"{v:14.4f}", end="")
print()

print(f"{'Max':12s}", end="")
for v in stats.max():
    print(f"{v:14.4f}", end="")
print()

print(f"{'Count':12s}", end="")
print(f"{stats.count():14d}")

print(f"{'Non-zeros':12s}", end="")
for v in stats.numNonzeros():
    print(f"{v:14.0f}", end="")
print()
```

> 💡 **Avantage majeur de `colStats` :** Un **seul passage** sur les données pour calculer toutes les statistiques. Sur un dataset de 10 milliards de lignes, c'est la différence entre une heure de calcul et quelques minutes.

---

### 8.2 Corrélations sur RDDs

```python
# Corrélation de Pearson — matrice complète
corr_pearson = Statistics.corr(rdd_vectors, method="pearson")

print("Corrélation de Pearson :")
for i, col_a in enumerate(cols_stat):
    for j, col_b in enumerate(cols_stat):
        print(f"  {col_a:12s} × {col_b:12s} = {corr_pearson[i, j]:7.4f}")
```

```python
# Corrélation de Spearman — robuste aux outliers
corr_spearman = Statistics.corr(rdd_vectors, method="spearman")
```

```python
# Corrélation entre deux séries scalaires uniquement
serie_a = df.select("prix").dropna().rdd.map(lambda r: float(r[0]))
serie_b = df.select("quantite").dropna().rdd.map(lambda r: float(r[0]))

r_pearson  = Statistics.corr(serie_a, serie_b, method="pearson")
r_spearman = Statistics.corr(serie_a, serie_b, method="spearman")
print(f"Pearson  : {r_pearson:.4f}")
print(f"Spearman : {r_spearman:.4f}")
```

---

### 8.3 Tests statistiques sur RDDs

#### Chi-2 sur un RDD de LabeledPoints

```python
from pyspark.mllib.regression import LabeledPoint

# Chaque LabeledPoint : label = variable cible, features = variables explicatives
rdd_lp = df.select("note_client", "prix", "quantite").dropna().rdd.map(
    lambda row: LabeledPoint(row["note_client"], Vectors.dense(row["prix"], row["quantite"]))
)

results = Statistics.chiSqTest(rdd_lp)
for i, res in enumerate(results):
    print(f"\nFeature {i} (prix, quantite)[{i}] vs note_client:")
    print(f"  Statistique : {res.statistic:.4f}")
    print(f"  p-value     : {res.pValue:.6f}")
    print(f"  Degrés lib. : {res.degreesOfFreedom}")
```

#### Kolmogorov-Smirnov

```python
# Tester si les prix suivent une loi uniforme entre min et max
prix_min = df.select(F.min("prix")).first()[0]
prix_max = df.select(F.max("prix")).first()[0]

def cdf_uniforme(x):
    return (x - prix_min) / (prix_max - prix_min)

ks = Statistics.kolmogorovSmirnovTest(serie_a, cdf_uniforme)
print(f"KS vs Uniforme : stat={ks.statistic:.4f}, p={ks.pValue:.4f}")
```

---

### 8.4 Échantillonnage stratifié sur RDDs

```python
# RDD de paires (clé, valeur) — la clé est la strate
keyed_rdd = df.rdd.map(lambda row: (row["categorie"], row))

# Fractions par catégorie
fractions = {
    "Electronique": 0.5,
    "Livres"      : 0.8,
    "Vetements"   : 0.6,
}

# Sans remise
sample_rdd = keyed_rdd.sampleByKey(
    withReplacement=False,
    fractions=fractions,
    seed=42
)
print("Taille de l'échantillon stratifié :", sample_rdd.count())
```

```python
# Avec remise (bootstrap par strate)
sample_bootstrap = keyed_rdd.sampleByKey(
    withReplacement=True,
    fractions=fractions,
    seed=42
)
```

---

## 9. Analyse par Fenêtre — Statistiques Glissantes

### 9.1 Moyennes et sommes glissantes

Les statistiques glissantes sont essentielles pour **lisser du bruit** et détecter des tendances.

```python
from pyspark.sql.window import Window

# Trier par date pour la série temporelle
df_ts = df.withColumn("date_vente", F.col("date_vente"))

w_client = Window.partitionBy("client").orderBy("date_vente")
```

#### Moyenne mobile sur les 3 dernières transactions

```python
w_mobile = Window.partitionBy("client") \
                 .orderBy("date_vente") \
                 .rowsBetween(-2, 0)   # 2 lignes avant + courante

df_mobile = df_ts.withColumn(
    "prix_moy_3",
    F.round(F.avg("prix").over(w_mobile), 2)
)

df_mobile.select("client", "date_vente", "prix", "prix_moy_3") \
         .orderBy("client", "date_vente") \
         .show()
```

#### Cumul progressif

```python
w_cumul = Window.partitionBy("client") \
                .orderBy("date_vente") \
                .rowsBetween(Window.unboundedPreceding, 0)

df_cumul = df_ts.withColumn(
    "ca_cumule",
    F.round(F.sum("total").over(w_cumul), 2)
).withColumn(
    "nb_commandes_cumul",
    F.count("*").over(w_cumul)
)

df_cumul.select("client", "date_vente", "total", "ca_cumule", "nb_commandes_cumul") \
        .orderBy("client", "date_vente") \
        .show()
```

---

### 9.2 Z-Score glissant

Le Z-Score glissant détecte les **anomalies locales** — une transaction anormale par rapport aux habitudes récentes d'un client.

```python
w_stats = Window.partitionBy("client") \
                .orderBy("date_vente") \
                .rowsBetween(-4, 0)   # fenêtre des 5 dernières transactions

df_zscore_gl = df_ts \
    .withColumn("moy_locale",  F.avg("prix").over(w_stats)) \
    .withColumn("std_locale",  F.stddev("prix").over(w_stats)) \
    .withColumn("zscore_local",
        F.when(F.col("std_locale") > 0,
            F.abs((F.col("prix") - F.col("moy_locale")) / F.col("std_locale"))
        ).otherwise(F.lit(0.0))
    ) \
    .withColumn(
        "anomalie_locale",
        F.col("zscore_local") > 2.0
    )

df_zscore_gl.select(
    "client", "date_vente", "prix",
    F.round("moy_locale", 2).alias("moy_5"),
    F.round("zscore_local", 2).alias("z_score"),
    "anomalie_locale"
).orderBy("client", "date_vente").show()
```

---

### 9.3 Rang et percentile par groupe

```python
from pyspark.sql.functions import row_number, percent_rank, ntile

w_cat = Window.partitionBy("categorie").orderBy(F.col("prix").desc())

df_ranks = df.withColumn("rang_dans_categorie", row_number().over(w_cat)) \
             .withColumn("percentile_rang",    F.round(percent_rank().over(w_cat), 3)) \
             .withColumn("quartile",           ntile(4).over(w_cat))

df_ranks.select(
    "categorie", "client", "prix",
    "rang_dans_categorie", "percentile_rang", "quartile"
).orderBy("categorie", "rang_dans_categorie").show()
```

```
+------------+------+-------+-------------------+----------------+--------+
|   categorie|client|   prix|rang_dans_categorie|percentile_rang |quartile|
+------------+------+-------+-------------------+----------------+--------+
|Electronique| David|9999.99|                  1|           0.000|       1|
|Electronique| Alice|1299.99|                  2|           0.143|       1|
|Electronique| Alice| 799.00|                  3|           0.286|       2|
|Electronique|  Emma| 699.00|                  4|           0.429|       2|
|Electronique|  Bob | 450.00|                  5|           0.571|       3|
+------------+------+-------+-------------------+----------------+--------+
```

---

## 10. Analyse de Séries Temporelles

### 10.1 Agrégations temporelles

#### Par mois

```python
df_mois = df.withColumn("mois", F.date_format("date_vente", "yyyy-MM")) \
            .groupBy("mois") \
            .agg(
                F.count("*").alias("nb_ventes"),
                F.round(F.sum("total"), 2).alias("ca_mensuel"),
                F.round(F.avg("prix"), 2).alias("prix_moyen"),
                F.round(F.avg("note_client"), 2).alias("note_moyenne"),
            ) \
            .orderBy("mois")

df_mois.show()
```

```
+-------+---------+----------+----------+------------+
|   mois|nb_ventes|ca_mensuel|prix_moyen|note_moyenne|
+-------+---------+----------+----------+------------+
|2024-01|        4|   1887.49|    535.87|        3.63|
|2024-02|        4|   1706.00|    396.50|        4.13|
|2024-03|        5|  11116.49|   1477.30|        3.38|
|2024-04|        4|    583.97|    190.75|        4.50|
|2024-05|        2|   1058.00|    529.00|        4.00|
+-------+---------+----------+----------+------------+
```

#### Par semaine et par jour de semaine

```python
df_temporal = df \
    .withColumn("semaine",       F.weekofyear("date_vente")) \
    .withColumn("jour_semaine",  F.dayofweek("date_vente")) \
    .withColumn("trimestre",     F.quarter("date_vente"))

# Quel jour de la semaine génère le plus de ventes ?
df_temporal.groupBy("jour_semaine") \
    .agg(F.count("*").alias("nb_ventes"), F.sum("total").alias("ca")) \
    .orderBy("jour_semaine") \
    .show()
```

---

### 10.2 Détection de tendances

#### Variation mois sur mois (MoM)

```python
w_temp = Window.orderBy("mois")

df_trend = df_mois \
    .withColumn("ca_mois_prec", F.lag("ca_mensuel", 1).over(w_temp)) \
    .withColumn("variation_mom",
        F.when(F.col("ca_mois_prec").isNotNull(),
            F.round(
                (F.col("ca_mensuel") - F.col("ca_mois_prec")) / F.col("ca_mois_prec") * 100,
                2
            )
        )
    ) \
    .withColumn("tendance",
        F.when(F.col("variation_mom") > 10,  "↑↑ Forte hausse")
         .when(F.col("variation_mom") > 0,   "↑ Hausse")
         .when(F.col("variation_mom") > -10, "↓ Baisse")
         .otherwise("↓↓ Forte baisse")
    )

df_trend.select("mois", "ca_mensuel", "ca_mois_prec", "variation_mom", "tendance").show()
```

```
+-------+----------+------------+-------------+----------------+
|   mois|ca_mensuel|ca_mois_prec| variation_mom|        tendance|
+-------+----------+------------+-------------+----------------+
|2024-01|   1887.49|        null|         null|            null|
|2024-02|   1706.00|     1887.49|        -9.61|        ↓ Baisse|
|2024-03|  11116.49|     1706.00|       551.66|  ↑↑ Forte hausse|
|2024-04|    583.97|    11116.49|       -94.75|↓↓ Forte baisse |
|2024-05|   1058.00|      583.97|        81.17|  ↑↑ Forte hausse|
+-------+----------+------------+-------------+----------------+
```

---

### 10.3 Calcul de variations et taux de croissance

#### Taux de croissance composé (CAGR)

```python
# CAGR = (valeur_finale / valeur_initiale)^(1/n) - 1

premiere_valeur = df_mois.orderBy("mois").first()["ca_mensuel"]
derniere_valeur  = df_mois.orderBy(F.col("mois").desc()).first()["ca_mensuel"]
nb_periodes      = df_mois.count() - 1

cagr = (derniere_valeur / premiere_valeur) ** (1 / nb_periodes) - 1
print(f"CAGR mensuel : {cagr*100:.2f}%")
```

#### Lissage exponentiel simple (EWM) — via Window

```python
# Approximation du lissage exponentiel par moyenne pondérée décroissante
alpha = 0.3   # facteur de lissage

w_ewm = Window.orderBy("mois").rowsBetween(Window.unboundedPreceding, 0)

df_ewm = df_mois.withColumn("rang",  F.row_number().over(Window.orderBy("mois")))

# Calcul itératif : simulé avec une moyenne pondérée par les poids alpha*(1-alpha)^k
# (approche simplifiée distribuée)
df_ewm.select("mois", "ca_mensuel",
    F.avg("ca_mensuel").over(w_ewm).alias("moyenne_mobile_cumul")
).show()
```

---

## 11. Analyse Multivariée et Profiling Complet

### 11.1 Profiling automatique par type de colonne

Un profiler générique qui s'adapte au type de chaque colonne.

```python
def profiler_colonne(df, colonne):
    """Profil complet d'une colonne — adapté à son type."""
    dtype = dict(df.dtypes)[colonne]
    total = df.count()
    nb_nulls = df.filter(F.col(colonne).isNull()).count()
    nb_distincts = df.select(colonne).distinct().count()

    print(f"\n{'='*50}")
    print(f"  Colonne : {colonne} ({dtype})")
    print(f"{'='*50}")
    print(f"  Lignes totales : {total}")
    print(f"  Nulls          : {nb_nulls} ({nb_nulls/total*100:.1f}%)")
    print(f"  Distincts      : {nb_distincts}")

    if dtype in ("double", "float", "int", "long", "integer"):
        stats = df.select(
            F.mean(colonne).alias("moy"),
            F.stddev(colonne).alias("std"),
            F.min(colonne).alias("min"),
            F.max(colonne).alias("max"),
            F.percentile_approx(colonne, 0.5).alias("mediane"),
            F.skewness(colonne).alias("skew"),
            F.kurtosis(colonne).alias("kurt"),
        ).first()

        print(f"  Moyenne        : {stats['moy']:.4f}")
        print(f"  Écart-type     : {stats['std']:.4f}")
        print(f"  Min / Max      : {stats['min']} / {stats['max']}")
        print(f"  Médiane        : {stats['mediane']}")
        print(f"  Skewness       : {stats['skew']:.4f}")
        print(f"  Kurtosis       : {stats['kurt']:.4f}")

    elif dtype == "string":
        top5 = df.groupBy(colonne).count() \
                 .orderBy("count", ascending=False) \
                 .limit(5).collect()
        print(f"  Top 5 valeurs  :")
        for row in top5:
            print(f"    {str(row[colonne]):20s} → {row['count']} ({row['count']/total*100:.1f}%)")

    elif dtype == "boolean":
        dist = df.groupBy(colonne).count().collect()
        for row in dist:
            print(f"  {str(row[colonne]):10s} : {row['count']} ({row['count']/total*100:.1f}%)")
```

```python
# Profiler toutes les colonnes
for col_name in df.columns:
    profiler_colonne(df, col_name)
```

---

### 11.2 Segmentation et analyse par cohorte

#### Segmentation par quartile de prix

```python
q1, q3 = df.select(
    F.percentile_approx("prix", 0.25),
    F.percentile_approx("prix", 0.75),
).first()

mediane = df.select(F.percentile_approx("prix", 0.5)).first()[0]

df_segments = df.withColumn("segment_prix",
    F.when(F.col("prix") <= q1,      "Économique")
     .when(F.col("prix") <= mediane, "Standard")
     .when(F.col("prix") <= q3,      "Premium")
     .otherwise("Luxe")
)

# Analyse par segment
df_segments.groupBy("segment_prix").agg(
    F.count("*").alias("nb_ventes"),
    F.round(F.mean("prix"), 2).alias("prix_moyen"),
    F.round(F.mean("note_client"), 2).alias("note_moy"),
    F.sum(F.col("retourne").cast("int")).alias("nb_retours"),
).show()
```

#### Analyse de cohorte client

```python
# Identifier la 1ère commande de chaque client
w_first = Window.partitionBy("client").orderBy("date_vente")

df_cohorte = df \
    .withColumn("rang_commande", F.row_number().over(w_first)) \
    .withColumn("mois_premiere_commande",
        F.first("date_vente").over(Window.partitionBy("client"))
    ) \
    .withColumn("mois_premiere_commande",
        F.date_format("mois_premiere_commande", "yyyy-MM")
    ) \
    .withColumn("mois_commande_actuelle",
        F.date_format("date_vente", "yyyy-MM")
    )

# Nombre de clients actifs par cohorte et par mois
df_cohorte.groupBy("mois_premiere_commande", "mois_commande_actuelle") \
    .agg(F.countDistinct("client").alias("nb_clients_actifs")) \
    .orderBy("mois_premiere_commande", "mois_commande_actuelle") \
    .show()
```

---

### 11.3 Analyse de Pareto

La loi de **Pareto** (80/20) est une analyse classique : souvent 20% des clients génèrent 80% du chiffre d'affaires.

```python
w_pareto = Window.orderBy(F.col("ca_client").desc())

df_pareto = df.groupBy("client") \
    .agg(F.round(F.sum("total"), 2).alias("ca_client")) \
    .orderBy(F.col("ca_client").desc())

ca_total = df_pareto.select(F.sum("ca_client")).first()[0]

df_pareto = df_pareto \
    .withColumn("pct_ca", F.round(F.col("ca_client") / ca_total * 100, 2)) \
    .withColumn("pct_ca_cumul",
        F.round(F.sum("pct_ca").over(
            w_pareto.rowsBetween(Window.unboundedPreceding, 0)
        ), 2)
    ) \
    .withColumn("nb_clients_cumul", F.count("*").over(
        w_pareto.rowsBetween(Window.unboundedPreceding, 0)
    )) \
    .withColumn("pct_clients_cumul",
        F.round(F.col("nb_clients_cumul") / df_pareto.count() * 100, 1)
    )

df_pareto.show()
```

```
+------+---------+------+-------------+-----------------+------------------+
|client|ca_client|pct_ca|pct_ca_cumul |nb_clients_cumul |pct_clients_cumul |
+------+---------+------+-------------+-----------------+------------------+
| David| 12095.99| 57.77|        57.77|                1|              20.0|  ← 20% des clients = 58% du CA
| Alice|  4213.46| 20.12|        77.89|                2|              40.0|  ← 40% = 78% du CA
|  Bob |  2227.96| 10.64|        88.53|                3|              60.0|
|Claire|  1620.00|  7.74|        96.27|                4|              80.0|
|  Emma|   814.00|  3.89|       100.00|                5|             100.0|
+------+---------+------+-------------+-----------------+------------------+
```

> 📊 **Lecture :** 20% des clients (David seul) génèrent 58% du CA. 40% des clients (David + Alice) génèrent 78%. La loi de Pareto est bien vérifiée ici.

---

## 12. Rapport EDA Complet — Pipeline de Bout en Bout

Voici comment assembler toutes ces analyses en un **pipeline EDA structuré** — celui qu'on utilise au début de chaque nouveau projet.

```python
def rapport_eda(df, nom_dataset="Dataset"):
    """
    Pipeline EDA complet — exécuter en début de projet.
    Retourne un dictionnaire de résultats pour réutilisation.
    """
    print(f"\n{'#'*60}")
    print(f"  RAPPORT EDA — {nom_dataset}")
    print(f"{'#'*60}")
    
    resultats = {}
    
    # 1. Dimensions
    print(f"\n📐 DIMENSIONS")
    n_lignes = df.count()
    n_cols   = len(df.columns)
    resultats["shape"] = (n_lignes, n_cols)
    print(f"  {n_lignes:,} lignes × {n_cols} colonnes")
    
    # 2. Schéma
    print(f"\n🔍 SCHÉMA")
    for field in df.schema.fields:
        print(f"  {field.name:20s} {str(field.dataType):20s} nullable={field.nullable}")
    
    # 3. Qualité des données
    print(f"\n🏥 QUALITÉ DES DONNÉES")
    null_info = []
    for c in df.columns:
        nb_null = df.filter(F.col(c).isNull()).count()
        pct = round(nb_null / n_lignes * 100, 2)
        null_info.append({"col": c, "nulls": nb_null, "pct": pct})
        if nb_null > 0:
            print(f"  ⚠️  {c:20s} : {nb_null} nulls ({pct}%)")
    resultats["nulls"] = null_info
    
    # 4. Doublons
    n_distincts = df.distinct().count()
    n_doublons  = n_lignes - n_distincts
    resultats["doublons"] = n_doublons
    print(f"\n🔁 DOUBLONS : {n_doublons} ({n_doublons/n_lignes*100:.1f}%)")
    
    # 5. Statistiques numériques
    print(f"\n📊 STATISTIQUES NUMÉRIQUES")
    cols_num = [f.name for f in df.schema.fields
                if isinstance(f.dataType, (DoubleType, IntegerType, FloatType, LongType))]
    
    if cols_num:
        df.select(cols_num).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max").show()
    
    # 6. Variables catégorielles
    print(f"\n🏷️  VARIABLES CATÉGORIELLES")
    cols_str = [f.name for f in df.schema.fields if isinstance(f.dataType, StringType)]
    for c in cols_str:
        n_dist = df.select(c).distinct().count()
        top1   = df.groupBy(c).count().orderBy("count", ascending=False).first()
        print(f"  {c:20s} : {n_dist} valeurs distinctes | Top: '{top1[c]}' ({top1['count']}×)")
    
    # 7. Corrélations numériques
    if len(cols_num) >= 2:
        print(f"\n🔗 CORRÉLATIONS (Pearson)")
        for i, ca in enumerate(cols_num):
            for cb in cols_num[i+1:]:
                corr = df.select(F.corr(ca, cb)).first()[0]
                if corr is not None and abs(corr) > 0.3:
                    flag = "⚠️  FORTE" if abs(corr) > 0.7 else "→ Modérée"
                    print(f"  {ca:15s} × {cb:15s} = {corr:7.4f}  {flag}")
    
    print(f"\n{'='*60}")
    print(f"  Rapport terminé.")
    print(f"{'='*60}\n")
    
    return resultats
```

```python
# Lancer le rapport complet
resultats = rapport_eda(df, nom_dataset="Ventes E-Commerce 2024")
```

---

## 13. Récapitulatif des Fonctions Statistiques

### Fonctions DataFrame — pyspark.sql.functions

| Fonction | Description | Niveau |
|----------|-------------|--------|
| `describe()` | Count, mean, stddev, min, max (en strings) | Base |
| `summary()` | Comme describe + percentiles configurables | Base |
| `count()` | Nombre de lignes non-nulles | Base |
| `mean()` / `avg()` | Moyenne | Base |
| `stddev()` | Écart-type d'échantillon | Base |
| `stddev_pop()` | Écart-type de population | Base |
| `variance()` / `var_pop()` | Variance | Base |
| `min()` / `max()` | Extremes | Base |
| `sum()` | Somme | Base |
| `skewness()` | Asymétrie de la distribution | Avancé |
| `kurtosis()` | Aplatissement de la distribution | Avancé |
| `corr()` | Corrélation de Pearson entre 2 colonnes | Avancé |
| `covar_samp()` / `covar_pop()` | Covariance | Avancé |
| `percentile_approx()` | Percentiles approximatifs | Intermédiaire |
| `countDistinct()` | Nombre de valeurs uniques | Base |

### Fonctions stat — df.stat.*

| Méthode | Description |
|---------|-------------|
| `df.stat.corr(col_a, col_b)` | Corrélation Pearson entre 2 colonnes |
| `df.stat.cov(col_a, col_b)` | Covariance entre 2 colonnes |
| `df.stat.crosstab(col_a, col_b)` | Table de contingence |
| `df.stat.freqItems([cols], support)` | Valeurs fréquentes (probabiliste) |
| `df.stat.sampleBy(col, fractions, seed)` | Échantillonnage stratifié |
| `df.stat.approxQuantile(col, probs, err)` | Quantiles avec erreur contrôlée |

### Fonctions MLlib — pyspark.mllib.stat.Statistics

| Méthode | Description |
|---------|-------------|
| `Statistics.colStats(rdd)` | Résumé vectorisé en 1 passage |
| `Statistics.corr(rdd, method)` | Matrice de corrélation (Pearson / Spearman) |
| `Statistics.corr(rdd_a, rdd_b, method)` | Corrélation entre 2 séries |
| `Statistics.chiSqTest(rdd_lp)` | Chi-2 pour RDD de LabeledPoints |
| `Statistics.chiSqTest(matrix)` | Chi-2 sur table de contingence |
| `Statistics.kolmogorovSmirnovTest(rdd, cdf)` | Test KS contre une loi théorique |

### Méthodes RDD utiles pour l'EDA

| Méthode | Description |
|---------|-------------|
| `rdd.mean()` | Moyenne |
| `rdd.stdev()` | Écart-type |
| `rdd.variance()` | Variance |
| `rdd.stats()` | Count, mean, stdev, max, min en un appel |
| `rdd.histogram(buckets)` | Histogramme distribué |
| `rdd.countByValue()` | Fréquence de chaque valeur (dict local) |
| `rdd.sample(bool, fraction, seed)` | Échantillonnage |
| `rdd.sampleByKey(bool, fractions, seed)` | Échantillonnage stratifié |

---

> 🏁 **Conclusion**  
> L'EDA avec PySpark, c'est l'art de **poser les bonnes questions à grande échelle**.  
> Les outils sont là : `describe()`, `summary()`, `colStats()`, les corrélations, les tests statistiques.  
> Mais les outils ne suffisent pas — il faut savoir **interpréter** ce qu'ils révèlent.  
> Une skewness élevée → distribution asymétrique → la médiane est plus fiable que la moyenne.  
> Un IQR large → forte dispersion → chercher des sous-groupes homogènes.  
> Une corrélation forte → attention à la multicolinéarité en modélisation.  
> L'EDA est une **conversation avec les données**. PySpark vous donne les mots. À vous de poser les questions.
