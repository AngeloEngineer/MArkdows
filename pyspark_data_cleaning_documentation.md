# 🧹 Documentation Pédagogique Complète — Nettoyage de Données avec PySpark
> **Auteur pédagogique :** Data Engineer Senior | 15+ ans d'expérience Big Data  
> **Version Spark ciblée :** Apache Spark 3.4 / 3.5 (PySpark)  
> **Prérequis :** Bases solides sur les DataFrames PySpark  
> **Objectif :** Maîtriser l'art du nettoyage de données à l'échelle Big Data

---

> 💬 **Mot de l'auteur**  
> Le nettoyage de données représente **60 à 80% du temps** d'un projet Data réel.  
> Ce n'est pas la partie glamour, mais c'est celle qui fait tenir ou tomber tout le reste.  
> Un modèle ML entraîné sur des données sales produit des résultats sales — le fameux *Garbage In, Garbage Out*.  
> Cette documentation va t'armer pour traiter **n'importe quel dataset**, quelle que soit sa taille.

---

## 📑 Table des Matières

1. [Mise en Place et Données d'Exemple](#1-mise-en-place-et-données-dexemple)
2. [Exploration Initiale — Comprendre avant de Nettoyer](#2-exploration-initiale--comprendre-avant-de-nettoyer)
3. [Gestion des Valeurs Nulles](#3-gestion-des-valeurs-nulles)
   - 3.1 [Détecter les nulls](#31-détecter-les-nulls)
   - 3.2 [Supprimer les lignes nulles](#32-supprimer-les-lignes-nulles)
   - 3.3 [Imputer les valeurs manquantes](#33-imputer-les-valeurs-manquantes)
   - 3.4 [Imputation avancée par groupe](#34-imputation-avancée-par-groupe)
4. [Gestion des Doublons](#4-gestion-des-doublons)
   - 4.1 [Détecter les doublons](#41-détecter-les-doublons)
   - 4.2 [Supprimer les doublons](#42-supprimer-les-doublons)
   - 4.3 [Dédoublonnage avec priorité](#43-dédoublonnage-avec-priorité)
5. [Nettoyage des Chaînes de Caractères](#5-nettoyage-des-chaînes-de-caractères)
   - 5.1 [Opérations de base](#51-opérations-de-base)
   - 5.2 [Expressions régulières](#52-expressions-régulières)
   - 5.3 [Standardisation de formats](#53-standardisation-de-formats)
6. [Gestion des Types et Conversions](#6-gestion-des-types-et-conversions)
   - 6.1 [Inférence et inspection de types](#61-inférence-et-inspection-de-types)
   - 6.2 [Conversion de types](#62-conversion-de-types)
   - 6.3 [Conversion sécurisée avec gestion d'erreurs](#63-conversion-sécurisée-avec-gestion-derreurs)
7. [Nettoyage des Dates et Timestamps](#7-nettoyage-des-dates-et-timestamps)
   - 7.1 [Parsing de dates](#71-parsing-de-dates)
   - 7.2 [Standardisation de formats variés](#72-standardisation-de-formats-variés)
   - 7.3 [Extraction et calculs temporels](#73-extraction-et-calculs-temporels)
8. [Détection et Traitement des Valeurs Aberrantes (Outliers)](#8-détection-et-traitement-des-valeurs-aberrantes-outliers)
   - 8.1 [Méthode IQR](#81-méthode-iqr)
   - 8.2 [Méthode Z-Score](#82-méthode-z-score)
   - 8.3 [Traitement des outliers](#83-traitement-des-outliers)
9. [Standardisation et Normalisation des Valeurs](#9-standardisation-et-normalisation-des-valeurs)
   - 9.1 [Normalisation de catégories](#91-normalisation-de-catégories)
   - 9.2 [Standardisation de valeurs numériques](#92-standardisation-de-valeurs-numériques)
10. [Restructuration du Schéma](#10-restructuration-du-schéma)
    - 10.1 [Renommer et réorganiser les colonnes](#101-renommer-et-réorganiser-les-colonnes)
    - 10.2 [Aplatir des structures imbriquées](#102-aplatir-des-structures-imbriquées)
    - 10.3 [Pivoter et dé-pivoter](#103-pivoter-et-dé-pivoter)
11. [Nettoyage de Données JSON et Imbriquées](#11-nettoyage-de-données-json-et-imbriquées)
12. [Validation des Données — Règles Métier](#12-validation-des-données--règles-métier)
    - 12.1 [Validation par contraintes](#121-validation-par-contraintes)
    - 12.2 [Quarantaine des données invalides](#122-quarantaine-des-données-invalides)
13. [Nettoyage à Grande Échelle — Optimisations Big Data](#13-nettoyage-à-grande-échelle--optimisations-big-data)
14. [Pipeline de Nettoyage Complet — Cas Réel](#14-pipeline-de-nettoyage-complet--cas-réel)
15. [Récapitulatif des Fonctions Essentielles](#15-récapitulatif-des-fonctions-essentielles)

---

## 1. Mise en Place et Données d'Exemple

### Initialisation de la session

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("DataCleaning") \
    .getOrCreate()
```

### Création d'un dataset volontairement "sale"

Pour illustrer tous les cas de cette documentation, nous allons travailler avec un dataset de clients intentionnellement corrompu. C'est le type de données que l'on rencontre en vrai — sorties d'un CRM, d'un formulaire web, ou d'une API tierce.

```python
from pyspark.sql import Row

raw_data = [
    Row(id=1,  nom="Alice Dupont",   age=29,   email="alice@mail.com",    salaire=3200.0, ville="Paris",    date_inscription="2021-03-15", score="85"),
    Row(id=2,  nom="bob martin",     age=None,  email="BOB@MAIL.COM",     salaire=None,   ville="LYON",     date_inscription="15/04/2021", score="90"),
    Row(id=3,  nom="  Claire  ",     age=34,   email="claire@mail.com",   salaire=4100.0, ville="Bordeaux", date_inscription="2021-05-01", score="N/A"),
    Row(id=4,  nom="David LEROY",    age=150,  email="invalid-email",     salaire=-500.0, ville="nantes",   date_inscription="01-06-2021", score="78"),
    Row(id=5,  nom="Emma Bernard",   age=27,   email="emma@mail.com",     salaire=2900.0, ville="Paris",    date_inscription="2021-07-20", score="92"),
    Row(id=6,  nom="Alice Dupont",   age=29,   email="alice@mail.com",    salaire=3200.0, ville="Paris",    date_inscription="2021-03-15", score="85"),  # doublon exact
    Row(id=7,  nom=None,             age=31,   email="inconnu@mail.com",  salaire=3500.0, ville="Paris",    date_inscription=None,         score="88"),
    Row(id=8,  nom="Frank Petit",    age=45,   email="frank@mail.com",    salaire=99999.0,ville="Marseille",date_inscription="2021-09-10", score=""),
    Row(id=9,  nom="",               age=38,   email="g@mail.com",        salaire=3100.0, ville="Toulouse", date_inscription="2021-10-05", score="77"),
    Row(id=10, nom="Hélène Moreau",  age=52,   email="helene@mail.com",   salaire=5200.0, ville="Toulouse", date_inscription="2021-11-30", score="95"),
]

df = spark.createDataFrame(raw_data)
df.show(truncate=False)
```

```
+---+-------------+----+------------------+-------+---------+----------------+-----+
|id |nom          |age |email             |salaire|ville    |date_inscription|score|
+---+-------------+----+------------------+-------+---------+----------------+-----+
|1  |Alice Dupont |29  |alice@mail.com    |3200.0 |Paris    |2021-03-15      |85   |
|2  |bob martin   |null|BOB@MAIL.COM      |null   |LYON     |15/04/2021      |90   |
|3  |  Claire     |34  |claire@mail.com   |4100.0 |Bordeaux |2021-05-01      |N/A  |
|4  |David LEROY  |150 |invalid-email     |-500.0 |nantes   |01-06-2021      |78   |
...
+---+-------------+----+------------------+-------+---------+----------------+-----+
```

> 🔍 **Prenons le temps d'identifier les problèmes :**
> - **Nulls** : `age`, `salaire`, `nom`, `date_inscription` ont des valeurs manquantes
> - **Doublons** : id=1 et id=6 sont identiques
> - **Casse incohérente** : `bob martin`, `LYON`, `nantes`, `BOB@MAIL.COM`
> - **Espaces parasites** : `  Claire  `
> - **Valeurs aberrantes** : age=150, salaire=-500, salaire=99999
> - **Formats de dates hétérogènes** : `2021-03-15`, `15/04/2021`, `01-06-2021`
> - **Valeurs invalides** : `score="N/A"`, `score=""`, `email="invalid-email"`
> - **Chaînes vides** : `nom=""`, `score=""`

---

## 2. Exploration Initiale — Comprendre avant de Nettoyer

> 🧭 **Règle d'or :** On ne nettoie jamais à l'aveugle. On explore d'abord, on comprend la structure des problèmes, puis on agit.

### Vue d'ensemble du schéma

```python
df.printSchema()
```

```
root
 |-- id: long (nullable = true)
 |-- nom: string (nullable = true)
 |-- age: long (nullable = true)
 |-- email: string (nullable = true)
 |-- salaire: double (nullable = true)
 |-- ville: string (nullable = true)
 |-- date_inscription: string (nullable = true)
 |-- score: string (nullable = true)
```

### Statistiques descriptives rapides

```python
df.describe().show()
```

```python
# Uniquement sur certaines colonnes
df.describe("age", "salaire").show()
```

### Compter les valeurs nulles par colonne

C'est l'une des premières choses à faire. On veut une vue globale.

```python
from pyspark.sql.functions import col, sum, isnan, when

null_counts = df.select([
    sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in df.columns
])
null_counts.show()
```

```
+---+---+---+-----+-------+-----+----------------+-----+
| id|nom|age|email|salaire|ville|date_inscription|score|
+---+---+---+-----+-------+-----+----------------+-----+
|  0|  1|  1|    0|      1|    0|               1|    0|
+---+---+---+-----+-------+-----+----------------+-----+
```

### Taux de nullité par colonne (en pourcentage)

```python
from pyspark.sql.functions import round as spark_round

total = df.count()

null_rates = df.select([
    spark_round(
        sum(when(col(c).isNull(), 1).otherwise(0)) / total * 100, 2
    ).alias(c)
    for c in df.columns
])
null_rates.show()
```

### Compter les valeurs distinctes par colonne catégorielle

```python
df.select("ville").distinct().show()
df.groupBy("ville").count().orderBy("count", ascending=False).show()
```

### Détecter les chaînes vides (distinctes des nulls !)

```python
from pyspark.sql.functions import length, trim

# Les chaînes vides "" ou "   " ne sont PAS des nulls en Spark
df.filter(
    col("nom").isNull() | (trim(col("nom")) == "")
).show()
```

> ⚠️ **Piège classique :** En Spark, `""` (chaîne vide) et `null` sont **deux choses différentes**. `isNull()` ne détecte pas les chaînes vides, et `== ""` ne détecte pas les nulls. Il faut gérer les deux cas.

---

## 3. Gestion des Valeurs Nulles

### 3.1 Détecter les nulls

```python
from pyspark.sql.functions import col

# Filtrer les lignes où une colonne spécifique est nulle
df.filter(col("age").isNull()).show()
```

```python
# Filtrer les lignes où AU MOINS UNE colonne est nulle
from functools import reduce
from pyspark.sql.functions import col

condition = reduce(
    lambda a, b: a | b,
    [col(c).isNull() for c in df.columns]
)
df.filter(condition).show()
```

```python
# Compter le nombre de nulls sur chaque ligne
from pyspark.sql.functions import when

null_per_row = df.withColumn(
    "nb_nulls",
    sum([when(col(c).isNull(), 1).otherwise(0) for c in df.columns])
)
null_per_row.select("id", "nb_nulls").show()
```

---

### 3.2 Supprimer les lignes nulles

`dropna()` est la fonction dédiée. Elle offre plusieurs niveaux de contrôle.

**Supprimer toutes les lignes ayant AU MOINS un null**

```python
df_no_null = df.dropna()
```

**Supprimer uniquement si TOUTES les colonnes sont nulles**

```python
df_no_null = df.dropna(how="all")
# how="any" (défaut) : supprime si AU MOINS un null
# how="all"          : supprime seulement si TOUT est null
```

**Supprimer selon un seuil de nulls par ligne**

```python
# Supprimer les lignes avec moins de 5 valeurs non-nulles
df_no_null = df.dropna(thresh=5)
# thresh=N : garder la ligne si elle a au moins N valeurs non-nulles
```

**Supprimer les nulls sur des colonnes spécifiques seulement**

```python
# Supprimer si "nom" OU "email" est null
df_no_null = df.dropna(subset=["nom", "email"])
```

```python
# Supprimer si "nom" ET "email" sont tous les deux nulls
df_no_null = df.dropna(how="all", subset=["nom", "email"])
```

---

### 3.3 Imputer les valeurs manquantes

Plutôt que de supprimer, on peut **remplacer** les nulls par des valeurs calculées.

#### `fillna()` — Remplacement simple

**Remplir tous les nulls avec une même valeur**

```python
df_filled = df.fillna(0)          # tous les numériques → 0
df_filled = df.fillna("inconnu")  # tous les strings → "inconnu"
```

**Remplir par colonne avec des valeurs différentes**

```python
df_filled = df.fillna({
    "age"    : 30,
    "salaire": 0.0,
    "nom"    : "Inconnu",
    "ville"  : "Non renseigné"
})
```

#### Imputation par la médiane (statistiquement robuste)

```python
from pyspark.sql.functions import percentile_approx

# Calculer la médiane de l'âge
median_age = df.select(
    percentile_approx("age", 0.5)
).collect()[0][0]

print(f"Médiane age : {median_age}")

# Imputer les nulls avec la médiane
df_imputed = df.fillna({"age": median_age})
```

#### Imputation par la moyenne

```python
from pyspark.sql.functions import mean

mean_salaire = df.select(mean("salaire")).collect()[0][0]

df_imputed = df.fillna({"salaire": mean_salaire})
```

#### Imputation par le mode (valeur la plus fréquente)

```python
# Le mode s'obtient via un groupBy + count
mode_ville = df.groupBy("ville") \
    .count() \
    .orderBy("count", ascending=False) \
    .first()["ville"]

print(f"Mode ville : {mode_ville}")

df_imputed = df.fillna({"ville": mode_ville})
```

#### Imputation par propagation (forward fill / backward fill)

Utile pour des **séries temporelles** : on propage la dernière valeur connue.

```python
from pyspark.sql.window import Window
from pyspark.sql.functions import last, first

# Forward fill : propager la dernière valeur non-nulle vers le bas
window_ff = Window.orderBy("date_inscription") \
    .rowsBetween(Window.unboundedPreceding, 0)

df_ffill = df.withColumn(
    "salaire_ffill",
    last("salaire", ignorenulls=True).over(window_ff)
)
```

```python
# Backward fill : propager la prochaine valeur non-nulle vers le haut
window_bf = Window.orderBy("date_inscription") \
    .rowsBetween(0, Window.unboundedFollowing)

df_bfill = df.withColumn(
    "salaire_bfill",
    first("salaire", ignorenulls=True).over(window_bf)
)
```

---

### 3.4 Imputation avancée par groupe

> 💡 **Idée clé :** Plutôt que d'imputer avec la moyenne globale, on impute avec la moyenne **de la même catégorie**. C'est plus précis et plus réaliste.

**Exemple : remplacer le salaire null par la moyenne de salaire de la même ville**

```python
from pyspark.sql.window import Window
from pyspark.sql.functions import mean, coalesce

# Calculer la moyenne par ville
window_by_ville = Window.partitionBy("ville")

df_grouped_imputed = df.withColumn(
    "salaire_mean_ville",
    mean("salaire").over(window_by_ville)
).withColumn(
    "salaire_clean",
    coalesce(col("salaire"), col("salaire_mean_ville"))
    # coalesce() retourne la première valeur non-nulle
)

df_grouped_imputed.select("id", "ville", "salaire", "salaire_clean").show()
```

```
+---+---------+-------+------------------+
| id|    ville|salaire|     salaire_clean|
+---+---------+-------+------------------+
|  2|     LYON|   null|              null|  ← pas d'autre valeur dans LYON
|  1|    Paris| 3200.0|            3200.0|
|  5|    Paris| 2900.0|            2900.0|
|  7|    Paris| 3500.0|            3500.0|
+---+---------+-------+------------------+
```

---

## 4. Gestion des Doublons

### 4.1 Détecter les doublons

**Compter les doublons globalement**

```python
total     = df.count()
distincts = df.distinct().count()
doublons  = total - distincts

print(f"Total        : {total}")
print(f"Distincts    : {distincts}")
print(f"Doublons     : {doublons}")
```

**Identifier les lignes dupliquées et leur fréquence**

```python
from pyspark.sql.functions import count

# Grouper par toutes les colonnes et compter
df_with_count = df.groupBy(df.columns).count()

# Afficher uniquement les doublons (count > 1)
df_with_count.filter(col("count") > 1).show()
```

**Détecter les doublons sur des colonnes spécifiques**

```python
# Lignes avec le même email (peut-être des comptes dupliqués)
df.groupBy("email") \
  .count() \
  .filter(col("count") > 1) \
  .orderBy("count", ascending=False) \
  .show()
```

---

### 4.2 Supprimer les doublons

**Supprimer les doublons exacts (toutes colonnes identiques)**

```python
df_dedup = df.distinct()
# ou de façon équivalente :
df_dedup = df.dropDuplicates()
```

**Supprimer les doublons sur des colonnes clés**

```python
# Garder un seul enregistrement par email
df_dedup = df.dropDuplicates(subset=["email"])
```

```python
# Garder un seul enregistrement par combinaison (nom, ville)
df_dedup = df.dropDuplicates(subset=["nom", "ville"])
```

> ⚠️ **Important :** Quand vous doublez sur un sous-ensemble de colonnes, Spark garde une ligne **arbitraire** parmi les doublons. Si vous avez besoin de contrôler **laquelle** est gardée, lisez la section suivante.

---

### 4.3 Dédoublonnage avec priorité

> 🎯 **Cas réel :** Vous avez des clients dupliqués dans votre base. Vous voulez garder l'enregistrement **le plus récent** ou celui avec **le plus de données renseignées**.

**Garder le doublon avec la date la plus récente**

```python
from pyspark.sql.window import Window
from pyspark.sql.functions import row_number, desc

# Fenêtre partitionnée par email, triée par date décroissante
window = Window.partitionBy("email").orderBy(desc("date_inscription"))

df_with_rank = df.withColumn("rank", row_number().over(window))

# Garder uniquement le rang 1 (le plus récent)
df_dedup_smart = df_with_rank \
    .filter(col("rank") == 1) \
    .drop("rank")

df_dedup_smart.show()
```

**Garder le doublon avec le plus de valeurs renseignées**

```python
from pyspark.sql.functions import when

# Créer un score de complétude (nombre de colonnes non-nulles)
cols_to_check = ["nom", "age", "salaire", "ville"]

completeness_score = sum([
    when(col(c).isNotNull(), 1).otherwise(0)
    for c in cols_to_check
])

df_scored = df.withColumn("completeness", completeness_score)

# Dédoublonner en gardant le plus complet
window = Window.partitionBy("email").orderBy(desc("completeness"))

df_dedup_complete = df_scored \
    .withColumn("rank", row_number().over(window)) \
    .filter(col("rank") == 1) \
    .drop("rank", "completeness")
```

---

## 5. Nettoyage des Chaînes de Caractères

### 5.1 Opérations de base

#### Suppression des espaces parasites

```python
from pyspark.sql.functions import trim, ltrim, rtrim

# Supprimer les espaces en début et fin
df_clean = df.withColumn("nom", trim(col("nom")))

# Supprimer uniquement à gauche
df_clean = df.withColumn("nom", ltrim(col("nom")))

# Supprimer uniquement à droite
df_clean = df.withColumn("nom", rtrim(col("nom")))
```

#### Standardisation de la casse

```python
from pyspark.sql.functions import lower, upper, initcap

# Tout en minuscules
df_clean = df.withColumn("email", lower(col("email")))

# Tout en majuscules
df_clean = df.withColumn("ville", upper(col("ville")))

# Première lettre de chaque mot en majuscule
df_clean = df.withColumn("nom", initcap(col("nom")))
# "alice dupont" → "Alice Dupont"
# "david LEROY"  → "David Leroy"
```

#### Remplacement de sous-chaînes

```python
from pyspark.sql.functions import regexp_replace

# Remplacer un caractère ou mot exact
df_clean = df.withColumn("ville", regexp_replace(col("ville"), "LYON", "Lyon"))
```

```python
# Nettoyer des caractères spéciaux dans le nom
df_clean = df.withColumn(
    "nom_clean",
    regexp_replace(col("nom"), "[^a-zA-ZÀ-ÿ\\s]", "")
    # supprime tout ce qui n'est pas une lettre ou un espace
)
```

#### Convertir les chaînes vides en null

```python
from pyspark.sql.functions import nullif, when, trim

# Méthode propre : transformer "" et "   " en null
df_clean = df.withColumn(
    "nom",
    when(trim(col("nom")) == "", None).otherwise(col("nom"))
)
```

```python
# Sur plusieurs colonnes d'un coup
string_cols = ["nom", "score", "ville"]

for c in string_cols:
    df = df.withColumn(
        c,
        when(trim(col(c)) == "", None).otherwise(col(c))
    )
```

---

### 5.2 Expressions régulières

Les regex sont l'outil le plus puissant pour nettoyer du texte non structuré.

**Valider un format (email, téléphone, code postal...)**

```python
from pyspark.sql.functions import regexp_extract, rlike

# Détecter les emails valides avec une regex simple
df_with_flag = df.withColumn(
    "email_valide",
    col("email").rlike("^[a-zA-Z0-9._%+\\-]+@[a-zA-Z0-9.\\-]+\\.[a-zA-Z]{2,}$")
)

df_with_flag.select("email", "email_valide").show(truncate=False)
```

```
+------------------+------------+
|email             |email_valide|
+------------------+------------+
|alice@mail.com    |true        |
|BOB@MAIL.COM      |true        |
|invalid-email     |false       |
+------------------+------------+
```

**Extraire des parties d'une chaîne avec `regexp_extract`**

```python
from pyspark.sql.functions import regexp_extract

# Extraire le domaine d'un email
df_with_domain = df.withColumn(
    "domaine_email",
    regexp_extract(col("email"), "@(.+)$", 1)
    # groupe 1 = ce qui est après @
)

df_with_domain.select("email", "domaine_email").show(truncate=False)
```

```
+------------------+------------------+
|email             |domaine_email     |
+------------------+------------------+
|alice@mail.com    |mail.com          |
|BOB@MAIL.COM      |MAIL.COM          |
|invalid-email     |                  |
+------------------+------------------+
```

**Extraire des chiffres d'une chaîne mixte**

```python
# "AB 75 - Paris 8" → "75"
df.withColumn(
    "code_dept",
    regexp_extract(col("adresse"), "(\\d{2,3})", 1)
)
```

---

### 5.3 Standardisation de formats

**Standardiser les numéros de téléphone**

```python
from pyspark.sql.functions import regexp_replace

# Supprimer tous les espaces, tirets, points dans un numéro
df_clean = df.withColumn(
    "telephone",
    regexp_replace(col("telephone"), "[\\s\\.\\-]", "")
)
```

**Standardiser les codes postaux**

```python
from pyspark.sql.functions import lpad

# S'assurer que le code postal a toujours 5 chiffres (padding à gauche avec "0")
df_clean = df.withColumn(
    "code_postal",
    lpad(col("code_postal").cast("string"), 5, "0")
)
# "750"  → "00750"
# "75001" → "75001"
```

**Concaténer des colonnes pour former un identifiant**

```python
from pyspark.sql.functions import concat, lit, concat_ws

# Concaténer avec un séparateur
df_clean = df.withColumn(
    "identifiant",
    concat_ws("_", col("ville"), col("id").cast("string"))
)
# "Paris_1", "Lyon_2", ...
```

---

## 6. Gestion des Types et Conversions

### 6.1 Inférence et inspection de types

```python
# Afficher le type de chaque colonne
for field in df.schema.fields:
    print(f"{field.name:25s} → {field.dataType}")
```

```
id                        → LongType()
nom                       → StringType()
age                       → LongType()
email                     → StringType()
salaire                   → DoubleType()
ville                     → StringType()
date_inscription          → StringType()   ← devrait être DateType !
score                     → StringType()   ← devrait être IntegerType !
```

---

### 6.2 Conversion de types

**Conversion simple avec `cast()`**

```python
from pyspark.sql.functions import col
from pyspark.sql.types import IntegerType, DoubleType, FloatType

# String → Integer
df_typed = df.withColumn("score", col("score").cast(IntegerType()))
```

```python
# String → Double
df_typed = df.withColumn("salaire", col("salaire").cast(DoubleType()))
```

```python
# Cast en chaîne de type (plus lisible)
df_typed = df.withColumn("age", col("age").cast("integer"))
df_typed = df.withColumn("salaire", col("salaire").cast("double"))
```

**Conversion de plusieurs colonnes d'un coup**

```python
cols_to_int = ["score", "age"]
cols_to_float = ["salaire"]

for c in cols_to_int:
    df = df.withColumn(c, col(c).cast("integer"))

for c in cols_to_float:
    df = df.withColumn(c, col(c).cast("float"))
```

---

### 6.3 Conversion sécurisée avec gestion d'erreurs

> ⚠️ **Comportement de Spark :** Si `cast()` échoue (ex: convertir `"N/A"` en entier), Spark ne plante **pas** — il retourne silencieusement `null`. C'est à la fois pratique et dangereux : les erreurs passent inaperçues.

```python
# "N/A", "", "abc" → null après cast (comportement silencieux)
df_typed = df.withColumn("score", col("score").cast("integer"))
df_typed.select("score").show()
```

```
+-----+
|score|
+-----+
|   85|
|   90|
| null|   ← "N/A" a été silencieusement converti en null
|   78|
+-----+
```

**Stratégie : identifier les valeurs qui ont échoué**

```python
# Avant cast : sauvegarder l'original, caster, comparer
df_check = df.withColumn("score_raw", col("score")) \
             .withColumn("score_int", col("score").cast("integer"))

# Lignes où le cast a échoué
df_cast_failures = df_check.filter(
    col("score_int").isNull() & col("score_raw").isNotNull()
)
df_cast_failures.select("id", "score_raw", "score_int").show()
```

**Remplacement des valeurs invalides avant cast**

```python
from pyspark.sql.functions import when, col

# Remplacer les valeurs non numériques connues avant de caster
df_clean = df.withColumn(
    "score",
    when(col("score").isin("N/A", "NA", "null", "None", ""), None)
    .otherwise(col("score"))
    .cast("integer")
)
```

---

## 7. Nettoyage des Dates et Timestamps

Les dates sont souvent le **champ le plus problématique** : chaque source a son propre format.

### 7.1 Parsing de dates

```python
from pyspark.sql.functions import to_date, to_timestamp

# Convertir une string en date avec le format connu
df_dated = df.withColumn(
    "date_clean",
    to_date(col("date_inscription"), "yyyy-MM-dd")
)

df_dated.select("date_inscription", "date_clean").show()
```

```
+----------------+----------+
|date_inscription|date_clean|
+----------------+----------+
|2021-03-15      |2021-03-15|
|15/04/2021      |      null|  ← format différent → null
|01-06-2021      |      null|  ← format différent → null
+----------------+----------+
```

### 7.2 Standardisation de formats variés

Quand les formats sont **hétérogènes**, on applique des conversions en cascade avec `coalesce()`.

```python
from pyspark.sql.functions import to_date, coalesce

# Essayer plusieurs formats dans l'ordre
df_dated = df.withColumn(
    "date_clean",
    coalesce(
        to_date(col("date_inscription"), "yyyy-MM-dd"),
        to_date(col("date_inscription"), "dd/MM/yyyy"),
        to_date(col("date_inscription"), "dd-MM-yyyy"),
        to_date(col("date_inscription"), "MM/dd/yyyy"),
    )
)

df_dated.select("date_inscription", "date_clean").show()
```

```
+----------------+----------+
|date_inscription|date_clean|
+----------------+----------+
|2021-03-15      |2021-03-15|  ← format 1 ✅
|15/04/2021      |2021-04-15|  ← format 2 ✅
|01-06-2021      |2021-06-01|  ← format 3 ✅
|      null      |      null|  ← null → null
+----------------+----------+
```

> 💡 **`coalesce()`** retourne la première expression **non-nulle** dans la liste. `to_date()` retourne `null` si le format ne correspond pas — ce comportement est exactement ce dont on a besoin ici.

---

### 7.3 Extraction et calculs temporels

Une fois la date propre, on peut en extraire des composantes utiles.

```python
from pyspark.sql.functions import year, month, dayofmonth, dayofweek, quarter

df_dated = df_dated.withColumn("annee",     year(col("date_clean")))
df_dated = df_dated.withColumn("mois",      month(col("date_clean")))
df_dated = df_dated.withColumn("jour",      dayofmonth(col("date_clean")))
df_dated = df_dated.withColumn("trimestre", quarter(col("date_clean")))
df_dated = df_dated.withColumn("jour_semaine", dayofweek(col("date_clean")))
```

**Calculer une ancienneté en jours ou en mois**

```python
from pyspark.sql.functions import current_date, datediff, months_between, round as spark_round

df_anciennete = df_dated.withColumn(
    "jours_depuis_inscription",
    datediff(current_date(), col("date_clean"))
).withColumn(
    "mois_depuis_inscription",
    spark_round(months_between(current_date(), col("date_clean")), 1)
)
```

**Identifier les dates aberrantes**

```python
from pyspark.sql.functions import lit

# Une date dans le futur ou trop ancienne est suspecte
df_dated = df_dated.withColumn(
    "date_valide",
    (col("date_clean") >= lit("2000-01-01")) &
    (col("date_clean") <= current_date())
)
```

---

## 8. Détection et Traitement des Valeurs Aberrantes (Outliers)

Les outliers peuvent être des **erreurs de saisie** (age=150) ou des **valeurs légitimes mais rares** (salaire=99999). La méthode de traitement dépend du contexte métier.

### 8.1 Méthode IQR

> **IQR (Interquartile Range)** est la méthode la plus robuste pour détecter les outliers. Elle est peu sensible aux valeurs extrêmes elles-mêmes.

```python
from pyspark.sql.functions import percentile_approx

# Calculer Q1, Q3 et IQR
quantiles = df.select(
    percentile_approx("salaire", 0.25).alias("Q1"),
    percentile_approx("salaire", 0.75).alias("Q3"),
).first()

Q1  = quantiles["Q1"]
Q3  = quantiles["Q3"]
IQR = Q3 - Q1

# Seuils de détection (règle classique : 1.5 × IQR)
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print(f"Q1={Q1}, Q3={Q3}, IQR={IQR}")
print(f"Seuil bas : {lower_bound}")
print(f"Seuil haut: {upper_bound}")
```

```python
# Marquer les outliers
df_iqr = df.withColumn(
    "salaire_outlier",
    (col("salaire") < lower_bound) | (col("salaire") > upper_bound)
)

df_iqr.filter(col("salaire_outlier")).select("id", "salaire").show()
```

---

### 8.2 Méthode Z-Score

> **Z-Score** : mesure combien d'écarts-types une valeur est éloignée de la moyenne. Un Z-Score > 3 est classiquement considéré comme outlier.

```python
from pyspark.sql.functions import mean, stddev, abs as spark_abs

# Calculer la moyenne et l'écart-type
stats = df.select(
    mean("salaire").alias("mean_sal"),
    stddev("salaire").alias("std_sal")
).first()

mean_sal = stats["mean_sal"]
std_sal  = stats["std_sal"]

# Calculer le Z-Score de chaque valeur
df_zscore = df.withColumn(
    "zscore_salaire",
    spark_abs((col("salaire") - mean_sal) / std_sal)
)
```

```python
# Identifier les outliers (Z-Score > 3)
df_zscore.filter(col("zscore_salaire") > 3) \
         .select("id", "salaire", "zscore_salaire") \
         .show()
```

---

### 8.3 Traitement des outliers

Une fois détectés, plusieurs stratégies s'offrent à vous :

**Stratégie 1 — Supprimer les outliers**

```python
df_clean = df.filter(
    col("salaire").between(lower_bound, upper_bound)
)
```

**Stratégie 2 — Remplacer par null (puis imputer)**

```python
df_clean = df.withColumn(
    "salaire",
    when(
        col("salaire").between(lower_bound, upper_bound),
        col("salaire")
    ).otherwise(None)
)
```

**Stratégie 3 — Winsorisation (écrêtage)**

On **plafonne** les valeurs aux bornes plutôt que de les supprimer. C'est souvent la meilleure option car on conserve toutes les lignes.

```python
from pyspark.sql.functions import greatest, least

df_winsorized = df.withColumn(
    "salaire_clean",
    greatest(
        least(col("salaire"), lit(upper_bound)),  # plafonner en haut
        lit(lower_bound)                           # plancher en bas
    )
)
```

**Stratégie 4 — Règles métier directes**

```python
# Les règles métier priment toujours sur les statistiques
df_clean = df.withColumn(
    "age_clean",
    when(col("age") < 18,  None)   # trop jeune → null
    .when(col("age") > 120, None)  # trop vieux → null
    .otherwise(col("age"))
).withColumn(
    "salaire_clean",
    when(col("salaire") < 0,  None)   # salaire négatif → incohérent
    .otherwise(col("salaire"))
)
```

---

## 9. Standardisation et Normalisation des Valeurs

### 9.1 Normalisation de catégories

Les valeurs catégorielles viennent souvent avec des variantes (casse, accents, abréviations).

**Mapping de valeurs connues**

```python
from pyspark.sql.functions import when, col, lower, trim

# Standardiser les noms de villes
df_clean = df.withColumn(
    "ville_clean",
    when(lower(trim(col("ville"))).isin("lyon", "lyons"), "Lyon")
    .when(lower(trim(col("ville"))).isin("paris", "paris city"), "Paris")
    .when(lower(trim(col("ville"))).isin("bordeaux"), "Bordeaux")
    .when(lower(trim(col("ville"))).isin("nantes"), "Nantes")
    .when(lower(trim(col("ville"))).isin("marseille"), "Marseille")
    .when(lower(trim(col("ville"))).isin("toulouse"), "Toulouse")
    .otherwise(initcap(trim(col("ville"))))  # fallback : majuscule initiale
)
```

**Mapping via un dictionnaire de référence (join)**

C'est la méthode la plus robuste pour de grands dictionnaires de normalisation.

```python
# Table de référence des correspondances
mapping_data = [
    ("LYON",       "Lyon"),
    ("lyon",       "Lyon"),
    ("lyons",      "Lyon"),
    ("PARIS",      "Paris"),
    ("marseille",  "Marseille"),
]
df_mapping = spark.createDataFrame(mapping_data, ["ville_raw", "ville_standard"])

# Joindre sur la colonne brute
from pyspark.sql.functions import lower

df_standardized = df.join(
    df_mapping,
    lower(df["ville"]) == lower(df_mapping["ville_raw"]),
    how="left"
).withColumn(
    "ville_final",
    coalesce(col("ville_standard"), col("ville"))
    # si pas de mapping trouvé, garder l'original
).drop("ville_raw", "ville_standard")
```

---

### 9.2 Standardisation de valeurs numériques

**Normalisation Min-Max (entre 0 et 1)**

```python
from pyspark.sql.functions import min as spark_min, max as spark_max

# Calculer min et max
bounds = df.select(
    spark_min("salaire").alias("min_sal"),
    spark_max("salaire").alias("max_sal")
).first()

min_sal = bounds["min_sal"]
max_sal = bounds["max_sal"]

df_normalized = df.withColumn(
    "salaire_norm",
    (col("salaire") - min_sal) / (max_sal - min_sal)
)
```

**Standardisation Z-Score (moyenne=0, écart-type=1)**

```python
df_standardized = df.withColumn(
    "salaire_std",
    (col("salaire") - mean_sal) / std_sal
)
```

---

## 10. Restructuration du Schéma

### 10.1 Renommer et réorganiser les colonnes

**Renommer une colonne**

```python
df_renamed = df.withColumnRenamed("nom", "nom_client")
```

**Renommer plusieurs colonnes d'un coup**

```python
renames = {
    "nom"   : "nom_client",
    "ville" : "ville_residence",
    "score" : "score_credit"
}

df_renamed = df
for old_name, new_name in renames.items():
    df_renamed = df_renamed.withColumnRenamed(old_name, new_name)
```

**Sélectionner et réorganiser les colonnes**

```python
# Sélectionner dans l'ordre voulu
df_reordered = df.select("id", "nom", "email", "ville", "age", "salaire")
```

```python
# Supprimer des colonnes inutiles
df_clean = df.drop("date_inscription", "score")
```

**Nettoyer les noms de colonnes (espaces, majuscules)**

```python
# Uniformiser les noms de colonnes en snake_case
import re

def to_snake_case(name):
    name = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', name)
    name = re.sub(r'([a-z\d])([A-Z])', r'\1_\2', name)
    return name.lower().replace(" ", "_").replace("-", "_")

new_cols = [to_snake_case(c) for c in df.columns]
df_renamed = df.toDF(*new_cols)
```

---

### 10.2 Aplatir des structures imbriquées

Les données JSON/API contiennent souvent des colonnes de type `StructType` ou `ArrayType`.

**Aplatir un StructType**

```python
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

# Dataset avec une colonne imbriquée "adresse"
nested_data = [
    (1, "Alice", {"rue": "12 rue de la Paix", "ville": "Paris", "cp": "75001"}),
    (2, "Bob",   {"rue": "5 avenue Foch",     "ville": "Lyon",  "cp": "69006"}),
]
schema = StructType([
    StructField("id",  IntegerType()),
    StructField("nom", StringType()),
    StructField("adresse", StructType([
        StructField("rue",   StringType()),
        StructField("ville", StringType()),
        StructField("cp",    StringType()),
    ]))
])

df_nested = spark.createDataFrame(nested_data, schema)
```

```python
# Extraire chaque sous-champ avec la notation pointée
df_flat = df_nested.withColumn("rue",        col("adresse.rue")) \
                   .withColumn("ville",      col("adresse.ville")) \
                   .withColumn("code_postal", col("adresse.cp")) \
                   .drop("adresse")

df_flat.show(truncate=False)
```

**Aplatir dynamiquement tous les champs d'un StructType**

```python
from pyspark.sql.types import StructType

def flatten_struct(df, struct_col):
    """Aplatit automatiquement tous les champs d'une colonne StructType."""
    struct_fields = df.select(struct_col + ".*").columns
    for field in struct_fields:
        df = df.withColumn(field, col(f"{struct_col}.{field}"))
    return df.drop(struct_col)

df_flat = flatten_struct(df_nested, "adresse")
```

**Exploser un ArrayType**

```python
from pyspark.sql.functions import explode, explode_outer

# Dataset avec une colonne "tags" qui est une liste
array_data = [
    (1, "Alice", ["vip", "premium", "actif"]),
    (2, "Bob",   ["standard"]),
    (3, "Claire", []),   # liste vide
]
df_array = spark.createDataFrame(array_data, ["id", "nom", "tags"])
```

```python
# explode() : crée une ligne par élément (ignore les listes vides)
df_exploded = df_array.withColumn("tag", explode(col("tags")))

# explode_outer() : garde les lignes avec listes vides (tag = null)
df_exploded = df_array.withColumn("tag", explode_outer(col("tags")))

df_exploded.show()
```

```
+---+------+---+
| id|   nom|tag|
+---+------+---+
|  1| Alice|vip|
|  1| Alice|premium|
|  1| Alice|actif|
|  2|   Bob|standard|
|  3|Claire|null|   ← grâce à explode_outer
+---+------+---+
```

---

### 10.3 Pivoter et dé-pivoter

**Pivot — Transformer des lignes en colonnes**

```python
# Dataset long : une métrique par ligne
long_data = [
    (1, "Alice", "salaire",    3200.0),
    (1, "Alice", "age",        29.0),
    (1, "Alice", "score",      85.0),
    (2, "Bob",   "salaire",    2800.0),
    (2, "Bob",   "score",      90.0),
]
df_long = spark.createDataFrame(long_data, ["id", "nom", "metrique", "valeur"])

# Pivoter : une colonne par métrique
df_wide = df_long.groupBy("id", "nom") \
    .pivot("metrique", ["salaire", "age", "score"]) \
    .agg({"valeur": "first"})

df_wide.show()
```

**Dé-pivoter (stack) — Transformer des colonnes en lignes**

```python
from pyspark.sql.functions import stack, lit

# Dataset large → format long
df_wide_data = spark.createDataFrame([
    (1, "Alice", 3200.0, 29, 85),
    (2, "Bob",   2800.0, None, 90),
], ["id", "nom", "salaire", "age", "score"])

# stack() : N colonnes → N lignes
df_melted = df_wide_data.select(
    "id", "nom",
    stack(
        3,                        # nombre de paires
        lit("salaire"), col("salaire"),
        lit("age"),     col("age").cast("double"),
        lit("score"),   col("score").cast("double")
    ).alias("metrique", "valeur")
)

df_melted.show()
```

---

## 11. Nettoyage de Données JSON et Imbriquées

Les APIs et logs produisent souvent des données JSON brutes dans une colonne string.

**Parser une colonne JSON**

```python
from pyspark.sql.functions import from_json, get_json_object
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

# Données brutes avec JSON dans une colonne
json_data = [
    (1, '{"produit": "laptop", "prix": 999.99, "quantite": 2}'),
    (2, '{"produit": "souris", "prix": 29.99,  "quantite": 5}'),
    (3, '{"produit": null,     "prix": null,   "quantite": 1}'),
    (4, 'json_invalide'),   # ← JSON corrompu
]
df_json = spark.createDataFrame(json_data, ["id", "payload"])
```

```python
# Définir le schéma attendu
json_schema = StructType([
    StructField("produit",  StringType()),
    StructField("prix",     DoubleType()),
    StructField("quantite", DoubleType()),
])

# Parser la colonne JSON
df_parsed = df_json.withColumn(
    "data",
    from_json(col("payload"), json_schema)
)

# Extraire les champs
df_final = df_parsed.withColumn("produit",  col("data.produit")) \
                    .withColumn("prix",      col("data.prix")) \
                    .withColumn("quantite",  col("data.quantite")) \
                    .drop("data")

df_final.show(truncate=False)
```

```
+---+--------------------+---------+------+--------+
| id|             payload|  produit|  prix|quantite|
+---+--------------------+---------+------+--------+
|  1|{"produit": "la...|   laptop|999.99|     2.0|
|  2|{"produit": "so...|   souris| 29.99|     5.0|
|  3|{"produit": nul...|     null|  null|     1.0|
|  4|json_invalide       |     null|  null|    null|  ← JSON invalide → tout null
+---+--------------------+---------+------+--------+
```

**Extraire un champ sans schéma (accès direct)**

```python
# Accès direct sans définir de schéma complet
df_json.withColumn(
    "prix",
    get_json_object(col("payload"), "$.prix").cast("double")
)
```

**Détecter les JSON invalides**

```python
# Les JSON invalides → tous les champs null après parsing
# On peut le détecter ainsi
df_invalid_json = df_final.filter(
    col("payload").isNotNull() &
    col("produit").isNull() &
    col("prix").isNull()
)
df_invalid_json.show()
```

---

## 12. Validation des Données — Règles Métier

### 12.1 Validation par contraintes

La validation transforme les règles métier en **flags** sur chaque ligne.

```python
from pyspark.sql.functions import when, col, rlike, trim

# Ajouter une colonne de validation pour chaque règle
df_validated = df \
    .withColumn(
        "age_valide",
        col("age").between(18, 100)
    ) \
    .withColumn(
        "email_valide",
        col("email").rlike("^[\\w._%+\\-]+@[\\w.\\-]+\\.[a-zA-Z]{2,}$")
    ) \
    .withColumn(
        "salaire_valide",
        col("salaire").between(0, 50000)
    ) \
    .withColumn(
        "nom_valide",
        col("nom").isNotNull() & (trim(col("nom")) != "")
    )
```

```python
# Score de qualité global par ligne
df_quality = df_validated.withColumn(
    "qualite_score",
    (col("age_valide").cast("int") +
     col("email_valide").cast("int") +
     col("salaire_valide").cast("int") +
     col("nom_valide").cast("int"))
)

df_quality.select("id", "nom", "qualite_score").show()
```

```python
# Rapport de qualité global
df_validated.select(
    (sum(col("age_valide").cast("int")) / count("*") * 100).alias("pct_age_valide"),
    (sum(col("email_valide").cast("int")) / count("*") * 100).alias("pct_email_valide"),
    (sum(col("salaire_valide").cast("int")) / count("*") * 100).alias("pct_salaire_valide"),
).show()
```

---

### 12.2 Quarantaine des données invalides

> 🏥 **Pattern Quarantaine :** On ne supprime jamais les données invalides sans les archiver. On les sépare en deux flux : données **valides** et données **en quarantaine** (pour analyse ou correction).

```python
# Définir la condition de validité globale
is_valid = (
    col("age_valide") &
    col("email_valide") &
    col("salaire_valide") &
    col("nom_valide")
)

# Séparer les deux flux
df_valide      = df_validated.filter(is_valid)
df_quarantaine = df_validated.filter(~is_valid)

print(f"Données valides      : {df_valide.count()}")
print(f"Données en quarantaine : {df_quarantaine.count()}")
```

```python
# Ajouter une raison de rejet dans la quarantaine
from pyspark.sql.functions import array, when, array_remove

df_quarantaine = df_validated.filter(~is_valid).withColumn(
    "raisons_rejet",
    array_remove(
        array(
            when(~col("age_valide"),     "age_invalide"),
            when(~col("email_valide"),   "email_invalide"),
            when(~col("salaire_valide"), "salaire_invalide"),
            when(~col("nom_valide"),     "nom_manquant"),
        ),
        None
    )
)

df_quarantaine.select("id", "raisons_rejet").show(truncate=False)
```

```
+---+----------------------------+
| id|raisons_rejet               |
+---+----------------------------+
|  4|[age_invalide, email_invalide, salaire_invalide]|
|  9|[nom_manquant]              |
+---+----------------------------+
```

```python
# Sauvegarder la quarantaine pour analyse
df_quarantaine.write.mode("overwrite") \
    .parquet("/data/quarantaine/clients/")

# Sauvegarder les données propres
df_valide.write.mode("overwrite") \
    .parquet("/data/clean/clients/")
```

---

## 13. Nettoyage à Grande Échelle — Optimisations Big Data

Ces techniques sont **indispensables** quand les données font plusieurs dizaines de Go ou plus.

### Cacher les DataFrames fréquemment réutilisés

```python
# Si vous faites plusieurs opérations successives sur le même DataFrame
df_clean.cache()
df_clean.count()   # force la matérialisation du cache

# Toutes les opérations suivantes utilisent le cache
null_count = df_clean.filter(col("nom").isNull()).count()
outlier_count = df_clean.filter(col("salaire") > upper_bound).count()

df_clean.unpersist()   # libérer la mémoire après usage
```

### Repartitionner intelligemment

```python
# Avant nettoyage : s'assurer d'un bon niveau de parallélisme
print("Partitions initiales:", df.rdd.getNumPartitions())

# Augmenter pour un gros volume
df = df.repartition(200)

# Après filtrage massif (beaucoup de lignes supprimées), coalescer
df_clean = df_clean.filter(is_valid).coalesce(50)
# coalesce() évite un shuffle complet contrairement à repartition()
```

### Éviter les transformations répétées

```python
# ❌ Mauvais : chaque action recalcule tout depuis le début
df.filter(col("age") > 18).count()
df.filter(col("age") > 18).show()

# ✅ Bon : on cache après la transformation coûteuse
df_filtered = df.filter(col("age") > 18).cache()
df_filtered.count()
df_filtered.show()
df_filtered.unpersist()
```

### Broadcast pour les petites tables de référence

```python
from pyspark.sql.functions import broadcast

# La table de mapping est petite → la broadcaster sur tous les workers
df_clean = df.join(
    broadcast(df_mapping),
    "ville",
    how="left"
)
# Sans broadcast : shuffle coûteux des deux côtés
# Avec broadcast : la petite table est envoyée à chaque worker une fois
```

### Écriture partitionnée pour les données nettoyées

```python
# Partitionner les données nettoyées par ville et année
df_clean.write \
    .mode("overwrite") \
    .partitionBy("ville", "annee") \
    .parquet("/data/clean/clients/")
# → permet des lectures ultra-rapides avec filtres sur ville/annee
```

### Éviter `collect()` sur de gros volumes

```python
# ❌ Dangereux : ramène tout au driver
all_data = df_clean.collect()

# ✅ Calculer les agrégats côté cluster
mean_value = df_clean.select(mean("salaire")).first()[0]

# ✅ Prendre un échantillon représentatif
sample = df_clean.sample(fraction=0.01, seed=42).collect()

# ✅ Écrire sur disque si on a besoin de tout
df_clean.write.csv("/data/output/")
```

---

## 14. Pipeline de Nettoyage Complet — Cas Réel

Voici un pipeline de nettoyage **bout-en-bout** sur notre dataset. C'est la façon dont vous devriez structurer votre code en production : chaque étape nommée, documentée, et isolée.

```python
from pyspark.sql.functions import (
    col, trim, lower, initcap, when, coalesce,
    regexp_replace, to_date, percentile_approx,
    mean, lit, rlike, row_number, desc, sum
)
from pyspark.sql.window import Window

def etape_1_nettoyage_strings(df):
    """Nettoyage des chaînes : espaces, casse, vides → null."""
    return df \
        .withColumn("nom",   initcap(trim(col("nom")))) \
        .withColumn("email", lower(trim(col("email")))) \
        .withColumn("ville", initcap(lower(trim(col("ville"))))) \
        .withColumn("nom",   when(trim(col("nom"))   == "", None).otherwise(col("nom"))) \
        .withColumn("score", when(trim(col("score")) == "", None).otherwise(col("score")))

def etape_2_gestion_types(df):
    """Conversion des types et nettoyage des valeurs invalides."""
    return df \
        .withColumn("score",
            when(col("score").isin("N/A", "NA", "null", ""), None)
            .otherwise(col("score"))
            .cast("integer")
        ) \
        .withColumn("age",     col("age").cast("integer")) \
        .withColumn("salaire", col("salaire").cast("double"))

def etape_3_gestion_dates(df):
    """Parsing et standardisation des dates."""
    return df.withColumn(
        "date_inscription",
        coalesce(
            to_date(col("date_inscription"), "yyyy-MM-dd"),
            to_date(col("date_inscription"), "dd/MM/yyyy"),
            to_date(col("date_inscription"), "dd-MM-yyyy"),
        )
    )

def etape_4_outliers(df):
    """Traitement des valeurs aberrantes par règles métier."""
    return df \
        .withColumn("age",
            when(col("age").between(18, 100), col("age")).otherwise(None)
        ) \
        .withColumn("salaire",
            when(col("salaire").between(0, 50000), col("salaire")).otherwise(None)
        )

def etape_5_imputation(df):
    """Imputation des valeurs manquantes."""
    # Calculer les valeurs d'imputation
    median_age     = df.select(percentile_approx("age", 0.5)).first()[0]
    mean_salaire   = df.select(mean("salaire")).first()[0]

    return df.fillna({
        "age"    : int(median_age),
        "salaire": round(mean_salaire, 2),
        "ville"  : "Non renseigné",
    })

def etape_6_deduplication(df):
    """Dédoublonnage avec conservation de l'enregistrement le plus complet."""
    window = Window.partitionBy("email").orderBy(desc("date_inscription"))
    return df \
        .withColumn("rank", row_number().over(window)) \
        .filter(col("rank") == 1) \
        .drop("rank")

def etape_7_validation(df):
    """Ajout des flags de validation métier."""
    return df \
        .withColumn("email_valide",
            col("email").rlike("^[\\w._%+\\-]+@[\\w.\\-]+\\.[a-zA-Z]{2,}$")
        ) \
        .withColumn("age_valide",     col("age").isNotNull()) \
        .withColumn("salaire_valide", col("salaire").isNotNull())
```

```python
# Exécution du pipeline complet
df_result = df
df_result.cache()

print("=== PIPELINE DE NETTOYAGE ===")
print(f"[0] Lignes initiales   : {df_result.count()}")

df_result = etape_1_nettoyage_strings(df_result)
print(f"[1] Après strings      : {df_result.count()}")

df_result = etape_2_gestion_types(df_result)
df_result = etape_3_gestion_dates(df_result)
df_result = etape_4_outliers(df_result)
df_result = etape_5_imputation(df_result)

df_result = etape_6_deduplication(df_result)
print(f"[6] Après dédup        : {df_result.count()}")

df_result = etape_7_validation(df_result)

print(f"\n[✅] Lignes finales     : {df_result.count()}")
df_result.show(truncate=False)
```

```python
# Rapport final de qualité
print("\n=== RAPPORT QUALITÉ ===")
total_clean = df_result.count()
df_result.select(
    (sum(col("email_valide").cast("int")) / total_clean * 100).alias("% emails valides"),
    (sum(col("age_valide").cast("int"))   / total_clean * 100).alias("% ages renseignés"),
    (sum(col("salaire_valide").cast("int")) / total_clean * 100).alias("% salaires valides"),
).show()
```

---

## 15. Récapitulatif des Fonctions Essentielles

### Fonctions de détection

| Besoin | Fonction | Exemple |
|--------|----------|---------|
| Détecter null | `isNull()` | `col("x").isNull()` |
| Détecter non-null | `isNotNull()` | `col("x").isNotNull()` |
| Chaîne vide | `trim() == ""` | `trim(col("x")) == ""` |
| NaN (float) | `isnan()` | `isnan(col("x"))` |
| Dans une liste | `isin()` | `col("x").isin("a", "b")` |
| Pattern regex | `rlike()` | `col("x").rlike("^\\d+$")` |

### Fonctions de remplacement

| Besoin | Fonction | Exemple |
|--------|----------|---------|
| Remplir les nulls | `fillna()` | `df.fillna({"col": 0})` |
| Premier non-null | `coalesce()` | `coalesce(col("a"), col("b"), lit(0))` |
| Si/sinon | `when().otherwise()` | `when(cond, v1).otherwise(v2)` |
| Remplacer regex | `regexp_replace()` | `regexp_replace(col("x"), "\\s+", " ")` |

### Fonctions de nettoyage texte

| Besoin | Fonction | Exemple |
|--------|----------|---------|
| Supprimer espaces | `trim()` | `trim(col("nom"))` |
| Minuscules | `lower()` | `lower(col("email"))` |
| Majuscules | `upper()` | `upper(col("code"))` |
| 1ère lettre majuscule | `initcap()` | `initcap(col("nom"))` |
| Extraire regex | `regexp_extract()` | `regexp_extract(col("x"), "(\\d+)", 1)` |
| Padding à gauche | `lpad()` | `lpad(col("cp"), 5, "0")` |
| Concaténer | `concat_ws()` | `concat_ws("-", col("a"), col("b"))` |

### Fonctions de type et date

| Besoin | Fonction | Exemple |
|--------|----------|---------|
| Changer le type | `cast()` | `col("x").cast("integer")` |
| Parser une date | `to_date()` | `to_date(col("d"), "yyyy-MM-dd")` |
| Parser timestamp | `to_timestamp()` | `to_timestamp(col("d"), "yyyy-MM-dd HH:mm:ss")` |
| Différence de jours | `datediff()` | `datediff(current_date(), col("d"))` |
| Extraire l'année | `year()` | `year(col("date"))` |

### Fonctions de déduplication

| Besoin | Fonction | Exemple |
|--------|----------|---------|
| Lignes distinctes | `distinct()` | `df.distinct()` |
| Supprimer doublons | `dropDuplicates()` | `df.dropDuplicates(["email"])` |
| Doublons avec priorité | `row_number().over(Window)` | Voir section 4.3 |

---

> 🏁 **Conclusion**  
> Le nettoyage de données n'est jamais une opération unique et linéaire.  
> C'est un **cycle itératif** : explorer → nettoyer → valider → re-explorer.  
> Les outils présentés ici couvrent 95% des cas rencontrés en production.  
> Le 5% restant, c'est la connaissance **métier** — aucune fonction Spark ne peut la remplacer.  
> La vraie maîtrise, c'est savoir **quand appliquer quelle technique** selon le contexte.
