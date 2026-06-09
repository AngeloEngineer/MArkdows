# 📘 Guide Complet des Opérations sur les DataFrames PySpark
### *Référence Senior — Manipulation, Transformation & Exploitation des DataFrames*

> **Version :** PySpark 3.5.x (2024–2025)  
> **Niveau :** Intermédiaire à Expert  
> **Périmètre :** Manipulation de données — Zéro ML/IA  

---

## 📋 Table des Matières

1. [Fondamentaux — SparkSession & Architecture](#1-fondamentaux--sparksession--architecture)
2. [Création de DataFrames](#2-création-de-dataframes)
3. [Schémas & Types de Données](#3-schémas--types-de-données)
4. [Inspection & Exploration](#4-inspection--exploration)
5. [Sélection de Colonnes — `select` & Expressions](#5-sélection-de-colonnes--select--expressions)
6. [Filtrage — `filter` / `where`](#6-filtrage--filter--where)
7. [Transformations de Colonnes](#7-transformations-de-colonnes)
8. [Agrégations — `groupBy` & `agg`](#8-agrégations--groupby--agg)
9. [Pivot & Unpivot](#9-pivot--unpivot)
10. [Jointures](#10-jointures)
11. [Fonctions de Fenêtrage (Window Functions)](#11-fonctions-de-fenêtrage-window-functions)
12. [Opérations sur les Chaînes de Caractères](#12-opérations-sur-les-chaînes-de-caractères)
13. [Opérations sur les Dates & Timestamps](#13-opérations-sur-les-dates--timestamps)
14. [Gestion des Valeurs Nulles](#14-gestion-des-valeurs-nulles)
15. [Types Complexes — Array, Map, Struct](#15-types-complexes--array-map-struct)
16. [Opérations Ensemblistes](#16-opérations-ensemblistes)
17. [Tri, Déduplication & Rang](#17-tri-déduplication--rang)
18. [UDFs — Fonctions Définies par l'Utilisateur](#18-udfs--fonctions-définies-par-lutilisateur)
19. [SQL sur DataFrames](#19-sql-sur-dataframes)
20. [Lecture & Écriture (I/O)](#20-lecture--écriture-io)
21. [Partitionnement & Bucketing](#21-partitionnement--bucketing)
22. [Optimisation & Catalyst Explain](#22-optimisation--catalyst-explain)
23. [Anti-Patterns & Pièges Classiques](#23-anti-patterns--pièges-classiques)
24. [Récapitulatif — Toutes les Fonctions par Catégorie](#24-récapitulatif--toutes-les-fonctions-par-catégorie)

---

## 1. Fondamentaux — SparkSession & Architecture

### Architecture DataFrame

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        ARCHITECTURE DATAFRAME                           │
│                                                                         │
│  DataFrame = RDD[Row] + Schema (StructType)                             │
│                                                                         │
│  Code PySpark (Python)                                                  │
│       │                                                                 │
│       ▼                                                                 │
│  Unresolved Logical Plan  ← Parsing de l'AST                           │
│       │                                                                 │
│       ▼  [Analysis — Catalog]                                           │
│  Resolved Logical Plan   ← Résolution des noms, types                  │
│       │                                                                 │
│       ▼  [Optimization — Catalyst]                                      │
│  Optimized Logical Plan  ← Predicate pushdown, column pruning…         │
│       │                                                                 │
│       ▼  [Planning — Spark Planner]                                     │
│  Physical Plan(s)         ← SortMergeJoin vs BroadcastHashJoin…        │
│       │                                                                 │
│       ▼  [Code Gen — Tungsten]                                          │
│  Bytecode JVM             ← Exécution optimisée                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Initialisation

```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql import Window

# ── Configuration production ──────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("DataFrame_Operations_Guide") \
    .master("local[*]") \
    .config("spark.driver.memory",              "4g") \
    .config("spark.executor.memory",            "8g") \
    .config("spark.executor.cores",             "4") \
    .config("spark.sql.shuffle.partitions",     "200") \
    .config("spark.sql.adaptive.enabled",       "true") \   # AQE (Spark 3.x)
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .config("spark.sql.adaptive.skewJoin.enabled",           "true") \
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# Accès au SparkContext sous-jacent
sc = spark.sparkContext

print(f"Spark version : {spark.version}")
print(f"AQE activé    : {spark.conf.get('spark.sql.adaptive.enabled')}")
```

### Imports de référence (à placer en tête de tout script)

```python
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F        # ← TOUJOURS utiliser ce préfixe
from pyspark.sql import types as T

# Fonctions les plus courantes (import direct si souhaité)
from pyspark.sql.functions import (
    col, lit, expr,
    when, coalesce, isnull, isnan, nullif,
    count, countDistinct, sum, avg, mean, min, max,
    first, last, collect_list, collect_set,
    concat, concat_ws, split, trim, lower, upper, regexp_replace, regexp_extract,
    to_date, to_timestamp, date_format, datediff, months_between, add_months,
    year, month, dayofmonth, hour, minute, second, dayofweek, weekofyear,
    array, array_contains, explode, explode_outer, posexplode,
    map_keys, map_values, struct,
    row_number, rank, dense_rank, lag, lead, ntile,
    sum as window_sum, avg as window_avg,
    monotonically_increasing_id, hash, md5, sha1,
    round, floor, ceil, abs, sqrt, pow, log, log2, log10,
    broadcast, spark_partition_id
)
```

---

## 2. Création de DataFrames

### 2.1 Depuis une collection Python

```python
# ── Méthode 1 : Liste de tuples + inférence de schéma ─────────────────────────
data = [
    (1, "Alice",  "Engineering", 95000.0, "2021-03-15"),
    (2, "Bob",    "Marketing",   78000.0, "2020-07-01"),
    (3, "Carol",  "Engineering", 110000.0,"2019-11-20"),
    (4, "Dave",   "Marketing",   85000.0, "2022-01-10"),
    (5, "Eve",    "Engineering", 92000.0, "2021-09-05"),
    (6, "Frank",  "HR",          72000.0, "2023-02-28"),
]
columns = ["id", "name", "department", "salary", "hire_date"]

df = spark.createDataFrame(data, schema=columns)
df.show()
# +---+-----+-----------+--------+----------+
# | id| name| department|  salary| hire_date|
# +---+-----+-----------+--------+----------+
# |  1|Alice|Engineering| 95000.0|2021-03-15|
# ...

# ── Méthode 2 : Liste de dictionnaires ────────────────────────────────────────
records = [
    {"id": 1, "product": "Laptop",  "price": 1299.99, "stock": 45},
    {"id": 2, "product": "Phone",   "price":  899.99, "stock": 120},
    {"id": 3, "product": "Tablet",  "price":  499.99, "stock": 0},
]
df_products = spark.createDataFrame(records)
df_products.printSchema()
# root
#  |-- id: long (nullable = true)
#  |-- price: double (nullable = true)
#  |-- product: string (nullable = true)
#  |-- stock: long (nullable = true)

# ── Méthode 3 : Depuis un pandas DataFrame ────────────────────────────────────
import pandas as pd

pdf = pd.DataFrame({
    "country": ["FR", "US", "JP", "DE"],
    "gdp_T":   [2.78, 25.46, 4.23, 4.07],
    "pop_M":   [67.8, 335.0, 125.7, 84.1],
})
df_from_pandas = spark.createDataFrame(pdf)

# ── Méthode 4 : Depuis un RDD ─────────────────────────────────────────────────
from pyspark.sql import Row

rdd = sc.parallelize([
    Row(id=1, name="Alice", score=95.5),
    Row(id=2, name="Bob",   score=78.2),
])
df_from_rdd = spark.createDataFrame(rdd)

# ── Méthode 5 : Créer un DataFrame vide avec schéma ──────────────────────────
schema = T.StructType([
    T.StructField("id",     T.LongType(),   nullable=False),
    T.StructField("name",   T.StringType(), nullable=True),
    T.StructField("salary", T.DoubleType(), nullable=True),
])
df_empty = spark.createDataFrame([], schema=schema)
print(f"Lignes : {df_empty.count()}")  # 0
```

### 2.2 Depuis des fichiers

```python
# ── CSV ───────────────────────────────────────────────────────────────────────
df_csv = spark.read \
    .option("header",          "true") \
    .option("inferSchema",     "true") \
    .option("sep",             ",") \
    .option("encoding",        "UTF-8") \
    .option("nullValue",       "NA") \
    .option("nanValue",        "NaN") \
    .option("multiLine",       "false") \
    .option("escape",          '"') \
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss") \
    .csv("file:///data/employees.csv")

# Avec schéma explicite (recommandé en prod pour éviter l'inférence coûteuse)
schema_emp = T.StructType([
    T.StructField("id",         T.IntegerType(), False),
    T.StructField("name",       T.StringType(),  True),
    T.StructField("department", T.StringType(),  True),
    T.StructField("salary",     T.DoubleType(),  True),
    T.StructField("hire_date",  T.DateType(),    True),
])
df_csv_typed = spark.read.schema(schema_emp).csv("file:///data/employees.csv",
                                                  header=True)

# ── JSON ──────────────────────────────────────────────────────────────────────
df_json = spark.read \
    .option("multiLine",       "true") \
    .option("allowComments",   "true") \
    .option("allowUnquotedFieldNames", "true") \
    .json("file:///data/events.json")

# JSON Lines (JSONL) — format le plus commun en streaming/logs
df_jsonl = spark.read.json("file:///data/events.jsonl")  # 1 JSON par ligne

# ── Parquet — Format colonne recommandé en production ─────────────────────────
df_parquet = spark.read.parquet("hdfs:///data/events/year=2024/")
# Spark lit automatiquement le partitionnement Hive-style (year=2024/month=01/...)

# ── ORC ───────────────────────────────────────────────────────────────────────
df_orc = spark.read.orc("hdfs:///data/warehouse/")

# ── Avro ──────────────────────────────────────────────────────────────────────
df_avro = spark.read.format("avro").load("hdfs:///data/kafka-sink/")

# ── Delta Lake (si disponible) ────────────────────────────────────────────────
df_delta = spark.read.format("delta").load("hdfs:///data/delta/events/")
# Lecture d'une version précise (Time Travel)
df_delta_v5 = spark.read.format("delta").option("versionAsOf", "5") \
              .load("hdfs:///data/delta/events/")

# ── JDBC (bases de données relationnelles) ────────────────────────────────────
df_jdbc = spark.read.format("jdbc") \
    .option("url",      "jdbc:postgresql://db-host:5432/mydb") \
    .option("dbtable",  "public.orders") \
    .option("user",     "spark_user") \
    .option("password", "secret") \
    .option("driver",   "org.postgresql.Driver") \
    .option("numPartitions", "20") \
    .option("partitionColumn", "order_id") \
    .option("lowerBound", "1") \
    .option("upperBound", "1000000") \
    .load()

# Requête SQL directe au lieu de la table entière
df_jdbc_query = spark.read.format("jdbc") \
    .option("url",   "jdbc:postgresql://db-host:5432/mydb") \
    .option("dbtable", "(SELECT * FROM orders WHERE status = 'ACTIVE') AS t") \
    .load()
```

---

## 3. Schémas & Types de Données

### 3.1 Définir des schémas explicites

```python
# ── Tous les types disponibles ────────────────────────────────────────────────
full_schema = T.StructType([
    # Types numériques
    T.StructField("id",          T.LongType(),    nullable=False),
    T.StructField("age",         T.IntegerType(), nullable=True),
    T.StructField("score",       T.FloatType(),   nullable=True),
    T.StructField("price",       T.DoubleType(),  nullable=True),
    T.StructField("amount",      T.DecimalType(precision=18, scale=4), True),
    T.StructField("count",       T.ShortType(),   nullable=True),
    T.StructField("big_count",   T.LongType(),    nullable=True),

    # Types textuels
    T.StructField("name",        T.StringType(),  nullable=True),
    T.StructField("payload",     T.BinaryType(),  nullable=True),

    # Types temporels
    T.StructField("event_date",  T.DateType(),       nullable=True),
    T.StructField("event_ts",    T.TimestampType(),  nullable=True),

    # Type booléen
    T.StructField("is_active",   T.BooleanType(), nullable=True),

    # Types complexes
    T.StructField("tags",        T.ArrayType(T.StringType()),  nullable=True),
    T.StructField("metadata",    T.MapType(T.StringType(), T.StringType()), True),
    T.StructField("address",     T.StructType([
        T.StructField("street",  T.StringType(), True),
        T.StructField("city",    T.StringType(), True),
        T.StructField("country", T.StringType(), True),
        T.StructField("zip",     T.StringType(), True),
    ]), True),

    # Array de structs
    T.StructField("orders", T.ArrayType(T.StructType([
        T.StructField("order_id", T.StringType(), True),
        T.StructField("amount",   T.DoubleType(), True),
    ])), True),
])

df_full = spark.createDataFrame([], schema=full_schema)
df_full.printSchema()
```

### 3.2 DDL String (alternative compacte)

```python
# Schéma sous forme de chaîne DDL-style
schema_ddl = """
    id BIGINT NOT NULL,
    name STRING,
    salary DOUBLE,
    hire_date DATE,
    tags ARRAY<STRING>,
    metadata MAP<STRING, STRING>,
    address STRUCT<street: STRING, city: STRING, country: STRING>
"""

df_ddl = spark.createDataFrame([], schema=schema_ddl)
df_ddl.printSchema()

# Conversion DDL → StructType
from pyspark.sql.types import _parse_datatype_string
schema_obj = T.StructType.fromDDL(schema_ddl)
```

### 3.3 Manipulation de schémas

```python
df = spark.createDataFrame(data, columns)

# ── Inspecter le schéma ───────────────────────────────────────────────────────
df.printSchema()                      # Arbre formaté
print(df.schema)                      # StructType Python
print(df.schema.json())               # JSON du schéma
print(df.dtypes)                      # [(name, dtype_str), ...]
print(df.schema.fieldNames())         # ['id', 'name', 'department', ...]

# Accéder à un champ spécifique
salary_field = df.schema["salary"]
print(salary_field.dataType)          # DoubleType()
print(salary_field.nullable)          # True

# ── Vérifier si une colonne existe ────────────────────────────────────────────
print("salary" in df.columns)        # True
print("bonus"  in df.columns)        # False

# ── Évoluer un schéma : ajouter des colonnes nulles ──────────────────────────
df_evolved = df.withColumn("bonus", F.lit(None).cast(T.DoubleType()))
```

---

## 4. Inspection & Exploration

```python
df = spark.createDataFrame(data, columns)

# ══════════════════════════════════════════════════════════════════
# AFFICHAGE
# ══════════════════════════════════════════════════════════════════

df.show()                       # 20 premières lignes (défaut)
df.show(n=5)                    # 5 premières lignes
df.show(5, truncate=False)      # Sans troncature des longues valeurs
df.show(5, truncate=50)         # Tronquer à 50 caractères
df.show(5, vertical=True)       # Affichage vertical (une colonne par ligne)

# ── Récupérer en local ────────────────────────────────────────────────────────
rows    = df.collect()              # List[Row] — ATTENTION : tout en mémoire driver
rows_5  = df.take(5)               # List[Row] — 5 premières lignes
row_1   = df.first()               # Row — 1ère ligne seulement
head_3  = df.head(3)               # List[Row] — alias de take(3)

# Convertir Row en dict
row_dict = df.first().asDict()
# {'id': 1, 'name': 'Alice', 'department': 'Engineering', 'salary': 95000.0, ...}

# Convertir vers pandas (pour affichage local, notebooks)
pdf = df.toPandas()                 # ⚠️ Tout ramène au driver

# ══════════════════════════════════════════════════════════════════
# MÉTA-INFORMATIONS
# ══════════════════════════════════════════════════════════════════

print(df.count())               # Nombre de lignes
print(len(df.columns))          # Nombre de colonnes
print(df.columns)               # Liste des noms de colonnes
print(df.dtypes)                # [(col, dtype)]
df.printSchema()                # Schéma arboré

# ── Statistiques descriptives ──────────────────────────────────────────────────
df.describe().show()
# Calcule count, mean, stddev, min, max pour colonnes numériques ET string

df.describe("salary", "id").show()  # Sur colonnes spécifiques

# summary() — Plus complet que describe() (inclut les percentiles)
df.select("salary").summary().show()
# Inclut : count, mean, stddev, min, 25%, 50%, 75%, max

df.select("salary", "id").summary("count", "mean", "min", "50%", "max").show()

# ── Distribution des partitions ───────────────────────────────────────────────
print(df.rdd.getNumPartitions())    # Nombre de partitions actuelles

# Voir la taille de chaque partition
from pyspark.sql.functions import spark_partition_id

df.withColumn("partition_id", spark_partition_id()) \
  .groupBy("partition_id") \
  .count() \
  .orderBy("partition_id") \
  .show()

# ══════════════════════════════════════════════════════════════════
# EXPLORATION RAPIDE
# ══════════════════════════════════════════════════════════════════

# Valeurs distinctes d'une colonne
df.select("department").distinct().show()

# Comptage par valeur
df.groupBy("department").count().orderBy(F.desc("count")).show()

# Valeurs nulles par colonne
null_counts = df.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in df.columns
])
null_counts.show()

# Taux de remplissage (%)
fill_rates = df.select([
    F.round(
        F.count(F.when(F.col(c).isNotNull(), c)) / F.count(F.lit(1)) * 100, 2
    ).alias(c)
    for c in df.columns
])
fill_rates.show()

# ── Plan d'exécution ──────────────────────────────────────────────────────────
df.explain()                    # Physical plan seulement
df.explain(True)                # Parsed + Analyzed + Optimized + Physical
df.explain("extended")          # Identique à True
df.explain("codegen")           # Code généré par Tungsten
df.explain("cost")              # Avec estimations de coût
df.explain("formatted")         # Format plus lisible (Spark 3.x)
```

---

## 5. Sélection de Colonnes — `select` & Expressions

### 5.1 Les façons de référencer une colonne

```python
df = spark.createDataFrame(data, columns)

# ── 4 façons équivalentes d'accéder à une colonne ─────────────────────────────
df.select("name")                      # String — le plus simple
df.select(df["name"])                  # Attribut DataFrame
df.select(df.name)                     # Attribut Python (attention aux noms spéciaux)
df.select(F.col("name"))               # col() — le plus flexible et recommandé
df.select(F.expr("name"))              # expr() — SQL string

# ── col() vs expr() ───────────────────────────────────────────────────────────
# col()  → référence brute à une colonne
# expr() → expression SQL complète (calculs, conditions, fonctions...)

df.select(F.col("salary") * 1.1)               # col() avec opération
df.select(F.expr("salary * 1.1"))              # expr() équivalent
df.select(F.expr("salary * 1.1 AS new_salary"))  # expr() avec alias
df.select(F.expr("CASE WHEN salary > 90000 THEN 'Senior' ELSE 'Junior' END AS level"))
```

### 5.2 `select()` — Sélection et transformation

```python
# ── Sélection simple ───────────────────────────────────────────────────────────
df.select("id", "name", "salary").show(3)

# ── Sélection avec alias ─────────────────────────────────────────────────────
df.select(
    F.col("id"),
    F.col("name").alias("employee_name"),
    F.col("salary").alias("annual_salary"),
    (F.col("salary") / 12).alias("monthly_salary"),
).show(3)

# ── Sélection de toutes les colonnes sauf certaines ──────────────────────────
all_except_date = [c for c in df.columns if c != "hire_date"]
df.select(all_except_date).show(3)

# ── Sélection avec le wildcard * ─────────────────────────────────────────────
df.select("*").show(3)                          # Toutes les colonnes
df.select("*", (F.col("salary") * 12).alias("monthly")).show(3)  # + nouvelle

# ── Sélection dynamique par type ─────────────────────────────────────────────
# Garder seulement les colonnes numériques
numeric_cols = [f.name for f in df.schema.fields
                if isinstance(f.dataType, (T.IntegerType, T.LongType,
                                           T.DoubleType, T.FloatType))]
df.select(numeric_cols).show()

# ── selectExpr() — select avec des expressions SQL ───────────────────────────
df.selectExpr(
    "id",
    "upper(name) AS name_upper",
    "salary / 12 AS monthly_salary",
    "CASE WHEN salary > 90000 THEN 'Senior' ELSE 'Junior' END AS level",
    "year(to_date(hire_date)) AS hire_year",
).show(3)
```

### 5.3 `withColumn()` — Ajouter / Modifier une colonne

```python
# ── Ajouter une colonne calculée ──────────────────────────────────────────────
df2 = df.withColumn("monthly_salary", F.col("salary") / 12)
df3 = df2.withColumn("bonus_eligible", F.col("salary") > 80000)
df4 = df3.withColumn("seniority",
    F.when(F.col("salary") > 100000, "Senior")
     .when(F.col("salary") > 80000,  "Mid")
     .otherwise("Junior")
)

# ── Remplacer une colonne existante (même nom) ────────────────────────────────
df_upper = df.withColumn("name", F.upper(F.col("name")))

# ── Ajouter plusieurs colonnes : withColumns() (Spark 3.3+) ─────────────────
df_multi = df.withColumns({
    "monthly_salary": F.col("salary") / 12,
    "bonus":          F.col("salary") * 0.1,
    "name_upper":     F.upper(F.col("name")),
})
# Note : Avant Spark 3.3, chaîner plusieurs withColumn()
# ⚠️ Éviter de chaîner trop de withColumn() (crée des plans profonds)

# ── Renommer une colonne : withColumnRenamed() ────────────────────────────────
df_renamed = df.withColumnRenamed("hire_date", "start_date") \
               .withColumnRenamed("salary", "annual_salary")

# Renommer plusieurs colonnes d'un coup (pattern)
rename_map = {"hire_date": "start_date", "salary": "annual_salary"}
df_multi_renamed = df
for old, new in rename_map.items():
    df_multi_renamed = df_multi_renamed.withColumnRenamed(old, new)

# ── Supprimer une colonne : drop() ────────────────────────────────────────────
df_dropped  = df.drop("hire_date")
df_dropped2 = df.drop("hire_date", "department")
df_dropped3 = df.drop(df["hire_date"])  # Par référence de colonne
```

### 5.4 Casting de types

```python
# ── cast() — conversion explicite de type ────────────────────────────────────
df_cast = df.withColumn("id",       F.col("id").cast(T.LongType())) \
            .withColumn("salary",   F.col("salary").cast("decimal(18,2)")) \
            .withColumn("hire_date", F.col("hire_date").cast(T.DateType()))

# Formes équivalentes
F.col("salary").cast(T.DoubleType())
F.col("salary").cast("double")
F.col("salary").cast("float")
F.col("salary").cast("string")
F.col("salary").cast("integer")
F.col("salary").cast("long")
F.col("salary").cast("boolean")

# ── Cas pratique : Corriger une inférence de schéma ──────────────────────────
df_raw = spark.createDataFrame([("1", "29.99", "2024-01-15")],
                                ["id", "price", "date"])
df_raw.printSchema()  # Tout en string

df_typed = df_raw \
    .withColumn("id",    F.col("id").cast("integer")) \
    .withColumn("price", F.col("price").cast("double")) \
    .withColumn("date",  F.to_date(F.col("date"), "yyyy-MM-dd"))

df_typed.printSchema()
# id: integer, price: double, date: date
```

---

## 6. Filtrage — `filter` / `where`

> `filter()` et `where()` sont strictement équivalents. Par convention, utilisez `where()` pour les expressions SQL-like et `filter()` pour les expressions Python.

### 6.1 Syntaxes de base

```python
df = spark.createDataFrame(data, columns)

# ── Les 4 syntaxes équivalentes ───────────────────────────────────────────────
df.filter("salary > 80000")                         # SQL string
df.filter(F.col("salary") > 80000)                  # col() expression
df.filter(df["salary"] > 80000)                     # DataFrame column
df.where("salary > 80000")                          # where() = filter()

# ── Opérateurs de comparaison ─────────────────────────────────────────────────
df.filter(F.col("salary") == 95000.0)
df.filter(F.col("salary") != 95000.0)
df.filter(F.col("salary") >  90000)
df.filter(F.col("salary") >= 90000)
df.filter(F.col("salary") <  80000)
df.filter(F.col("salary") <= 80000)

# ── Opérateurs logiques ───────────────────────────────────────────────────────
# AND — utiliser & avec parenthèses OBLIGATOIRES
df.filter((F.col("salary") > 80000) & (F.col("department") == "Engineering"))
df.filter("salary > 80000 AND department = 'Engineering'")

# OR  — utiliser |
df.filter((F.col("department") == "Engineering") | (F.col("salary") > 100000))
df.filter("department = 'Engineering' OR salary > 100000")

# NOT — utiliser ~
df.filter(~(F.col("department") == "HR"))
df.filter("NOT department = 'HR'")

# Combinaisons complexes
df.filter(
    (F.col("salary") > 80000) &
    ((F.col("department") == "Engineering") | (F.col("department") == "Marketing")) &
    ~(F.col("name").startswith("D"))
)
```

### 6.2 Opérateurs spéciaux

```python
# ── isin() — Filtre sur une liste de valeurs ──────────────────────────────────
df.filter(F.col("department").isin("Engineering", "Marketing"))
df.filter(F.col("department").isin(["Engineering", "Marketing"]))  # Depuis liste
df.filter(~F.col("department").isin("HR", "Finance"))  # NOT IN

# ── between() — Intervalle inclusif [min, max] ────────────────────────────────
df.filter(F.col("salary").between(80000, 100000))
# Équivalent à : salary >= 80000 AND salary <= 100000

# ── like() / ilike() / rlike() — Pattern matching ────────────────────────────
df.filter(F.col("name").like("A%"))         # Commence par A
df.filter(F.col("name").like("%e"))         # Se termine par e
df.filter(F.col("name").like("%li%"))       # Contient "li"
df.filter(F.col("name").ilike("alice"))     # Case-insensitive (Spark 3.3+)
df.filter(F.col("name").rlike("^[AEI]"))    # Regex : commence par A, E ou I
df.filter(F.col("name").rlike("^[A-C].*e$")) # Regex complexe

# ── contains() / startswith() / endswith() ────────────────────────────────────
df.filter(F.col("name").contains("li"))
df.filter(F.col("name").startswith("A"))
df.filter(F.col("name").endswith("e"))

# ── isNull() / isNotNull() ───────────────────────────────────────────────────
df.filter(F.col("salary").isNull())
df.filter(F.col("salary").isNotNull())
df.filter(F.isnull("salary"))           # Version fonction

# ── isNaN() — Pour les valeurs NaN (float) ────────────────────────────────────
df.filter(F.isnan("salary"))
df.filter(~F.isnan("salary"))

# ── Filtres sur dates ────────────────────────────────────────────────────────
df.filter(F.col("hire_date") > F.lit("2021-01-01").cast("date"))
df.filter(F.year(F.col("hire_date")) == 2021)
df.filter(F.col("hire_date").between("2020-01-01", "2022-12-31"))
```

### 6.3 Filtres avancés

```python
# ── Filtre sur colonnes de type Array ─────────────────────────────────────────
df_with_tags = spark.createDataFrame([
    (1, ["python", "spark", "scala"]),
    (2, ["java", "hadoop"]),
    (3, ["python", "kafka"]),
], ["id", "skills"])

# Contient un élément spécifique
df_with_tags.filter(F.array_contains(F.col("skills"), "python")).show()

# ── Filtre sur colonnes imbriquées (Struct) ───────────────────────────────────
df_nested = spark.createDataFrame([
    (1, {"city": "Paris",    "country": "FR"}),
    (2, {"city": "New York", "country": "US"}),
    (3, {"city": "Berlin",   "country": "DE"}),
], ["id", "address"])

df_nested.filter(F.col("address.country") == "FR").show()
df_nested.filter(F.col("address")["country"] == "FR").show()  # Équivalent

# ── Filtre avec when() pour null-safe ────────────────────────────────────────
df_with_nulls = spark.createDataFrame([
    (1, "Alice",  90000.0),
    (2, "Bob",    None),
    (3, "Carol",  110000.0),
], ["id", "name", "salary"])

# Garder les lignes où salary > 80000 OU où salary est null
df_with_nulls.filter(
    (F.col("salary") > 80000) | F.col("salary").isNull()
).show()

# ── eqNullSafe() — Comparaison null-safe (true si les deux sont null) ─────────
df_with_nulls.filter(F.col("salary").eqNullSafe(None)).show()
```

---

## 7. Transformations de Colonnes

### 7.1 `when()` / `otherwise()` — Expressions conditionnelles

```python
# ── Structure de base ─────────────────────────────────────────────────────────
df.withColumn("level",
    F.when(F.col("salary") > 100000, "Senior")
     .when(F.col("salary") > 85000,  "Mid-Senior")
     .when(F.col("salary") > 70000,  "Mid")
     .otherwise("Junior")
).show()

# ── Conditions multiples sur plusieurs colonnes ───────────────────────────────
df.withColumn("label",
    F.when(
        (F.col("department") == "Engineering") & (F.col("salary") > 90000),
        "Senior Engineer"
    ).when(
        (F.col("department") == "Engineering") & (F.col("salary") <= 90000),
        "Junior Engineer"
    ).when(
        F.col("department") == "Marketing",
        "Marketing"
    ).otherwise("Other")
).show()

# ── when() pour remplacer des valeurs ────────────────────────────────────────
# Remplacer "HR" par "Human Resources"
df.withColumn("dept_full",
    F.when(F.col("department") == "HR",          "Human Resources")
     .when(F.col("department") == "Engineering", "Tech")
     .otherwise(F.col("department"))  # Garder la valeur originale
).show()

# ── when() avec null ─────────────────────────────────────────────────────────
df.withColumn("salary_display",
    F.when(F.col("salary").isNull(), "N/A")
     .otherwise(F.col("salary").cast("string"))
)
```

### 7.2 Opérations arithmétiques

```python
df.withColumn("monthly_salary",    F.col("salary") / 12) \
  .withColumn("yearly_bonus",      F.col("salary") * 0.15) \
  .withColumn("salary_with_bonus", F.col("salary") + F.col("salary") * 0.15) \
  .withColumn("salary_modulo",     F.col("salary") % 10000) \
  .withColumn("salary_power",      F.pow(F.col("salary"), 2)) \
  .show()

# Fonctions mathématiques
df.withColumn("log_salary",  F.log(F.col("salary"))) \
  .withColumn("sqrt_salary", F.sqrt(F.col("salary"))) \
  .withColumn("abs_val",     F.abs(F.col("salary"))) \
  .withColumn("rounded",     F.round(F.col("salary") / 1000, 2)) \
  .withColumn("floored",     F.floor(F.col("salary") / 10000)) \
  .withColumn("ceiled",      F.ceil(F.col("salary")  / 10000)) \
  .show()
```

### 7.3 Fonctions utilitaires sur colonnes

```python
# ── lit() — Valeur littérale constante ────────────────────────────────────────
df.withColumn("currency",   F.lit("USD")) \
  .withColumn("multiplier", F.lit(1.1)) \
  .withColumn("flag",       F.lit(True)) \
  .withColumn("null_col",   F.lit(None).cast("string")) \
  .show()

# ── coalesce() — Premier non-null ────────────────────────────────────────────
df_nulls = spark.createDataFrame([
    (1, None,   "backup_1"),
    (2, "main", "backup_2"),
    (3, None,   None),
], ["id", "primary_val", "backup_val"])

df_nulls.withColumn("value",
    F.coalesce(F.col("primary_val"), F.col("backup_val"), F.lit("DEFAULT"))
).show()
# 1 → backup_1, 2 → main, 3 → DEFAULT

# ── nullif() — Retourner null si deux valeurs sont égales ─────────────────────
df.withColumn("dept_checked",
    F.nullif(F.col("department"), F.lit("HR"))  # HR → null
).show()

# ── hash() / md5() / sha1() ──────────────────────────────────────────────────
df.withColumn("row_hash",   F.hash("id", "name", "salary")) \
  .withColumn("name_md5",   F.md5(F.col("name"))) \
  .withColumn("name_sha1",  F.sha1(F.col("name"))) \
  .withColumn("name_sha256", F.sha2(F.col("name"), 256)) \
  .show()

# ── monotonically_increasing_id() — Identifiant unique par ligne ──────────────
df.withColumn("row_id", F.monotonically_increasing_id()).show()
# Note : Les IDs sont uniques mais pas continus (gaps entre partitions)

# ── struct() — Créer un type struct ──────────────────────────────────────────
df.withColumn("employee_info",
    F.struct(
        F.col("id").alias("emp_id"),
        F.col("name").alias("emp_name"),
        F.col("department").alias("dept")
    )
).select("employee_info").show(truncate=False)
```

---

## 8. Agrégations — `groupBy` & `agg`

### 8.1 `groupBy()` de base

```python
df = spark.createDataFrame(data, columns)

# ── Agrégations simples ───────────────────────────────────────────────────────
df.groupBy("department") \
  .count() \
  .orderBy(F.desc("count")) \
  .show()

df.groupBy("department") \
  .sum("salary") \
  .show()

df.groupBy("department") \
  .mean("salary") \
  .show()

df.groupBy("department") \
  .max("salary") \
  .show()

df.groupBy("department") \
  .min("salary") \
  .show()
```

### 8.2 `agg()` — Agrégations multiples

```python
# ── Multiple agrégations en une passe ─────────────────────────────────────────
df.groupBy("department").agg(
    F.count("*").alias("employee_count"),
    F.count("id").alias("non_null_count"),      # Ignore les nulls
    F.countDistinct("id").alias("distinct_ids"),
    F.sum("salary").alias("total_salary"),
    F.avg("salary").alias("avg_salary"),
    F.mean("salary").alias("mean_salary"),      # alias de avg
    F.min("salary").alias("min_salary"),
    F.max("salary").alias("max_salary"),
    F.stddev("salary").alias("stddev_salary"),     # Écart-type sample
    F.stddev_pop("salary").alias("stddev_pop"),    # Écart-type population
    F.variance("salary").alias("variance"),
    F.var_pop("salary").alias("var_pop"),
    F.first("name").alias("first_employee"),       # Premier élément
    F.last("name").alias("last_employee"),         # Dernier élément
    F.first("name", ignorenulls=True).alias("first_non_null"),
    F.sum_distinct("salary").alias("sum_distinct_salaries"),
).orderBy("department").show()

# ── collect_list / collect_set ────────────────────────────────────────────────
df.groupBy("department").agg(
    F.collect_list("name").alias("all_names"),  # Liste (avec doublons)
    F.collect_set("name").alias("unique_names"), # Set (sans doublons)
).show(truncate=False)
# +----------+--------------------------------------------+--------------------+
# |department|                                   all_names|        unique_names|
# +----------+--------------------------------------------+--------------------+
# |Engineering|         [Alice, Carol, Eve]|       {Eve, Carol, Alice}|

# ── GroupBy sur plusieurs colonnes ────────────────────────────────────────────
df2 = df.withColumn("hire_year", F.year(F.to_date(F.col("hire_date"))))

df2.groupBy("department", "hire_year").agg(
    F.count("*").alias("count"),
    F.avg("salary").alias("avg_salary")
).orderBy("department", "hire_year").show()

# ── Agrégation globale (sans groupBy) ────────────────────────────────────────
df.agg(
    F.count("*").alias("total_employees"),
    F.sum("salary").alias("total_payroll"),
    F.avg("salary").alias("company_avg"),
    F.max("salary").alias("max_salary"),
    F.min("salary").alias("min_salary"),
).show()
```

### 8.3 Fonctions d'agrégation avancées

```python
# ── percentile_approx() — Percentiles distribués ─────────────────────────────
df.groupBy("department").agg(
    F.percentile_approx("salary", 0.5).alias("median"),           # Médiane
    F.percentile_approx("salary", 0.25).alias("q1"),              # Q1
    F.percentile_approx("salary", 0.75).alias("q3"),              # Q3
    F.percentile_approx("salary", [0.1, 0.5, 0.9]).alias("deciles"), # Multiple
    F.percentile_approx("salary", 0.95, accuracy=1000).alias("p95"),
).show(truncate=False)

# ── approx_count_distinct() — Cardinalité approximative (HyperLogLog) ────────
# Beaucoup plus rapide que countDistinct sur grands volumes
df.agg(
    F.countDistinct("id").alias("exact_count"),          # Exact mais lent
    F.approx_count_distinct("id").alias("approx_count"), # Approximatif mais rapide
    F.approx_count_distinct("id", rsd=0.01).alias("approx_count_precise"),
).show()

# ── kurtosis() & skewness() ───────────────────────────────────────────────────
df.agg(
    F.skewness("salary").alias("skewness"),
    F.kurtosis("salary").alias("kurtosis"),
).show()

# ── corr() & covar_samp() / covar_pop() ──────────────────────────────────────
df2 = df.withColumn("experience", F.floor((F.rand() * 10 + 1)))
df2.agg(
    F.corr("salary", "experience").alias("correlation"),
    F.covar_samp("salary", "experience").alias("covariance_sample"),
    F.covar_pop("salary", "experience").alias("covariance_pop"),
).show()

# ── Filtres dans les agrégations (FILTER / WHERE dans agg) ────────────────────
df.groupBy("department").agg(
    # Compter seulement les salaires > 90000
    F.count(F.when(F.col("salary") > 90000, True)).alias("high_earners"),
    # Somme conditionnelle
    F.sum(F.when(F.col("salary") > 90000, F.col("salary")).otherwise(0)).alias("high_earner_payroll"),
    # Pourcentage de hauts salaires
    (F.count(F.when(F.col("salary") > 90000, True)) /
     F.count("*") * 100).alias("pct_high_earners"),
).show()
```

### 8.4 `rollup()` et `cube()` — Agrégations hiérarchiques

```python
# Données de ventes par région, département, année
sales = spark.createDataFrame([
    ("Europe", "FR", 2023, 150000),
    ("Europe", "DE", 2023, 180000),
    ("Europe", "FR", 2024, 170000),
    ("Europe", "DE", 2024, 200000),
    ("America", "US", 2023, 500000),
    ("America", "US", 2024, 550000),
], ["region", "country", "year", "revenue"])

# ── rollup() — Sous-totaux hiérarchiques ──────────────────────────────────────
# Produit : (region, country, year) + (region, country) + (region) + ()
sales.rollup("region", "country", "year").agg(
    F.sum("revenue").alias("total_revenue")
).orderBy("region", "country", "year").show()
# Null indique le niveau de roll-up
# +--------+-------+----+-------------+
# | region |country|year|total_revenue|
# +--------+-------+----+-------------+
# |  null  |  null |null|    1750000  |  ← Grand total
# | America|  null |null|    1050000  |  ← Total Amérique
# | America|   US  |null|    1050000  |  ← Total US
# | America|   US  |2023|     500000  |
# ...

# ── cube() — Toutes les combinaisons possibles ────────────────────────────────
sales.cube("region", "country", "year").agg(
    F.sum("revenue").alias("total_revenue"),
    F.count("*").alias("records")
).orderBy("region", "country", "year").show(30)
# cube produit 2^3 = 8 combinaisons de groupements

# ── groupingSets() via SPARK SQL ──────────────────────────────────────────────
sales.createOrReplaceTempView("sales")
spark.sql("""
    SELECT region, country, year, SUM(revenue) AS total
    FROM sales
    GROUP BY GROUPING SETS (
        (region, country, year),
        (region, country),
        (region),
        ()
    )
    ORDER BY region, country, year
""").show()

# ── grouping() & grouping_id() — Identifier le niveau d'agrégation ───────────
from pyspark.sql.functions import grouping, grouping_id

sales.rollup("region", "country").agg(
    F.sum("revenue").alias("revenue"),
    grouping("region").alias("is_region_agg"),
    grouping("country").alias("is_country_agg"),
    grouping_id("region", "country").alias("grouping_id")
).show()
# grouping_id = 0 → (region, country) / 1 → (region) / 3 → Grand total
```

---

## 9. Pivot & Unpivot

### 9.1 `pivot()` — Lignes vers colonnes

```python
# Données : ventes par mois et catégorie
monthly_sales = spark.createDataFrame([
    ("Electronics", "Jan", 15000),
    ("Electronics", "Feb", 18000),
    ("Electronics", "Mar", 22000),
    ("Clothing",    "Jan", 8000),
    ("Clothing",    "Feb", 9500),
    ("Clothing",    "Mar", 11000),
    ("Food",        "Jan", 45000),
    ("Food",        "Feb", 42000),
    ("Food",        "Mar", 47000),
], ["category", "month", "revenue"])

# ── Pivot de base ──────────────────────────────────────────────────────────────
pivot_df = monthly_sales.groupBy("category") \
    .pivot("month") \
    .sum("revenue")
pivot_df.show()
# +----------+-----+-----+-----+
# |  category|  Feb|  Jan|  Mar|
# +----------+-----+-----+-----+
# |  Clothing| 9500| 8000|11000|
# |Electronics|18000|15000|22000|
# |      Food|42000|45000|47000|

# ── Pivot avec valeurs explicites (PLUS PERFORMANT — évite un scan) ───────────
pivot_ordered = monthly_sales.groupBy("category") \
    .pivot("month", ["Jan", "Feb", "Mar"]) \
    .sum("revenue")
pivot_ordered.show()

# ── Pivot avec agrégations multiples ─────────────────────────────────────────
# Impossible directement → astuce : pivot sur colonne concatenée
monthly_sales2 = monthly_sales.withColumn("revenue2", F.col("revenue") * 0.1)

pivot_multi = monthly_sales2.groupBy("category") \
    .pivot("month", ["Jan", "Feb", "Mar"]) \
    .agg(
        F.sum("revenue").alias("sum"),
        F.avg("revenue").alias("avg")
    )
pivot_multi.show()
# Colonnes : Jan_sum, Jan_avg, Feb_sum, Feb_avg, Mar_sum, Mar_avg

# ── Renommer les colonnes post-pivot ─────────────────────────────────────────
# Les colonnes issues du pivot peuvent avoir des espaces ou caractères spéciaux
pivot_df2 = pivot_df.toDF(*[c.replace(" ", "_").lower()
                             for c in pivot_df.columns])
```

### 9.2 `stack()` — Unpivot (colonnes vers lignes)

```python
# Repartir de la table pivotée pour la "dé-pivoter"
wide_df = spark.createDataFrame([
    ("Electronics", 15000, 18000, 22000),
    ("Clothing",     8000,  9500, 11000),
    ("Food",        45000, 42000, 47000),
], ["category", "Jan", "Feb", "Mar"])

# ── Unpivot via selectExpr + stack() ─────────────────────────────────────────
unpivoted = wide_df.selectExpr(
    "category",
    "stack(3, 'Jan', Jan, 'Feb', Feb, 'Mar', Mar) AS (month, revenue)"
)
unpivoted.show()
# +-----------+-----+-------+
# |   category|month|revenue|
# +-----------+-----+-------+
# |Electronics|  Jan|  15000|
# |Electronics|  Feb|  18000|
# |Electronics|  Mar|  22000|
# ...

# ── Unpivot via melt() — Spark 3.4+ ──────────────────────────────────────────
# df.unpivot(ids, values, variableName, valueName)
wide_df.unpivot(
    ids=["category"],
    values=["Jan", "Feb", "Mar"],
    variableName="month",
    valueName="revenue"
).show()
# Disponible à partir de Spark 3.4

# ── Alternative compatible Spark < 3.4 ───────────────────────────────────────
# Via union de selects
months = ["Jan", "Feb", "Mar"]
unpivot_parts = [
    wide_df.select("category", F.lit(m).alias("month"), F.col(m).alias("revenue"))
    for m in months
]
from functools import reduce
unpivoted_alt = reduce(lambda a, b: a.union(b), unpivot_parts)
unpivoted_alt.orderBy("category", "month").show()
```

---

## 10. Jointures

### 10.1 Types de jointures

```python
# Données de référence
employees = spark.createDataFrame([
    (1, "Alice",  10, 95000),
    (2, "Bob",    20, 78000),
    (3, "Carol",  10, 110000),
    (4, "Dave",   30, 85000),
    (5, "Eve",    10, 92000),
    (6, "Frank",  99, 72000),  # dept_id 99 inconnu
], ["emp_id", "name", "dept_id", "salary"])

departments = spark.createDataFrame([
    (10, "Engineering", "New York"),
    (20, "Marketing",   "Chicago"),
    (30, "HR",          "Los Angeles"),
    (40, "Finance",     "New York"),  # Dept sans employés
], ["dept_id", "dept_name", "location"])

# ── INNER JOIN — seulement les correspondances ────────────────────────────────
inner = employees.join(departments, on="dept_id", how="inner")
inner.show()
# Frank (dept_id=99) disparaît + Finance (dept_id=40) disparaît

# ── LEFT (OUTER) JOIN ─────────────────────────────────────────────────────────
left = employees.join(departments, on="dept_id", how="left")
# ou : how="left_outer"
left.show()
# Frank apparaît avec dept_name=null, location=null

# ── RIGHT (OUTER) JOIN ────────────────────────────────────────────────────────
right = employees.join(departments, on="dept_id", how="right")
# ou : how="right_outer"
right.show()
# Finance apparaît avec emp_id=null, name=null...

# ── FULL (OUTER) JOIN ─────────────────────────────────────────────────────────
full = employees.join(departments, on="dept_id", how="full")
# ou : how="full_outer", "outer"
full.show()
# Frank (null dept) + Finance (null employees) apparaissent tous les deux

# ── LEFT SEMI JOIN — Lignes du left RDD qui ont une correspondance ────────────
# Ne retourne PAS les colonnes du right DataFrame
semi = employees.join(departments, on="dept_id", how="left_semi")
# ou : how="semi"
semi.show()
# Uniquement les colonnes de employees, seulement ceux avec dept valide

# ── LEFT ANTI JOIN — Lignes du left RDD SANS correspondance ─────────────────
anti = employees.join(departments, on="dept_id", how="left_anti")
# ou : how="anti"
anti.show()
# Seulement Frank (dept_id=99 → pas de correspondance)

# ── CROSS JOIN — Produit cartésien ────────────────────────────────────────────
# Doit être activé ou utiliser crossJoin()
cross = employees.crossJoin(departments)
# Nécessite : spark.conf.set("spark.sql.crossJoin.enabled", "true")
cross.show()  # 6 × 4 = 24 lignes
```

### 10.2 Conditions de jointure avancées

```python
# ── Jointure sur conditions complexes ─────────────────────────────────────────
# Jointure sur plusieurs colonnes
result = employees.join(
    departments,
    on=(employees["dept_id"] == departments["dept_id"]),
    how="inner"
)

# ── Jointure sur colonnes de noms différents ──────────────────────────────────
table1 = spark.createDataFrame([(1, "A"), (2, "B")], ["user_id", "val1"])
table2 = spark.createDataFrame([(1, "X"), (3, "Y")], ["id", "val2"])

result = table1.join(table2, table1["user_id"] == table2["id"], "inner")
result.show()
# +-------+----+---+----+
# |user_id|val1| id|val2|
# +-------+----+---+----+
# |      1|   A|  1|   X|

# ── Supprimer la colonne dupliquée après jointure ─────────────────────────────
result_clean = result.drop(table2["id"])

# ── Renommer avant jointure pour éviter l'ambiguïté ──────────────────────────
dept_renamed = departments.withColumnRenamed("dept_id", "d_id")
employees.join(dept_renamed, employees["dept_id"] == dept_renamed["d_id"]).show()

# ── Jointure inégalité / range join ──────────────────────────────────────────
# Trouver les événements qui chevauchent une plage temporelle
events = spark.createDataFrame([
    (1, "2024-01-01", "2024-01-10"),
    (2, "2024-01-05", "2024-01-15"),
    (3, "2024-01-20", "2024-01-25"),
], ["id", "start", "end"])

windows = spark.createDataFrame([
    ("W1", "2024-01-01", "2024-01-07"),
    ("W2", "2024-01-08", "2024-01-12"),
], ["window_id", "win_start", "win_end"])

# Trouver les événements qui chevauchent chaque fenêtre
overlapping = events.join(windows,
    (events["start"] <= windows["win_end"]) &
    (events["end"]   >= windows["win_start"]),
    "inner"
)
overlapping.show()

# ── Jointure non-équi (theta join) ───────────────────────────────────────────
grades = spark.createDataFrame([(85,), (92,), (67,), (78,)], ["score"])
bands = spark.createDataFrame([
    (0, 69,  "F"), (70, 79, "C"), (80, 89, "B"), (90, 100, "A")
], ["low", "high", "grade"])

graded = grades.join(bands,
    (grades["score"] >= bands["low"]) & (grades["score"] <= bands["high"]),
    "inner"
)
graded.show()
# +-----+---+----+-----+
# |score|low|high|grade|
# +-----+---+----+-----+
# |   85| 80|  89|    B|
# |   92| 90| 100|    A|
# ...
```

### 10.3 Optimisation des jointures

```python
from pyspark.sql.functions import broadcast

# ── Broadcast Join — Diffuser le petit DataFrame ──────────────────────────────
# Quand le petit DF tient en mémoire (~10MB par défaut, configurable)
result_broadcast = employees.join(
    broadcast(departments),  # Force le broadcast
    on="dept_id",
    how="inner"
)
result_broadcast.explain()  # → BroadcastHashJoin (pas de shuffle!)

# Configurer le seuil de broadcast automatique
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "50MB")  # Défaut 10MB
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")    # Désactiver

# ── Hint de jointure ──────────────────────────────────────────────────────────
employees.hint("broadcast").join(departments, "dept_id").explain("formatted")

# SortMerge Join hint
employees.hint("merge").join(departments, "dept_id").explain("formatted")

# Shuffle Hash Join hint
employees.hint("shuffle_hash").join(departments, "dept_id").explain("formatted")

# ── Éviter l'ambiguïté de colonnes dupliquées ────────────────────────────────
# Pattern recommandé : utiliser des alias sur les DataFrames
emp = employees.alias("emp")
dep = departments.alias("dep")

result = emp.join(dep, F.col("emp.dept_id") == F.col("dep.dept_id"), "inner") \
            .select(
                F.col("emp.emp_id"),
                F.col("emp.name"),
                F.col("dep.dept_name"),
                F.col("dep.location"),
                F.col("emp.salary")
            )
result.show()
```

---

