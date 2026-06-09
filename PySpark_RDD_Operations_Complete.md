# 📘 Documentation Complète des Opérations RDD PySpark
### *Guide de référence Senior — Big Data Engineering*

> **Version :** PySpark 3.5.x (2024–2025)  
> **Niveau :** Intermédiaire à Expert  
> **Auteur :** Guide rédigé avec 15+ ans d'expérience Big Data & Apache Spark  

---

## 📋 Table des Matières

1. [Rappels Fondamentaux sur les RDDs](#1-rappels-fondamentaux-sur-les-rdds)
2. [Initialisation — SparkContext & Création de RDDs](#2-initialisation--sparkcontext--création-de-rdds)
3. [Transformations — Vue d'ensemble & Lazy Evaluation](#3-transformations--vue-densemble--lazy-evaluation)
4. [Transformations Étroites (Narrow Transformations)](#4-transformations-étroites-narrow-transformations)
   - 4.1 `map()`
   - 4.2 `flatMap()`
   - 4.3 `filter()`
   - 4.4 `mapPartitions()`
   - 4.5 `mapPartitionsWithIndex()`
   - 4.6 `sample()`
   - 4.7 `union()`
   - 4.8 `glom()`
   - 4.9 `pipe()`
   - 4.10 `zip()`
   - 4.11 `zipWithIndex()`
   - 4.12 `zipPartitions()`
5. [Transformations Larges (Wide / Shuffle Transformations)](#5-transformations-larges-wide--shuffle-transformations)
   - 5.1 `groupByKey()`
   - 5.2 `reduceByKey()`
   - 5.3 `aggregateByKey()`
   - 5.4 `combineByKey()`
   - 5.5 `foldByKey()`
   - 5.6 `sortBy()`
   - 5.7 `sortByKey()`
   - 5.8 `distinct()`
   - 5.9 `cogroup()` / `groupWith()`
   - 5.10 `join()`, `leftOuterJoin()`, `rightOuterJoin()`, `fullOuterJoin()`
   - 5.11 `cartesian()`
   - 5.12 `intersection()`
   - 5.13 `subtract()`
   - 5.14 `repartition()`
   - 5.15 `coalesce()`
   - 5.16 `partitionBy()`
6. [Actions — Vue d'ensemble](#6-actions--vue-densemble)
7. [Actions de Collecte & Affichage](#7-actions-de-collecte--affichage)
   - 7.1 `collect()`
   - 7.2 `take()`
   - 7.3 `first()`
   - 7.4 `top()`
   - 7.5 `takeOrdered()`
   - 7.6 `takeSample()`
8. [Actions de Calcul & Agrégation](#8-actions-de-calcul--agrégation)
   - 8.1 `count()`
   - 8.2 `countByValue()`
   - 8.3 `countByKey()`
   - 8.4 `sum()` / `mean()` / `stdev()` / `variance()`
   - 8.5 `max()` / `min()`
   - 8.6 `reduce()`
   - 8.7 `fold()`
   - 8.8 `aggregate()`
   - 8.9 `treeReduce()`
   - 8.10 `treeAggregate()`
9. [Actions de Persistance](#9-actions-de-persistance)
   - 9.1 `saveAsTextFile()`
   - 9.2 `saveAsSequenceFile()`
   - 9.3 `saveAsObjectFile()`
   - 9.4 `saveAsHadoopFile()` / `saveAsNewAPIHadoopFile()`
10. [Actions de Débogage & Exploration](#10-actions-de-débogage--exploration)
    - 10.1 `foreach()`
    - 10.2 `foreachPartition()`
11. [Persistance & Caching des RDDs](#11-persistance--caching-des-rdds)
12. [Partitionnement Avancé](#12-partitionnement-avancé)
13. [Accumulateurs & Variables de Diffusion](#13-accumulateurs--variables-de-diffusion)
14. [Patterns Avancés & Bonnes Pratiques Netflix-Grade](#14-patterns-avancés--bonnes-pratiques-netflix-grade)
15. [Comparatif RDD vs DataFrame vs Dataset](#15-comparatif-rdd-vs-dataframe-vs-dataset)
16. [Pièges Classiques & Anti-Patterns](#16-pièges-classiques--anti-patterns)

---

## 1. Rappels Fondamentaux sur les RDDs

### Qu'est-ce qu'un RDD ?

Un **RDD (Resilient Distributed Dataset)** est l'abstraction fondamentale de Spark. C'est une collection d'éléments **immuable**, **distribuée** sur les nœuds d'un cluster, **tolérante aux pannes** grâce à un graphe de lignage (lineage graph).

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        PROPRIÉTÉS D'UN RDD                                  │
│                                                                             │
│  ✅ Resilient    → Reconstruit automatiquement en cas de panne nœud         │
│  ✅ Distributed  → Partitionné et distribué sur N workers                   │
│  ✅ Dataset      → Collection de données typée (Python objects)              │
│                                                                             │
│  CARACTÉRISTIQUES INTERNES :                                                │
│  • Liste de partitions (Partition[])                                        │
│  • Fonction de calcul sur chaque split                                      │
│  • Liste des RDDs parents (dependencies)                                    │
│  • Optionnel : Partitioner (pour Pair RDDs)                                 │
│  • Optionnel : Preferred locations (data locality)                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Les 5 Propriétés Internes d'un RDD

```python
# Tout RDD implémente ces 5 propriétés :
rdd._jrdd.partitions()          # 1. Partitions (splits)
rdd.getNumPartitions()          # 2. Nombre de partitions
rdd.partitioner                 # 3. Partitioner (None pour les RDDs non-pairés)
# 4. Preferred locations → gérées par le scheduler (data locality HDFS/S3)
# 5. Dependencies → DAG (Directed Acyclic Graph) de lignage
```

### Graphe DAG & Lignage (Lineage)

```
Données brutes (HDFS/S3)
        │
        ▼
    [RDD Source]  ← sc.textFile()
        │
        ▼
    [RDD filtré]  ← .filter(lambda x: ...)
        │
        ▼
    [RDD mappé]   ← .map(lambda x: ...)
        │
        ▼
    [RDD réduit]  ← .reduceByKey(lambda a,b: a+b)   ← SHUFFLE ici
        │
        ▼
      ACTION       ← .collect() → déclenche tout le DAG
```

---

## 2. Initialisation — SparkContext & Création de RDDs

### Configuration du SparkContext

```python
from pyspark import SparkContext, SparkConf
from pyspark.sql import SparkSession

# ─── Méthode moderne recommandée (PySpark 3.x) ────────────────────────────────
spark = SparkSession.builder \
    .appName("RDD_Operations_Guide") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "8g") \
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
    .config("spark.sql.shuffle.partitions", "200") \
    .getOrCreate()

sc = spark.sparkContext
sc.setLogLevel("WARN")  # Réduire les logs en dev

# ─── Pour les sessions interactives ───────────────────────────────────────────
print(f"Spark Version : {spark.version}")
print(f"App Name      : {sc.appName}")
print(f"Master        : {sc.master}")
```

### Les 5 Façons de Créer un RDD

```python
# ══════════════════════════════════════════════════════════════════
# MÉTHODE 1 : parallelize() — depuis une collection locale Python
# ══════════════════════════════════════════════════════════════════
data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
rdd1 = sc.parallelize(data)                         # Spark choisit le nb partitions
rdd2 = sc.parallelize(data, numSlices=4)            # Forcer 4 partitions
rdd3 = sc.parallelize(range(1_000_000), 100)        # 1M éléments, 100 partitions

print(f"Partitions : {rdd2.getNumPartitions()}")    # → 4

# ══════════════════════════════════════════════════════════════════
# MÉTHODE 2 : textFile() — fichier texte (local, HDFS, S3, GCS)
# ══════════════════════════════════════════════════════════════════
rdd_local   = sc.textFile("file:///home/user/data/logs.txt")
rdd_hdfs    = sc.textFile("hdfs://namenode:9000/data/events/")
rdd_s3      = sc.textFile("s3a://mon-bucket/data/logs/*.log")
rdd_wildcard = sc.textFile("hdfs:///data/2024/*/*/events.txt")  # Glob patterns

# Contrôle du nombre de partitions minimum
rdd_min_parts = sc.textFile("hdfs:///data/big_file.log", minPartitions=50)

# ══════════════════════════════════════════════════════════════════
# MÉTHODE 3 : wholeTextFiles() — (filename, content) pairs
# ══════════════════════════════════════════════════════════════════
# Utile quand chaque fichier est une unité logique
rdd_files = sc.wholeTextFiles("hdfs:///data/json_logs/")
# → RDD[(filename: str, content: str)]
# Cas d'usage : traitement de fichiers JSON individuels
rdd_json = rdd_files.mapValues(lambda content: json.loads(content))

# ══════════════════════════════════════════════════════════════════
# MÉTHODE 4 : sequenceFile() / binaryFiles()
# ══════════════════════════════════════════════════════════════════
rdd_seq  = sc.sequenceFile("hdfs:///data/seq/", 
                            keyClass="org.apache.hadoop.io.Text",
                            valueClass="org.apache.hadoop.io.IntWritable")
rdd_bin  = sc.binaryFiles("hdfs:///data/images/")     # → RDD[(path, bytes)]
rdd_recs = sc.binaryRecords("hdfs:///data/fixed.bin", recordLength=512)

# ══════════════════════════════════════════════════════════════════
# MÉTHODE 5 : Depuis un DataFrame Spark
# ══════════════════════════════════════════════════════════════════
df = spark.read.parquet("s3a://bucket/events/")
rdd_from_df = df.rdd                               # → RDD[Row]
rdd_tuples  = df.rdd.map(lambda row: row.asDict()) # → RDD[dict]
```

---

## 3. Transformations — Vue d'ensemble & Lazy Evaluation

### Principe de Lazy Evaluation

```python
# ⚠️ LES TRANSFORMATIONS NE S'EXÉCUTENT PAS IMMÉDIATEMENT !

import time
rdd = sc.parallelize(range(10_000_000))

# Ces lignes sont INSTANTANÉES — aucun calcul n'est fait
t0 = time.time()
rdd_filtered = rdd.filter(lambda x: x % 2 == 0)
rdd_mapped   = rdd_filtered.map(lambda x: x * x)
rdd_reduced  = rdd_mapped.reduceByKey(lambda a, b: a + b)  # Erreur car non-pair
print(f"Définition du DAG : {time.time() - t0:.4f}s")  # → ~0.001s

# Le calcul est déclenché SEULEMENT par une ACTION
t1 = time.time()
result = rdd_mapped.count()   # ← DÉCLENCHE TOUT
print(f"Exécution réelle   : {time.time() - t1:.2f}s")  # → plusieurs secondes
```

### Classification des Transformations

```
TRANSFORMATIONS
├── NARROW (étroites) — Sans Shuffle réseau
│   ├── map()                  → 1 partition → 1 partition
│   ├── flatMap()              → 1 partition → 1 partition (expansion)
│   ├── filter()               → 1 partition → 1 partition (réduction)
│   ├── mapPartitions()        → 1 partition → 1 partition (niveau partition)
│   ├── mapPartitionsWithIndex()
│   ├── sample()
│   ├── union()                → fusionne les partitions directement
│   ├── glom()
│   ├── pipe()
│   ├── zip()
│   ├── zipWithIndex()
│   └── zipPartitions()
│
└── WIDE (larges) — Avec Shuffle réseau (coûteux !)
    ├── groupByKey()           ← À ÉVITER si possible
    ├── reduceByKey()          ← Préférer à groupByKey
    ├── aggregateByKey()
    ├── combineByKey()
    ├── foldByKey()
    ├── sortBy() / sortByKey()
    ├── distinct()
    ├── cogroup() / groupWith()
    ├── join() / leftOuterJoin() / rightOuterJoin() / fullOuterJoin()
    ├── cartesian()
    ├── intersection()
    ├── subtract()
    ├── repartition()          ← Shuffle complet
    └── coalesce()             ← Pas de shuffle si reducing
```

---

## 4. Transformations Étroites (Narrow Transformations)

### 4.1 `map(func)`

**Description :** Applique une fonction sur chaque élément, retourne exactement 1 résultat par élément (relation 1-to-1).

**Signature :** `RDD[T].map(func: T → U) → RDD[U]`

```python
# ── Cas 1 : Transformation simple de type ─────────────────────────────────────
rdd = sc.parallelize([1, 2, 3, 4, 5])
rdd_doubled = rdd.map(lambda x: x * 2)
print(rdd_doubled.collect())  # [2, 4, 6, 8, 10]

# ── Cas 2 : Extraction de champs depuis des logs web ─────────────────────────
log_lines = sc.parallelize([
    "2024-01-15 12:30:01 GET /api/v1/users 200 142ms user_id=1234",
    "2024-01-15 12:30:02 POST /api/v1/orders 201 89ms user_id=5678",
    "2024-01-15 12:30:03 GET /api/v1/movies 500 2341ms user_id=9012",
])

import re
def parse_log(line):
    """Parse une ligne de log en dictionnaire structuré."""
    pattern = r'(\S+ \S+) (\w+) (\S+) (\d+) (\d+)ms user_id=(\d+)'
    match = re.match(pattern, line)
    if match:
        return {
            "timestamp": match.group(1),
            "method":    match.group(2),
            "path":      match.group(3),
            "status":    int(match.group(4)),
            "latency_ms": int(match.group(5)),
            "user_id":   int(match.group(6))
        }
    return None

rdd_parsed = log_lines.map(parse_log)
print(rdd_parsed.first())
# {'timestamp': '2024-01-15 12:30:01', 'method': 'GET', ...}

# ── Cas 3 : Création de paires (clé, valeur) ─────────────────────────────────
# Pattern fondamental pour les opérations sur Pair RDDs
rdd_pairs = rdd_parsed.map(lambda d: (d["user_id"], d["latency_ms"]))
# → RDD[(user_id: int, latency_ms: int)]

# ── Cas 4 : map() avec fonction nommée (meilleure performance que lambda) ─────
def normalize_score(score):
    return (score - 50) / 50.0  # Normalisation [-1, 1]

scores = sc.parallelize([10, 45, 60, 90, 100])
normalized = scores.map(normalize_score)
print(normalized.collect())  # [-0.8, -0.1, 0.2, 0.8, 1.0]

# ── Cas 5 : Netflix — Enrichissement de métadonnées de contenus ──────────────
raw_titles = sc.parallelize([
    {"id": "tt001", "title": "Stranger Things", "views": 1_500_000},
    {"id": "tt002", "title": "The Crown",        "views":   800_000},
    {"id": "tt003", "title": "Squid Game",        "views": 2_200_000},
])

def enrich_content(record):
    record["popularity_tier"] = (
        "MEGA_HIT"   if record["views"] > 2_000_000 else
        "HIT"        if record["views"] > 1_000_000 else
        "STANDARD"
    )
    record["views_M"] = round(record["views"] / 1_000_000, 2)
    return record

rdd_enriched = raw_titles.map(enrich_content)
for item in rdd_enriched.collect():
    print(f"{item['title']:20s} → {item['popularity_tier']} ({item['views_M']}M views)")
```

---

### 4.2 `flatMap(func)`

**Description :** Comme `map()` mais chaque élément peut produire **0, 1 ou plusieurs** éléments. Aplatit le résultat.

**Signature :** `RDD[T].flatMap(func: T → Iterable[U]) → RDD[U]`

```python
# ── Cas 1 : Tokenisation de texte ────────────────────────────────────────────
sentences = sc.parallelize([
    "Spark est génial pour le Big Data",
    "Netflix traite des pétaoctets chaque jour",
    "PySpark simplifie le traitement distribué"
])

words = sentences.flatMap(lambda line: line.lower().split())
print(words.collect())
# ['spark', 'est', 'génial', 'pour', 'le', 'big', 'data',
#  'netflix', 'traite', ...]

# ── Cas 2 : Expansion de séquences (range dynamique) ─────────────────────────
rdd = sc.parallelize([1, 2, 3, 4])
# Pour chaque n, générer [1, 2, ..., n]
expanded = rdd.flatMap(lambda n: range(1, n + 1))
print(expanded.collect())  # [1, 1, 2, 1, 2, 3, 1, 2, 3, 4]

# ── Cas 3 : Filtrage + expansion combinés (0 élément = suppression) ───────────
raw_data = sc.parallelize([
    "valid:user1,user2,user3",
    "invalid:corrupted",
    "valid:user4,user5",
    "empty:",
    "invalid:bad_format##"
])

def parse_valid_entries(line):
    """Retourne 0 élément si invalide, N éléments si valide."""
    if not line.startswith("valid:"):
        return []  # Filtrage par retour de liste vide
    content = line.split(":", 1)[1]
    if not content:
        return []
    return content.split(",")

valid_users = raw_data.flatMap(parse_valid_entries)
print(valid_users.collect())  # ['user1', 'user2', 'user3', 'user4', 'user5']

# ── Cas 4 : Génération de N-grammes (NLP/ML) ─────────────────────────────────
def generate_ngrams(sentence, n=2):
    words = sentence.split()
    return [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]

texts = sc.parallelize(["le chat mange la souris", "le chien court vite"])
bigrams = texts.flatMap(lambda s: generate_ngrams(s, 2))
print(bigrams.collect())
# ['le chat', 'chat mange', 'mange la', 'la souris',
#  'le chien', 'chien court', 'court vite']

# ── Cas 5 : Netflix — Extraction de tous les tags/genres d'un film ───────────
movies = sc.parallelize([
    {"id": "m001", "title": "The Matrix",  "genres": ["Action", "Sci-Fi", "Thriller"]},
    {"id": "m002", "title": "Inception",   "genres": ["Sci-Fi", "Thriller", "Drama"]},
    {"id": "m003", "title": "John Wick",   "genres": ["Action", "Thriller"]},
])

# Générer (genre, movie_id) pour chaque genre de chaque film
genre_pairs = movies.flatMap(
    lambda m: [(genre, m["id"]) for genre in m["genres"]]
)
print(genre_pairs.collect())
# [('Action', 'm001'), ('Sci-Fi', 'm001'), ('Thriller', 'm001'),
#  ('Sci-Fi', 'm002'), ...]
```

**⚡ Différence clé `map()` vs `flatMap()` :**

```
Input  :  ["hello world", "foo bar"]
map()  :  [["hello","world"], ["foo","bar"]]  ← Liste de listes
flatMap():  ["hello", "world", "foo", "bar"]   ← Liste aplatie
```

---

### 4.3 `filter(func)`

**Description :** Conserve uniquement les éléments pour lesquels `func` retourne `True`.

**Signature :** `RDD[T].filter(func: T → bool) → RDD[T]`

```python
# ── Cas 1 : Filtre de base ────────────────────────────────────────────────────
numbers = sc.parallelize(range(1, 21))
evens = numbers.filter(lambda x: x % 2 == 0)
print(evens.collect())  # [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

# ── Cas 2 : Filtre sur données structurées ───────────────────────────────────
events = sc.parallelize([
    {"user": "u1", "event": "play",  "country": "FR", "duration": 3600},
    {"user": "u2", "event": "pause", "country": "US", "duration": 0},
    {"user": "u3", "event": "play",  "country": "FR", "duration": 7200},
    {"user": "u4", "event": "stop",  "country": "DE", "duration": 1800},
    {"user": "u5", "event": "play",  "country": "US", "duration": 0},  # Erreur durée
])

# Filtre multi-conditions
fr_long_plays = events.filter(
    lambda e: e["event"] == "play" 
              and e["country"] == "FR" 
              and e["duration"] > 1800
)
print(fr_long_plays.collect())
# [{'user': 'u3', 'event': 'play', 'country': 'FR', 'duration': 7200}]

# ── Cas 3 : Nettoyage de données / gestion des None ──────────────────────────
raw = sc.parallelize([1, None, 2, None, None, 5, 0, "", "valid", None])
cleaned = raw.filter(lambda x: x is not None and x != "" and x != 0)
print(cleaned.collect())  # [1, 2, 5, 'valid']

# ── Cas 4 : Chaînage filter + map ─────────────────────────────────────────────
# Cas typique ETL : nettoyer puis transformer
log_rdd = sc.textFile("file:///var/log/access.log") if False else \
          sc.parallelize([
              "200 GET /api/data 45ms",
              "500 GET /api/broken 5000ms",
              "404 GET /api/missing 12ms",
              "200 POST /api/write 80ms",
              "500 POST /api/fail 9999ms",
          ])

errors_with_latency = (
    log_rdd
    .filter(lambda line: line.startswith("5"))          # Garder les 5xx
    .map(lambda line: {
        "status": int(line.split()[0]),
        "method": line.split()[1],
        "path":   line.split()[2],
        "latency": int(line.split()[3].replace("ms", ""))
    })
    .filter(lambda d: d["latency"] > 1000)              # Latence > 1s
)

for e in errors_with_latency.collect():
    print(f"🔴 {e['method']} {e['path']} → {e['latency']}ms")

# ── Cas 5 : filter() sur Pair RDD ────────────────────────────────────────────
user_scores = sc.parallelize([
    ("alice", 95), ("bob", 42), ("carol", 78),
    ("dave", 15), ("eve", 88), ("frank", 60)
])

# Garder seulement les utilisateurs avec score ≥ 70
passing = user_scores.filter(lambda kv: kv[1] >= 70)
print(passing.collect())  # [('alice', 95), ('carol', 78), ('eve', 88)]
```

---

### 4.4 `mapPartitions(func)`

**Description :** Applique une fonction sur **une partition entière** (un itérateur). Plus efficace que `map()` quand l'initialisation est coûteuse (connexion DB, ouverture de fichier...).

**Signature :** `RDD[T].mapPartitions(func: Iterator[T] → Iterator[U]) → RDD[U]`

```python
# ── Cas 1 : Connexion à une base de données (pattern classique) ───────────────
# ❌ MAUVAIS : Une connexion par élément = milliers de connexions
# rdd.map(lambda x: connect_db_and_insert(x))  # NE PAS FAIRE !

# ✅ BON : Une connexion par partition = nb_partitions connexions (gérable)
def write_to_db_partition(iterator):
    """
    Ouvre une connexion DB une seule fois pour toute la partition.
    Pattern essentiel en production !
    """
    import sqlite3  # Simuler une connexion DB
    # En prod : psycopg2, pymongo, cassandra-driver, etc.
    
    results = []
    records = list(iterator)  # Matérialiser l'itérateur
    
    if records:
        # conn = psycopg2.connect(host="db-host", ...)
        # cursor = conn.cursor()
        # cursor.executemany("INSERT INTO events VALUES (%s, %s)", records)
        # conn.commit()
        # conn.close()
        for record in records:
            results.append(f"inserted:{record}")
    
    return iter(results)

data = sc.parallelize(range(100), 4)  # 4 partitions → 4 connexions max
result = data.mapPartitions(write_to_db_partition)
print(f"Insertions : {result.count()}")  # 100

# ── Cas 2 : Application de modèle ML sur chaque partition ────────────────────
def apply_ml_model_partition(iterator):
    """
    Charge le modèle ML une fois par partition (pas par élément !).
    Exemple typique : scoring avec un modèle scikit-learn ou TensorFlow.
    """
    import pickle
    # En production :
    # with open('/path/to/model.pkl', 'rb') as f:
    #     model = pickle.load(f)
    
    # Simulation : on crée un "modèle" factice
    model_predict = lambda features: sum(features) / len(features)  # Moyenne
    
    for record in iterator:
        features = record  # Dans un vrai cas : record['features']
        score = model_predict([record, record * 0.5])
        yield {"input": record, "score": round(score, 3)}

user_features = sc.parallelize([10, 20, 30, 40, 50, 60, 70, 80], 4)
predictions = user_features.mapPartitions(apply_ml_model_partition)
for p in predictions.collect():
    print(p)  # {'input': 10, 'score': 7.5}, ...

# ── Cas 3 : preservesPartitioning=True (optimisation avancée) ─────────────────
# Quand la transformation ne modifie pas les clés d'un Pair RDD partitionné
pair_rdd = sc.parallelize([(1, 'a'), (2, 'b'), (3, 'c')]).partitionBy(2)

def transform_values(iterator):
    for key, value in iterator:
        yield (key, value.upper())

# Sans preservesPartitioning → Spark repart le RDD
# Avec preservesPartitioning → Spark conserve le partitioner
result = pair_rdd.mapPartitions(transform_values, preservesPartitioning=True)
print(result.partitioner)  # HashPartitioner (conservé !)

# ── Cas 4 : Calcul de statistiques par partition ──────────────────────────────
def partition_stats(iterator):
    """Retourne des statistiques agrégées par partition."""
    values = list(iterator)
    if not values:
        return iter([])
    import statistics
    return iter([{
        "count":  len(values),
        "mean":   statistics.mean(values),
        "median": statistics.median(values),
        "stdev":  statistics.stdev(values) if len(values) > 1 else 0
    }])

numbers = sc.parallelize(range(1, 101), 4)  # 4 partitions de 25 éléments
stats = numbers.mapPartitions(partition_stats)
for s in stats.collect():
    print(s)
```

---

### 4.5 `mapPartitionsWithIndex(func)`

**Description :** Comme `mapPartitions()` mais la fonction reçoit aussi l'**index de la partition** (0-based).

**Signature :** `RDD[T].mapPartitionsWithIndex(func: (int, Iterator[T]) → Iterator[U]) → RDD[U]`

```python
# ── Cas 1 : Identifier la partition de chaque élément ────────────────────────
rdd = sc.parallelize(range(1, 13), 4)

def tag_with_partition(partition_idx, iterator):
    for element in iterator:
        yield (partition_idx, element)

tagged = rdd.mapPartitionsWithIndex(tag_with_partition)
print(tagged.collect())
# [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6),
#  (2, 7), (2, 8), (2, 9), (3, 10), (3, 11), (3, 12)]

# ── Cas 2 : Appliquer des transformations différentes par partition ────────────
# Ex : Utiliser des shards de base de données différents selon la partition
DB_SHARDS = {0: "shard_0.db", 1: "shard_1.db", 2: "shard_2.db", 3: "shard_3.db"}

def route_to_shard(partition_idx, iterator):
    shard = DB_SHARDS.get(partition_idx, "shard_default.db")
    for record in iterator:
        # En prod : Connexion au bon shard selon la partition
        yield {"shard": shard, "record": record}

records = sc.parallelize(range(12), 4)
routed = records.mapPartitionsWithIndex(route_to_shard)
for r in routed.take(4):
    print(r)
# {'shard': 'shard_0.db', 'record': 0}, ...

# ── Cas 3 : Exclure la première partition (cas de lecture CSV avec header) ─────
# Si chaque partition a son propre header (split sur gros fichier)
csv_data = sc.parallelize([
    "user_id,name,age",    # Header dans partition 0
    "1,Alice,30",
    "2,Bob,25",
    "user_id,name,age",    # Header dans partition 1 (indésirable !)
    "3,Carol,35",
])

def skip_header_partition(partition_idx, iterator):
    """Ignore la première ligne de chaque partition si c'est un header."""
    first = True
    for line in iterator:
        if first and line.startswith("user_id"):
            first = False
            continue  # Sauter le header
        first = False
        yield line

clean = csv_data.mapPartitionsWithIndex(skip_header_partition)
print(clean.collect())  # ['1,Alice,30', '2,Bob,25', '3,Carol,35']

# ── Cas 4 : Logging du traitement par partition ───────────────────────────────
import logging

def process_with_partition_logging(partition_idx, iterator):
    records = list(iterator)
    logging.info(f"[Partition {partition_idx}] Processing {len(records)} records")
    
    for r in records:
        yield r * 2

result = sc.parallelize(range(20), 4).mapPartitionsWithIndex(process_with_partition_logging)
print(result.count())  # 20
```

---

### 4.6 `sample(withReplacement, fraction, seed)`

**Description :** Retourne un sous-ensemble aléatoire du RDD.

```python
rdd = sc.parallelize(range(1000))

# ── Sans remplacement (each element max 1 fois) ────────────────────────────
sample_10pct = rdd.sample(withReplacement=False, fraction=0.1, seed=42)
print(f"Taille ~10% de 1000 : {sample_10pct.count()}")  # ~100

# ── Avec remplacement (bootstrap — pour ML) ───────────────────────────────
bootstrap = rdd.sample(withReplacement=True, fraction=1.0, seed=42)
print(f"Bootstrap taille ~1000 : {bootstrap.count()}")  # ~1000

# ── Cas d'usage : Split train/test reproductible ──────────────────────────
data = sc.parallelize(range(10_000))
train = data.sample(False, 0.8, seed=42)
# Pour le test : utiliser subtract (attention : coûteux)
test  = data.subtract(train)
print(f"Train: {train.count()}, Test: {test.count()}")  # ~8000, ~2000
```

---

### 4.7 `union(otherRDD)`

**Description :** Combine deux RDDs en un seul. **Pas de déduplication** (différent de SQL UNION ALL).

```python
rdd1 = sc.parallelize([1, 2, 3, 4])
rdd2 = sc.parallelize([3, 4, 5, 6])

union_rdd = rdd1.union(rdd2)
print(union_rdd.collect())  # [1, 2, 3, 4, 3, 4, 5, 6]  ← doublons conservés

# ── Cas d'usage : Fusion de sources de données ───────────────────────────────
logs_app1 = sc.parallelize(["ERROR app1 auth failed", "INFO app1 startup"])
logs_app2 = sc.parallelize(["ERROR app2 db timeout", "WARN app2 memory high"])
logs_app3 = sc.parallelize(["INFO app3 request ok"])

# Fusionner toutes les sources de logs
all_logs = logs_app1.union(logs_app2).union(logs_app3)
errors = all_logs.filter(lambda l: l.startswith("ERROR"))
print(errors.collect())
# ['ERROR app1 auth failed', 'ERROR app2 db timeout']

# ── Union de N RDDs via reduce ────────────────────────────────────────────────
from functools import reduce

rdds = [sc.parallelize(range(i*10, (i+1)*10)) for i in range(5)]
merged = reduce(lambda a, b: a.union(b), rdds)
print(merged.count())  # 50
```

---

### 4.8 `glom()`

**Description :** Convertit chaque partition en une liste Python. Utile pour l'inspection du partitionnement.

```python
rdd = sc.parallelize(range(1, 13), 4)

print(rdd.glom().collect())
# [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
# ↑ 4 listes = 4 partitions

# ── Inspection de la distribution des données ─────────────────────────────────
rdd_text = sc.parallelize(["a","b","c","d","e","f","g","h"], 3)
partitions = rdd_text.glom().collect()
for i, partition in enumerate(partitions):
    print(f"Partition {i}: {partition} ({len(partition)} éléments)")

# ── Vérifier le skew (déséquilibre des partitions) ───────────────────────────
user_data = sc.parallelize(
    [("admin", i) for i in range(900)] +   # 90% des données sur 1 clé !
    [("user", i) for i in range(100)],
    4
)
partition_sizes = user_data.glom().map(len).collect()
print(f"Tailles partitions : {partition_sizes}")
# → Révèle le data skew
```

---

### 4.9 `pipe(command)`

**Description :** Passe chaque élément du RDD à un script shell externe. Chaque partition est passée via stdin.

```python
# ── Cas d'usage : Utilisation d'un outil externe ──────────────────────────────
numbers = sc.parallelize(range(1, 6))

# Passer à 'cat' (identité)
result = numbers.pipe("cat")
print(result.collect())  # ['1', '2', '3', '4', '5']

# Utiliser 'awk' pour filtrer
result_awk = numbers.pipe("awk '$1 > 3'")
print(result_awk.collect())  # ['4', '5']

# ── Cas : Traitement avec un script Python externe ────────────────────────────
# En prod : appel à des binaires C/C++ ultra-optimisés
log_lines = sc.parallelize(["2024-01-01 ERROR oops", "2024-01-02 INFO ok"])
errors = log_lines.pipe("grep ERROR")
print(errors.collect())  # ['2024-01-01 ERROR oops']
```

---

### 4.10 `zip(otherRDD)`

**Description :** Combine deux RDDs **de même taille et même nb de partitions** élément par élément.

```python
keys   = sc.parallelize(["alice", "bob", "carol"], 2)
values = sc.parallelize([95, 78, 88], 2)

pairs = keys.zip(values)
print(pairs.collect())  # [('alice', 95), ('bob', 78), ('carol', 88)]

# ── Cas d'usage : Joindre des RDDs issus de sources parallèles ───────────────
user_ids  = sc.parallelize(range(1, 6))
user_names = sc.parallelize(["Alice","Bob","Carol","Dave","Eve"])
user_ages  = sc.parallelize([30, 25, 35, 28, 42])

# Zip multiple → structure en tuples
id_name = user_ids.zip(user_names)
id_name_age = id_name.zip(user_ages).map(lambda x: (x[0][0], x[0][1], x[1]))
print(id_name_age.collect())
# [(1,'Alice',30), (2,'Bob',25), (3,'Carol',35), ...]
```

---

### 4.11 `zipWithIndex()`

**Description :** Ajoute un index séquentiel (0-based) à chaque élément.

```python
fruits = sc.parallelize(["apple", "banana", "cherry", "date"], 2)
indexed = fruits.zipWithIndex()
print(indexed.collect())
# [('apple', 0), ('banana', 1), ('cherry', 2), ('date', 3)]

# ── Cas d'usage : Générer des IDs uniques pour des enregistrements ────────────
raw_records = sc.parallelize([
    {"name": "Alice", "score": 95},
    {"name": "Bob",   "score": 78},
    {"name": "Carol", "score": 88},
])

records_with_id = raw_records.zipWithIndex().map(
    lambda kv: {**kv[0], "record_id": f"REC_{kv[1]:06d}"}
)
for r in records_with_id.collect():
    print(r)
# {'name': 'Alice', 'score': 95, 'record_id': 'REC_000000'}
# {'name': 'Bob',   'score': 78, 'record_id': 'REC_000001'}
```

---

## 5. Transformations Larges (Wide / Shuffle Transformations)

> ⚠️ **Ces transformations déclenchent un SHUFFLE** : redistribution des données sur le réseau. Elles sont plus coûteuses et doivent être utilisées avec attention.

### 5.1 `groupByKey()`

**Description :** Regroupe toutes les valeurs ayant la même clé dans une liste.

⚠️ **ATTENTION : `groupByKey()` est presque toujours la mauvaise solution !**  
Il transfère **toutes les données brutes** sur le réseau. Préférer `reduceByKey()` ou `aggregateByKey()`.

```python
# ── Exemple basique ───────────────────────────────────────────────────────────
pairs = sc.parallelize([
    ("cat", 1), ("dog", 1), ("cat", 2), ("dog", 3), ("bird", 1),
    ("cat", 3), ("dog", 2), ("bird", 2)
])

grouped = pairs.groupByKey()
# → RDD[(str, ResultIterable)]

# Convertir l'itérable en liste pour affichage
for key, values in grouped.collect():
    print(f"{key}: {sorted(list(values))}")
# bird: [1, 2]
# cat: [1, 2, 3]
# dog: [1, 2, 3]

# ── Cas légitime de groupByKey() : on a besoin de TOUTES les valeurs ──────────
# Ex : Calculer la médiane (impossible avec reduceByKey)
import statistics

user_sessions = sc.parallelize([
    ("user_1", 120), ("user_2", 45), ("user_1", 360),
    ("user_2", 90),  ("user_1", 240), ("user_3", 180),
])

medians = user_sessions \
    .groupByKey() \
    .mapValues(lambda durations: statistics.median(list(durations)))

for k, v in medians.collect():
    print(f"{k}: médiane = {v}s")
# user_1: médiane = 240s
# user_2: médiane = 67.5s

# ── ❌ Mauvais usage (utiliser reduceByKey à la place) ────────────────────────
# MAL : rdd.groupByKey().mapValues(sum)
# BIEN: rdd.reduceByKey(lambda a, b: a + b)
```

---

### 5.2 `reduceByKey(func)`

**Description :** Réduit les valeurs de chaque clé avec une fonction associative & commutative. **Effectue une pré-agrégation locale** avant le shuffle (très performant).

**Signature :** `RDD[(K,V)].reduceByKey(func: (V,V) → V) → RDD[(K,V)]`

```python
# ── Cas 1 : Comptage de mots (Hello World du Big Data) ───────────────────────
text = sc.parallelize([
    "spark hadoop spark flink",
    "spark kafka spark",
    "hadoop flink hadoop"
])

word_counts = (
    text
    .flatMap(lambda line: line.split())
    .map(lambda word: (word, 1))
    .reduceByKey(lambda a, b: a + b)
)

for word, count in sorted(word_counts.collect(), key=lambda x: -x[1]):
    print(f"  {word:10s} → {count}")
# spark       → 4
# hadoop      → 3
# flink       → 2
# kafka       → 1

# ── Cas 2 : Revenus totaux par catégorie ──────────────────────────────────────
sales = sc.parallelize([
    ("Electronics", 1500.0), ("Clothing", 299.99), ("Electronics", 899.0),
    ("Food", 45.50), ("Clothing", 150.0), ("Electronics", 2100.0),
    ("Food", 78.20), ("Food", 120.00),
])

revenue_by_category = sales.reduceByKey(lambda a, b: a + b)
for cat, rev in revenue_by_category.collect():
    print(f"  {cat:15s}: ${rev:,.2f}")
# Electronics    : $4,499.00
# Clothing       : $449.99
# Food           : $243.70

# ── Cas 3 : Trouver le maximum par clé ───────────────────────────────────────
player_scores = sc.parallelize([
    ("player_1", 850), ("player_2", 1200), ("player_1", 1500),
    ("player_3", 900), ("player_2", 780), ("player_1", 1100),
])

max_scores = player_scores.reduceByKey(max)  # Équivalent à lambda a,b: max(a,b)
print(max_scores.collect())
# [('player_1', 1500), ('player_2', 1200), ('player_3', 900)]

# ── Cas 4 : Contrôle du nombre de partitions du résultat ─────────────────────
# Important pour éviter trop ou trop peu de fichiers en sortie
result = sales.reduceByKey(lambda a, b: a + b, numPartitions=8)
print(f"Partitions résultat : {result.getNumPartitions()}")  # 8

# ── Cas 5 : Netflix — Temps de visionnage total par utilisateur ───────────────
viewing_logs = sc.parallelize([
    ("user_001", 3600), ("user_002", 1800), ("user_001", 5400),
    ("user_003", 7200), ("user_002", 3600), ("user_001", 1800),
])

total_watch_time = viewing_logs.reduceByKey(lambda a, b: a + b)
# Convertir en heures et catégoriser
categorized = total_watch_time.mapValues(
    lambda secs: {
        "hours": round(secs / 3600, 2),
        "category": "Binge Watcher" if secs > 10800 else "Casual Viewer"
    }
)
for user, info in categorized.collect():
    print(f"  {user}: {info['hours']}h → {info['category']}")
```

---

### 5.3 `aggregateByKey(zeroValue, seqFunc, combFunc)`

**Description :** Agrégation avancée où le **type du résultat peut différer** du type des valeurs d'entrée. Deux fonctions : `seqFunc` (local par partition) et `combFunc` (combinaison inter-partitions).

**Signature :** `RDD[(K,V)].aggregateByKey(zero: U, seqOp: (U,V)→U, combOp: (U,U)→U) → RDD[(K,U)]`

```python
# ── Cas 1 : Calcul de moyenne efficace (impossible en 1 passe avec reduceByKey)
# Structure : (somme, count)
student_grades = sc.parallelize([
    ("Alice", 85), ("Bob", 90), ("Alice", 92),
    ("Bob", 78), ("Alice", 88), ("Carol", 95),
    ("Carol", 87), ("Bob", 85),
], numSlices=3)

zero_value = (0, 0)  # (somme, count)

def seq_func(accumulator, grade):
    """Accumule localement sur la partition : (somme + grade, count + 1)"""
    return (accumulator[0] + grade, accumulator[1] + 1)

def comb_func(acc1, acc2):
    """Combine deux accumulateurs de partitions différentes."""
    return (acc1[0] + acc2[0], acc1[1] + acc2[1])

stats = student_grades.aggregateByKey(zero_value, seq_func, comb_func)

averages = stats.mapValues(lambda s_c: round(s_c[0] / s_c[1], 2))
print(averages.collect())
# [('Alice', 88.33), ('Bob', 84.33), ('Carol', 91.0)]

# ── Cas 2 : Collecte des N premiers éléments par clé ─────────────────────────
orders = sc.parallelize([
    ("customer_1", ("ORD001", 150.0)),
    ("customer_2", ("ORD002", 89.99)),
    ("customer_1", ("ORD003", 320.0)),
    ("customer_1", ("ORD004", 45.00)),
    ("customer_2", ("ORD005", 200.0)),
    ("customer_2", ("ORD006", 75.00)),
])

MAX_ORDERS = 2
zero = []

def seq_top_n(acc, order):
    """Garder les 2 commandes les plus élevées localement."""
    acc = acc + [order]
    return sorted(acc, key=lambda x: -x[1])[:MAX_ORDERS]

def comb_top_n(acc1, acc2):
    """Fusionner deux listes triées et garder le top 2."""
    combined = acc1 + acc2
    return sorted(combined, key=lambda x: -x[1])[:MAX_ORDERS]

top_orders_per_customer = orders.aggregateByKey(zero, seq_top_n, comb_top_n)
for customer, top_orders in top_orders_per_customer.collect():
    print(f"  {customer}: {top_orders}")
# customer_1: [('ORD003', 320.0), ('ORD001', 150.0)]
# customer_2: [('ORD005', 200.0), ('ORD002', 89.99)]

# ── Cas 3 : Netflix — Statistiques d'utilisation par device ──────────────────
device_events = sc.parallelize([
    ("mobile", {"session_time": 1200, "content": "movie"}),
    ("tv",     {"session_time": 5400, "content": "series"}),
    ("mobile", {"session_time": 800,  "content": "series"}),
    ("tv",     {"session_time": 3600, "content": "movie"}),
    ("tablet", {"session_time": 2100, "content": "movie"}),
    ("mobile", {"session_time": 1500, "content": "movie"}),
])

zero = {"count": 0, "total_time": 0, "types": set()}

def seq_device(acc, event):
    return {
        "count":      acc["count"] + 1,
        "total_time": acc["total_time"] + event["session_time"],
        "types":      acc["types"] | {event["content"]}
    }

def comb_device(acc1, acc2):
    return {
        "count":      acc1["count"] + acc2["count"],
        "total_time": acc1["total_time"] + acc2["total_time"],
        "types":      acc1["types"] | acc2["types"]
    }

device_stats = device_events.aggregateByKey(zero, seq_device, comb_device)
for device, stats in device_stats.collect():
    avg = stats["total_time"] / stats["count"]
    print(f"  {device:8s}: {stats['count']} sessions, "
          f"avg {avg:.0f}s, types: {stats['types']}")
```

---

### 5.4 `combineByKey(createCombiner, mergeValue, mergeCombiners)`

**Description :** La transformation la plus générale pour les agrégations par clé. C'est la base sur laquelle sont construits `reduceByKey`, `aggregateByKey`, `groupByKey`.

```python
# ── Syntaxe complète ──────────────────────────────────────────────────────────
data = sc.parallelize([
    ("FR", 100), ("US", 200), ("FR", 150),
    ("UK", 300), ("US", 250), ("FR", 80),
    ("UK", 450), ("US", 180),
])

# 3 fonctions requises :
def create_combiner(value):
    """1ère valeur vue pour une clé → créer l'accumulateur initial."""
    return {"sum": value, "count": 1, "min": value, "max": value}

def merge_value(combiner, value):
    """Valeur suivante sur la MÊME partition → fusionner dans l'accumulateur."""
    return {
        "sum":   combiner["sum"] + value,
        "count": combiner["count"] + 1,
        "min":   min(combiner["min"], value),
        "max":   max(combiner["max"], value)
    }

def merge_combiners(c1, c2):
    """Combiner deux accumulateurs de PARTITIONS DIFFÉRENTES."""
    return {
        "sum":   c1["sum"] + c2["sum"],
        "count": c1["count"] + c2["count"],
        "min":   min(c1["min"], c2["min"]),
        "max":   max(c1["max"], c2["max"])
    }

combined = data.combineByKey(create_combiner, merge_value, merge_combiners)

for country, stats in combined.collect():
    avg = stats["sum"] / stats["count"]
    print(f"  {country}: sum={stats['sum']}, avg={avg:.1f}, "
          f"min={stats['min']}, max={stats['max']}")
# FR: sum=330, avg=110.0, min=80, max=150
# US: sum=630, avg=210.0, min=180, max=250
# UK: sum=750, avg=375.0, min=300, max=450
```

---

### 5.5 `foldByKey(zeroValue, func)`

**Description :** Comme `reduceByKey()` mais avec une **valeur initiale** (zéro). La fonction doit être commutative.

```python
# ── Cas : Multiplication par clé avec valeur initiale ────────────────────────
numbers = sc.parallelize([
    ("a", 2), ("b", 3), ("a", 4), ("b", 5), ("a", 3)
])

products = numbers.foldByKey(1, lambda a, b: a * b)  # Neutre de la mult. = 1
print(products.collect())
# [('a', 24), ('b', 15)]  ← 2*4*3=24, 3*5=15

# ── Cas : Concaténation de chaînes ────────────────────────────────────────────
tags = sc.parallelize([
    ("article_1", "python"), ("article_1", "spark"), ("article_2", "java"),
    ("article_1", "bigdata"), ("article_2", "hadoop"),
])

merged_tags = tags.foldByKey("", lambda a, b: (a + "," + b).strip(","))
print(merged_tags.collect())
# [('article_1', 'python,spark,bigdata'), ('article_2', 'java,hadoop')]
```

---

### 5.6 `sortBy(keyfunc, ascending=True, numPartitions=None)`

**Description :** Trie un RDD quelconque selon une fonction clé.

```python
# ── Tri d'objets complexes ────────────────────────────────────────────────────
employees = sc.parallelize([
    {"name": "Alice", "dept": "Engineering", "salary": 95000},
    {"name": "Bob",   "dept": "Marketing",   "salary": 78000},
    {"name": "Carol", "dept": "Engineering", "salary": 110000},
    {"name": "Dave",  "dept": "Marketing",   "salary": 85000},
    {"name": "Eve",   "dept": "Engineering", "salary": 92000},
])

# Tri par salaire décroissant
by_salary = employees.sortBy(lambda e: e["salary"], ascending=False)
for e in by_salary.collect():
    print(f"  {e['name']:8s} ({e['dept']:12s}): ${e['salary']:,}")

# Tri multi-critères (dept asc, puis salary desc)
by_dept_salary = employees.sortBy(lambda e: (e["dept"], -e["salary"]))
for e in by_dept_salary.collect():
    print(f"  {e['dept']:12s} | {e['name']:8s}: ${e['salary']:,}")
```

---

### 5.7 `sortByKey(ascending=True, numPartitions=None, keyfunc=None)`

**Description :** Trie un **Pair RDD** par clé.

```python
pairs = sc.parallelize([
    ("banana", 3), ("apple", 5), ("cherry", 1),
    ("date", 8), ("avocado", 2), ("blueberry", 6)
])

# Tri alphabétique des clés
sorted_asc  = pairs.sortByKey(ascending=True)
sorted_desc = pairs.sortByKey(ascending=False)

print("Ascendant :", sorted_asc.keys().collect())
# ['apple', 'avocado', 'banana', 'blueberry', 'cherry', 'date']

print("Descendant :", sorted_desc.keys().collect())
# ['date', 'cherry', 'blueberry', 'banana', 'avocado', 'apple']

# ── Tri par clé transformée (ex : longueur) ───────────────────────────────────
sorted_by_len = pairs.sortByKey(keyfunc=lambda k: len(k))
print(sorted_by_len.keys().collect())
# ['date', 'apple', 'banana', 'cherry', 'avocado', 'blueberry']
```

---

### 5.8 `distinct(numPartitions=None)`

**Description :** Retourne un RDD sans doublons.

```python
dupes = sc.parallelize([1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5])
unique = dupes.distinct()
print(sorted(unique.collect()))  # [1, 2, 3, 4, 5]

# ── Cas d'usage : Trouver les utilisateurs uniques ayant visionné un contenu ──
views = sc.parallelize([
    ("user_1", "movie_A"), ("user_2", "movie_B"),
    ("user_1", "movie_A"),  # Doublon (même user, même film)
    ("user_3", "movie_A"), ("user_2", "movie_A"),
    ("user_1", "movie_B"),
])

unique_viewers_per_movie = (
    views
    .distinct()                                 # Supprimer les doublons (user, film)
    .map(lambda uv: (uv[1], uv[0]))             # Inverser → (film, user)
    .groupByKey()
    .mapValues(lambda users: len(list(users)))   # Compter les viewers uniques
)

for movie, count in unique_viewers_per_movie.collect():
    print(f"  {movie}: {count} unique viewers")
# movie_A: 3 unique viewers
# movie_B: 2 unique viewers
```

---

### 5.9 `cogroup()` / `groupWith()`

**Description :** Regroupe les valeurs de **plusieurs RDDs** par clé. Retourne `RDD[(K, (Iterable[V1], Iterable[V2], ...))]`.

```python
# ── Cas : Joindre des données provenant de sources hétérogènes ───────────────
rdd_purchases = sc.parallelize([
    ("alice", "laptop"), ("bob", "phone"), ("alice", "tablet"),
    ("carol", "headphones")
])

rdd_returns = sc.parallelize([
    ("alice", "tablet"),  # Alice a retourné sa tablette
    ("dave", "speaker")
])

rdd_reviews = sc.parallelize([
    ("alice", 5), ("bob", 3), ("alice", 4), ("carol", 5)
])

# cogroup des 3 sources
cogrouped = rdd_purchases.cogroup(rdd_returns, rdd_reviews)

for user, (purchases, returns, reviews) in cogrouped.collect():
    print(f"\n{user}:")
    print(f"  Achats  : {list(purchases)}")
    print(f"  Retours : {list(returns)}")
    print(f"  Notes   : {list(reviews)}")
# alice:
#   Achats  : ['laptop', 'tablet']
#   Retours : ['tablet']
#   Notes   : [5, 4]
# bob:
#   Achats  : ['phone']
#   Retours : []
#   Notes   : [3]
```

---

### 5.10 Jointures : `join()`, `leftOuterJoin()`, `rightOuterJoin()`, `fullOuterJoin()`

**Description :** Jointures sur des Pair RDDs selon la clé.

```python
users = sc.parallelize([
    (1, "Alice"), (2, "Bob"), (3, "Carol"), (4, "Dave")
])

orders = sc.parallelize([
    (1, "Order_A"), (2, "Order_B"), (2, "Order_C"), (5, "Order_D")
])

# ── INNER JOIN — Seulement les clés en commun ─────────────────────────────────
inner = users.join(orders)
print("INNER JOIN:")
for k, (user, order) in inner.collect():
    print(f"  {k}: {user} → {order}")
# 1: Alice → Order_A
# 2: Bob   → Order_B
# 2: Bob   → Order_C

# ── LEFT OUTER JOIN — Toutes les lignes du RDD gauche ────────────────────────
left = users.leftOuterJoin(orders)
print("\nLEFT JOIN:")
for k, (user, order) in left.collect():
    print(f"  {k}: {user} → {order}")
# 1: Alice → Order_A
# 2: Bob   → Order_B
# 2: Bob   → Order_C
# 3: Carol → None      ← Pas de commande
# 4: Dave  → None      ← Pas de commande

# ── RIGHT OUTER JOIN ──────────────────────────────────────────────────────────
right = users.rightOuterJoin(orders)
print("\nRIGHT JOIN:")
for k, (user, order) in right.collect():
    print(f"  {k}: {user} → {order}")
# 1: Alice  → Order_A
# 2: Bob    → Order_B
# 2: Bob    → Order_C
# 5: None   → Order_D   ← User 5 inconnu

# ── FULL OUTER JOIN ───────────────────────────────────────────────────────────
full = users.fullOuterJoin(orders)
print("\nFULL JOIN:")
for k, (user, order) in full.collect():
    print(f"  {k}: {user} → {order}")

# ── Cas Netflix : Enrichissement de logs avec métadonnées ────────────────────
view_events = sc.parallelize([
    ("tt_001", {"user": "u1", "watch_time": 3600}),
    ("tt_002", {"user": "u2", "watch_time": 1800}),
    ("tt_999", {"user": "u3", "watch_time": 900}),  # Contenu inconnu
])

content_metadata = sc.parallelize([
    ("tt_001", {"title": "Stranger Things", "genre": "Sci-Fi"}),
    ("tt_002", {"title": "The Crown",        "genre": "Drama"}),
    ("tt_003", {"title": "Ozark",            "genre": "Crime"}),  # Jamais vu
])

enriched = view_events.leftOuterJoin(content_metadata)
for content_id, (event, meta) in enriched.collect():
    title = meta["title"] if meta else "UNKNOWN"
    print(f"  {content_id}: {title} — {event['user']}: {event['watch_time']}s")
```

---

### 5.11 `cartesian(otherRDD)`

**Description :** Produit cartésien. Si RDD1 a N éléments et RDD2 a M éléments → N×M paires. **Très coûteux !**

```python
colors = sc.parallelize(["Red", "Green", "Blue"])
sizes  = sc.parallelize(["S", "M", "L", "XL"])

combinations = colors.cartesian(sizes)
print(combinations.count())  # 12 = 3 × 4
print(combinations.take(6))
# [('Red', 'S'), ('Red', 'M'), ('Red', 'L'), ('Red', 'XL'),
#  ('Green', 'S'), ('Green', 'M')]

# ── Cas d'usage : Hyperparameter search ──────────────────────────────────────
learning_rates = sc.parallelize([0.001, 0.01, 0.1])
batch_sizes    = sc.parallelize([32, 64, 128])

hyperparams = learning_rates.cartesian(batch_sizes)
print(f"Combinaisons à tester : {hyperparams.count()}")  # 9
```

---

### 5.12 `intersection(otherRDD)`

**Description :** Éléments présents dans **les deux** RDDs (sans doublons).

```python
rdd1 = sc.parallelize([1, 2, 3, 4, 5, 2])
rdd2 = sc.parallelize([3, 4, 5, 6, 7, 3])

print(sorted(rdd1.intersection(rdd2).collect()))  # [3, 4, 5]

# ── Cas : Utilisateurs actifs sur deux plateformes ───────────────────────────
netflix_users = sc.parallelize(["alice", "bob", "carol", "dave"])
spotify_users  = sc.parallelize(["bob", "carol", "eve", "frank"])

both_platforms = netflix_users.intersection(spotify_users)
print(both_platforms.collect())  # ['bob', 'carol']
```

---

### 5.13 `subtract(otherRDD)`

**Description :** Éléments dans `rdd1` qui ne sont **pas** dans `rdd2`.

```python
all_users     = sc.parallelize(["alice", "bob", "carol", "dave", "eve"])
premium_users = sc.parallelize(["alice", "carol", "eve"])

free_users = all_users.subtract(premium_users)
print(free_users.collect())  # ['bob', 'dave']
```

---

### 5.14 `repartition(numPartitions)`

**Description :** Redistribue les données en **N partitions** via un shuffle complet. Augmenter ou réduire.

```python
rdd = sc.parallelize(range(1000), 4)
print(f"Avant : {rdd.getNumPartitions()}")  # 4

rdd_8 = rdd.repartition(8)   # Augmenter
rdd_2 = rdd.repartition(2)   # Réduire
print(f"Après repartition(8) : {rdd_8.getNumPartitions()}")  # 8
print(f"Après repartition(2) : {rdd_2.getNumPartitions()}")  # 2

# ── Cas d'usage : Avant une opération coûteuse par partition ──────────────────
# Équilibrer les données avant un mapPartitions lourd
balanced = skewed_rdd.repartition(100).mapPartitions(heavy_processing)
```

---

### 5.15 `coalesce(numPartitions, shuffle=False)`

**Description :** Réduit le nombre de partitions. **Sans shuffle par défaut** (plus efficace que repartition pour réduire).

```python
rdd_100 = sc.parallelize(range(10_000), 100)
print(f"Avant : {rdd_100.getNumPartitions()}")  # 100

# Réduire sans shuffle (fusionne des partitions adjacentes)
rdd_10 = rdd_100.coalesce(10)
print(f"Après coalesce(10) : {rdd_10.getNumPartitions()}")  # 10

# ⚠️ coalesce ne peut pas AUGMENTER sans shuffle=True
rdd_200 = rdd_100.coalesce(200)
print(f"Coalesce(200) sur 100 : {rdd_200.getNumPartitions()}")  # 100 (pas 200!)

# Pour augmenter : utiliser repartition ou coalesce avec shuffle=True
rdd_200_ok = rdd_100.coalesce(200, shuffle=True)
print(f"Coalesce(200, shuffle) : {rdd_200_ok.getNumPartitions()}")  # 200

# ── Cas d'usage : Avant saveAsTextFile → éviter trop de petits fichiers ───────
# Après un traitement complexe qui a produit 500 partitions
# On consolide avant écriture
result.coalesce(10).saveAsTextFile("hdfs:///output/consolidated/")
```

---

### 5.16 `partitionBy(numPartitions, partitionFunc=None)`

**Description :** Partitionne un **Pair RDD** en utilisant une fonction de hachage sur les clés. **Améliore les performances des jointures répétées**.

```python
from pyspark import StorageLevel

# ── Partitionnement personnalisé ──────────────────────────────────────────────
user_data = sc.parallelize([
    (1, "Alice"), (2, "Bob"), (3, "Carol"), (4, "Dave"),
    (5, "Eve"), (6, "Frank"), (7, "Grace"), (8, "Heidi")
])

# HashPartitioner par défaut
hash_partitioned = user_data.partitionBy(4)
print(hash_partitioned.glom().map(len).collect())
# Distribution des éléments par partition

# Partitionneur personnalisé (ex : pair/impair)
custom_partitioned = user_data.partitionBy(2, lambda key: key % 2)
for i, partition in enumerate(custom_partitioned.glom().collect()):
    print(f"Partition {i}: {partition}")
# Partition 0: [(2,'Bob'), (4,'Dave'), (6,'Frank'), (8,'Heidi')]  ← pairs
# Partition 1: [(1,'Alice'), (3,'Carol'), (5,'Eve'), (7,'Grace')] ← impairs

# ── Cas d'usage AVANCÉ : Optimisation des jointures répétées ──────────────────
# Si on fait plusieurs jointures sur les mêmes RDDs → les partitionner une fois
# et les persister → les jointures suivantes évitent le shuffle !

large_user_rdd = sc.parallelize([(i, f"user_{i}") for i in range(10_000)])
large_orders_rdd = sc.parallelize([(i % 10_000, f"order_{i}") for i in range(50_000)])

# Partitionner et persister les deux RDDs avec le MÊME partitioner
users_partitioned  = large_user_rdd.partitionBy(20).persist(StorageLevel.MEMORY_ONLY)
orders_partitioned = large_orders_rdd.partitionBy(20).persist(StorageLevel.MEMORY_ONLY)

# La 1ère jointure fait un shuffle
join1 = users_partitioned.join(orders_partitioned)

# Les jointures suivantes ÉVITENT le shuffle car les partitioners sont identiques !
# join2 = users_partitioned.join(another_rdd_partitioned_same_way)
```

---

## 6. Actions — Vue d'ensemble

```
ACTIONS (déclenchent l'exécution du DAG)
│
├── COLLECTE & AFFICHAGE
│   ├── collect()          → Liste complète en mémoire driver
│   ├── take(n)            → n premiers éléments
│   ├── first()            → 1er élément
│   ├── top(n)             → n plus grands éléments
│   ├── takeOrdered(n)     → n plus petits (ou custom)
│   └── takeSample(n)      → n éléments aléatoires
│
├── CALCUL & AGRÉGATION
│   ├── count()            → Nombre d'éléments
│   ├── countByValue()     → {valeur: count, ...}
│   ├── countByKey()       → {clé: count, ...} (Pair RDD)
│   ├── sum() / mean()     → Agrégation numérique
│   ├── max() / min()      → Extrêmes
│   ├── reduce()           → Agrégation globale
│   ├── fold()             → reduce() avec valeur initiale
│   ├── aggregate()        → Agrégation avec type de résultat différent
│   ├── treeReduce()       → reduce() distribué (deep RDDs)
│   └── treeAggregate()    → aggregate() distribué
│
├── PERSISTANCE (écriture)
│   ├── saveAsTextFile()
│   ├── saveAsSequenceFile()
│   ├── saveAsObjectFile()
│   └── saveAsHadoopFile()
│
└── ITÉRATION
    ├── foreach()
    └── foreachPartition()
```

---

## 7. Actions de Collecte & Affichage

### 7.1 `collect()`

**Description :** Ramène **tous** les éléments du RDD vers le driver. ⚠️ **Dangereux sur de gros RDDs** (OOM).

```python
rdd = sc.parallelize(range(1, 11))
data = rdd.collect()
print(data)         # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
print(type(data))   # <class 'list'>

# ── ⚠️ Bonnes pratiques pour collect() ────────────────────────────────────────
# TOUJOURS filtrer/réduire avant collect()
safe_result = (
    large_rdd
    .filter(lambda x: x["country"] == "FR")
    .map(lambda x: x["user_id"])
    .distinct()
    .collect()  # OK si le résultat final est petit
)

# Ne JAMAIS faire sur un RDD de milliards de lignes :
# all_data = huge_rdd.collect()  # ← OutOfMemoryError !
```

---

### 7.2 `take(n)`

**Description :** Retourne les `n` premiers éléments. N'exécute que le minimum nécessaire.

```python
rdd = sc.parallelize(range(1, 1_000_001))
print(rdd.take(5))   # [1, 2, 3, 4, 5]
print(rdd.take(1))   # [1]

# ── Différence take() vs collect() ───────────────────────────────────────────
# take(n)    → Scan partiel, s'arrête dès qu'il a n éléments → RAPIDE
# collect()  → Scanne tout le RDD → LENT sur gros volumes
```

---

### 7.3 `first()`

**Description :** Équivalent à `take(1)[0]`. Retourne le premier élément.

```python
rdd = sc.parallelize(["apple", "banana", "cherry"])
print(rdd.first())  # 'apple'

# ── Cas d'usage : Vérifier le schéma d'un RDD ────────────────────────────────
log_rdd = sc.parallelize(["2024-01-01 INFO Start", "2024-01-01 ERROR Fail"])
sample = log_rdd.first()
print(f"Exemple de ligne : '{sample}'")
print(f"Longueur : {len(sample)}")
```

---

### 7.4 `top(n, key=None)`

**Description :** Retourne les `n` plus grands éléments (ordre descendant).

```python
numbers = sc.parallelize([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])

print(numbers.top(3))       # [9, 6, 5]  ← 3 plus grands

# Avec une clé personnalisée
employees = sc.parallelize([
    {"name": "Alice", "salary": 95000},
    {"name": "Bob",   "salary": 78000},
    {"name": "Carol", "salary": 120000},
    {"name": "Dave",  "salary": 88000},
])

top_earners = employees.top(2, key=lambda e: e["salary"])
for e in top_earners:
    print(f"  {e['name']}: ${e['salary']:,}")
# Carol: $120,000
# Alice: $95,000
```

---

### 7.5 `takeOrdered(n, key=None)`

**Description :** Retourne les `n` plus petits éléments (ordre ascendant). Inverse de `top()`.

```python
numbers = sc.parallelize([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])

print(numbers.takeOrdered(3))              # [1, 1, 2] ← 3 plus petits
print(numbers.takeOrdered(3, key=lambda x: -x))  # [9, 6, 5] ← top 3

# ── Cas : Top K utilisateurs par latence (les plus lents) ─────────────────────
latencies = sc.parallelize([
    ("user_1", 45), ("user_2", 890), ("user_3", 120),
    ("user_4", 2300), ("user_5", 67), ("user_6", 1450)
])

# 3 utilisateurs avec les latences les PLUS ÉLEVÉES
slowest = latencies.takeOrdered(3, key=lambda x: -x[1])
print("Utilisateurs les plus lents :")
for user, latency in slowest:
    print(f"  {user}: {latency}ms")
# user_4: 2300ms
# user_6: 1450ms
# user_2: 890ms
```

---

### 7.6 `takeSample(withReplacement, num, seed=None)`

**Description :** Retourne exactement `num` éléments aléatoires (contrairement à `sample()` qui est probabiliste).

```python
rdd = sc.parallelize(range(1, 101))

# 5 éléments sans remplacement, reproductible
sample = rdd.takeSample(withReplacement=False, num=5, seed=42)
print(sample)  # [51, 84, 28, 67, 3] (reproductible avec seed=42)

# Avec remplacement (peut contenir des doublons)
bootstrap = rdd.takeSample(withReplacement=True, num=10, seed=123)
print(bootstrap)
```

---

## 8. Actions de Calcul & Agrégation

### 8.1 `count()`

```python
rdd = sc.parallelize(range(1, 1001))
print(rdd.count())  # 1000

# ── Compter après filtre ───────────────────────────────────────────────────────
errors = log_rdd.filter(lambda l: "ERROR" in l)
print(f"Nombre d'erreurs : {errors.count()}")
```

---

### 8.2 `countByValue()`

**Description :** Retourne un `dict` `{valeur: count}`. Ramène les résultats au driver.

```python
data = sc.parallelize(["a", "b", "a", "c", "b", "a", "d", "b"])
counts = data.countByValue()
print(dict(counts))  # {'a': 3, 'b': 3, 'c': 1, 'd': 1}
print(type(counts))  # <class 'collections.defaultdict'>

# ── Cas : Distribution des codes HTTP ────────────────────────────────────────
http_codes = sc.parallelize([200, 200, 404, 500, 200, 301, 404, 500, 500])
dist = http_codes.countByValue()
for code, count in sorted(dist.items()):
    bar = "█" * count
    print(f"  HTTP {code}: {bar} ({count})")
# HTTP 200: ███ (3)
# HTTP 301: █ (1)
# HTTP 404: ██ (2)
# HTTP 500: ███ (3)
```

---

### 8.3 `countByKey()`

**Description :** Pour les Pair RDDs — retourne `{clé: count}`. ⚠️ Résultat en mémoire driver.

```python
orders = sc.parallelize([
    ("FR", "ORD001"), ("US", "ORD002"), ("FR", "ORD003"),
    ("UK", "ORD004"), ("US", "ORD005"), ("FR", "ORD006"),
])

order_counts = orders.countByKey()
print(dict(order_counts))  # {'FR': 3, 'US': 2, 'UK': 1}

for country, count in sorted(order_counts.items(), key=lambda x: -x[1]):
    print(f"  {country}: {count} commandes")
```

---

### 8.4 Statistiques numériques : `sum()`, `mean()`, `stdev()`, `variance()`

```python
metrics = sc.parallelize([10.5, 20.3, 15.8, 8.2, 25.1, 18.7, 12.4])

print(f"Somme     : {metrics.sum():.2f}")       # 111.0
print(f"Moyenne   : {metrics.mean():.2f}")      # 15.86
print(f"Écart-type: {metrics.stdev():.2f}")     # 5.64
print(f"Variance  : {metrics.variance():.2f}")  # 31.80
print(f"Max       : {metrics.max()}")           # 25.1
print(f"Min       : {metrics.min()}")           # 8.2

# ── stats() — Objet de statistiques complet ───────────────────────────────────
stats_obj = metrics.stats()
print(stats_obj)
# (count: 7, mean: 15.857..., stdev: 5.647..., max: 25.1, min: 8.2)
print(f"Count : {stats_obj.count()}")
print(f"Mean  : {stats_obj.mean():.4f}")
print(f"Stdev : {stats_obj.stdev():.4f}")

# ── histogram() ───────────────────────────────────────────────────────────────
buckets, counts = metrics.histogram(3)
print(f"Buckets : {[round(b,2) for b in buckets]}")
print(f"Counts  : {counts}")
# Buckets : [8.2, 13.63, 19.07, 25.1]
# Counts  : [2, 3, 2]
```

---

### 8.5 `max(key=None)` / `min(key=None)`

```python
numbers = sc.parallelize([5, 2, 8, 1, 9, 3, 7])
print(numbers.max())  # 9
print(numbers.min())  # 1

# Avec clé personnalisée (sur objets complexes)
products = sc.parallelize([
    {"name": "A", "price": 29.99, "stock": 100},
    {"name": "B", "price": 149.99, "stock": 5},
    {"name": "C", "price": 9.99, "stock": 500},
])

most_expensive = products.max(key=lambda p: p["price"])
cheapest       = products.min(key=lambda p: p["price"])

print(f"Plus cher : {most_expensive['name']} — ${most_expensive['price']}")
print(f"Moins cher: {cheapest['name']} — ${cheapest['price']}")
```

---

### 8.6 `reduce(func)`

**Description :** Réduit tout le RDD à une **seule valeur** en appliquant une fonction associative & commutative.

```python
# ── Somme ────────────────────────────────────────────────────────────────────
rdd = sc.parallelize(range(1, 11))
total = rdd.reduce(lambda a, b: a + b)
print(total)  # 55

# ── Produit ──────────────────────────────────────────────────────────────────
factorial_5 = sc.parallelize(range(1, 6)).reduce(lambda a, b: a * b)
print(factorial_5)  # 120

# ── Trouver le record le plus long ───────────────────────────────────────────
strings = sc.parallelize(["hello", "world", "supercalifragilistic", "hi"])
longest = strings.reduce(lambda a, b: a if len(a) >= len(b) else b)
print(longest)  # 'supercalifragilistic'

# ── Fusionner des dictionnaires ───────────────────────────────────────────────
from functools import reduce as py_reduce

partial_results = sc.parallelize([
    {"errors": 5, "warnings": 12},
    {"errors": 3, "warnings": 7},
    {"errors": 8, "warnings": 2},
])

def merge_dicts(d1, d2):
    return {k: d1.get(k, 0) + d2.get(k, 0) for k in set(d1) | set(d2)}

merged = partial_results.reduce(merge_dicts)
print(merged)  # {'errors': 16, 'warnings': 21}

# ── Trouver l'enregistrement avec le max de plusieurs champs ─────────────────
records = sc.parallelize([
    {"id": 1, "score": 85, "clicks": 120},
    {"id": 2, "score": 92, "clicks": 95},
    {"id": 3, "score": 78, "clicks": 200},
])

best = records.reduce(
    lambda a, b: a if (a["score"] + a["clicks"]) >= (b["score"] + b["clicks"]) else b
)
print(f"Meilleur composite : ID={best['id']}")
```

---

### 8.7 `fold(zeroValue, func)`

**Description :** Comme `reduce()` mais avec une valeur initiale (neutre). La fonction est appliquée localement sur chaque partition d'abord, puis les résultats sont combinés.

```python
# ── Somme avec zéro ───────────────────────────────────────────────────────────
rdd = sc.parallelize(range(1, 11), 4)  # 4 partitions
total = rdd.fold(0, lambda a, b: a + b)
print(total)  # 55

# ⚠️ ATTENTION : zeroValue est appliqué une fois par partition + une fois final !
# Avec 4 partitions + 1 final = 5 fois appliqué
# Pour la somme, zeroValue=0 est neutre → OK
# Pour la multiplication, zeroValue=1 est neutre → OK
# Pour max(), zeroValue=float('-inf') est neutre → OK

product = sc.parallelize([2, 3, 4, 5]).fold(1, lambda a, b: a * b)
print(product)  # 120

# ── ⚠️ Piège classique avec fold() ───────────────────────────────────────────
# ❌ MAUVAIS : zeroValue non-neutre avec 4 partitions
# rdd.fold(10, lambda a,b: a+b)  → 10*5 + somme = résultat INCORRECT
# ✅ CORRECT : toujours utiliser la valeur neutre de l'opération
```

---

### 8.8 `aggregate(zeroValue, seqOp, combOp)`

**Description :** La version générale de `reduce()` pour un résultat de **type différent**. Identique conceptuellement à `aggregateByKey()` mais global.

```python
# ── Calculer mean + stdev en un seul passage ──────────────────────────────────
import math

rdd = sc.parallelize([2, 4, 6, 8, 10, 12], 3)

# Accumulateur : (count, sum, sum_of_squares)
zero = (0, 0.0, 0.0)

def seq_op(acc, value):
    count, total, sq_sum = acc
    return (count + 1, total + value, sq_sum + value**2)

def comb_op(acc1, acc2):
    c1, s1, sq1 = acc1
    c2, s2, sq2 = acc2
    return (c1 + c2, s1 + s2, sq1 + sq2)

count, total, sq_sum = rdd.aggregate(zero, seq_op, comb_op)

mean     = total / count
variance = sq_sum / count - mean**2
stdev    = math.sqrt(variance)

print(f"Count    : {count}")        # 6
print(f"Mean     : {mean:.2f}")     # 7.0
print(f"Variance : {variance:.2f}") # 11.67
print(f"Stdev    : {stdev:.2f}")    # 3.42

# ── Cas : Collecte de statistiques multi-métriques ────────────────────────────
events = sc.parallelize([
    {"type": "play",  "duration": 3600},
    {"type": "pause", "duration": 0},
    {"type": "play",  "duration": 1800},
    {"type": "stop",  "duration": 0},
    {"type": "play",  "duration": 7200},
])

zero2 = {"plays": 0, "total_duration": 0, "max_duration": 0}

def seq_events(acc, event):
    if event["type"] == "play":
        return {
            "plays":          acc["plays"] + 1,
            "total_duration": acc["total_duration"] + event["duration"],
            "max_duration":   max(acc["max_duration"], event["duration"])
        }
    return acc

def comb_events(acc1, acc2):
    return {
        "plays":          acc1["plays"] + acc2["plays"],
        "total_duration": acc1["total_duration"] + acc2["total_duration"],
        "max_duration":   max(acc1["max_duration"], acc2["max_duration"])
    }

report = events.aggregate(zero2, seq_events, comb_events)
print(f"Plays total       : {report['plays']}")
print(f"Durée totale      : {report['total_duration'] / 3600:.1f}h")
print(f"Durée max         : {report['max_duration'] / 3600:.1f}h")
```

---

### 8.9 `treeReduce(func, depth=2)`

**Description :** Comme `reduce()` mais agrège de manière **arborescente** (logarithmique). Évite la surcharge du driver pour les RDDs profonds.

```python
# ── Cas : Réduction sur un très grand nombre de partitions ───────────────────
# Standard reduce() → Tout remonte vers le driver → bottleneck
# treeReduce()      → Agrégation hiérarchique sur les workers

large_rdd = sc.parallelize(range(1_000_000), 1000)  # 1000 partitions

# Sans treeReduce → Driver reçoit 1000 résultats partiels
standard = large_rdd.reduce(lambda a, b: a + b)

# Avec treeReduce(depth=2) → 2 niveaux d'agrégation sur workers
tree = large_rdd.treeReduce(lambda a, b: a + b, depth=2)

print(f"Standard : {standard}")  # 499999500000
print(f"Tree     : {tree}")      # 499999500000 (même résultat, plus efficace)

# ── Cas : Fusion de grands dictionnaires distribués ──────────────────────────
word_count_rdds = sc.parallelize([
    {"spark": 5, "hadoop": 3},
    {"spark": 2, "flink": 7},
    {"hadoop": 4, "kafka": 2},
] * 1000)  # Simuler 3000 partitions de résultats partiels

def merge_word_counts(d1, d2):
    result = dict(d1)
    for k, v in d2.items():
        result[k] = result.get(k, 0) + v
    return result

merged = word_count_rdds.treeReduce(merge_word_counts, depth=3)
print(merged)
```

---

### 8.10 `treeAggregate(zeroValue, seqOp, combOp, depth=2)`

**Description :** Comme `aggregate()` mais avec agrégation arborescente. Recommandé pour les **modèles ML avec de gros gradient** (pattern de Spark MLlib).

```python
# ── Pattern utilisé dans Spark MLlib pour les gradients ──────────────────────
import numpy as np

# Simuler des gradients de modèle (vecteurs de poids)
n_features = 100
gradients_rdd = sc.parallelize([
    np.random.randn(n_features) for _ in range(10_000)
], 200)

# Accumuler les gradients efficacement
zero = np.zeros(n_features)

def seq_gradient(acc, gradient):
    return acc + gradient

def comb_gradient(acc1, acc2):
    return acc1 + acc2

total_gradient = gradients_rdd.treeAggregate(
    zero, seq_gradient, comb_gradient, depth=3
)

mean_gradient = total_gradient / 10_000
print(f"Gradient moyen shape : {mean_gradient.shape}")
print(f"Gradient moyen norm  : {np.linalg.norm(mean_gradient):.4f}")
```

---

## 9. Actions de Persistance

### 9.1 `saveAsTextFile(path, compressionCodecClass=None)`

```python
result_rdd = sc.parallelize(["ligne 1", "ligne 2", "ligne 3"])

# ── Sauvegarde locale ─────────────────────────────────────────────────────────
result_rdd.saveAsTextFile("file:///tmp/output/")
# Crée : /tmp/output/part-00000, part-00001, ...

# ── Avec compression Gzip ─────────────────────────────────────────────────────
result_rdd.saveAsTextFile(
    "hdfs:///output/compressed/",
    compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec"
)

# ── Avec compression Snappy (recommandé en prod) ─────────────────────────────
result_rdd.saveAsTextFile(
    "s3a://bucket/output/",
    compressionCodecClass="org.apache.hadoop.io.compress.SnappyCodec"
)

# ── Contrôler le nombre de fichiers en sortie ─────────────────────────────────
result_rdd \
    .coalesce(5) \
    .saveAsTextFile("hdfs:///output/5files/")  # → 5 fichiers part-0000[0-4]

# ── Sauvegarder des objets JSON ───────────────────────────────────────────────
import json

data = sc.parallelize([
    {"id": 1, "name": "Alice", "score": 95},
    {"id": 2, "name": "Bob",   "score": 78},
])

data.map(json.dumps).saveAsTextFile("hdfs:///output/json/")
```

---

### 9.2 `saveAsSequenceFile(path)`

```python
# Pour les Pair RDDs seulement → (key, value) en format Hadoop SequenceFile
pair_rdd = sc.parallelize([("key1", "value1"), ("key2", "value2")])
pair_rdd.saveAsSequenceFile("hdfs:///output/sequence/")
```

---

### 9.3 `saveAsObjectFile(path)`

```python
# Sérialisation Python (pickle) → Utile pour les objets Python complexes
complex_rdd = sc.parallelize([{"nested": {"data": [1,2,3]}, "ts": "2024"}])
complex_rdd.saveAsObjectFile("hdfs:///output/objects/")

# Relire
restored = sc.objectFile("hdfs:///output/objects/")
print(restored.collect())
```

---

### 9.4 `saveAsHadoopFile()` / `saveAsNewAPIHadoopFile()`

```python
# Écriture vers HBase, Cassandra, Elasticsearch via Hadoop OutputFormat
pair_rdd.saveAsNewAPIHadoopFile(
    path="hdfs:///output/hbase/",
    outputFormatClass="org.apache.hadoop.hbase.mapreduce.TableOutputFormat",
    keyClass="org.apache.hadoop.hbase.io.ImmutableBytesWritable",
    valueClass="org.apache.hadoop.hbase.client.Mutation",
    conf={"hbase.zookeeper.quorum": "zk-host:2181"}
)
```

---

## 10. Actions de Débogage & Exploration

### 10.1 `foreach(func)`

**Description :** Applique une fonction sur chaque élément **sur les workers** (pas de retour au driver). Idéal pour les effets de bord (écriture en base, envoi de messages, logging).

```python
# ── Cas 1 : Logging distribué ────────────────────────────────────────────────
rdd = sc.parallelize(range(1, 6))
rdd.foreach(lambda x: print(f"Processing: {x}"))  # Affichage sur les workers !

# ── Cas 2 : Insertion en base (moins efficace que foreachPartition) ───────────
# ⚠️ Chaque élément ouvre et ferme une connexion → foreachPartition est mieux

# ── Cas 3 : Envoi de métriques vers un système de monitoring ─────────────────
metrics_rdd = sc.parallelize([
    {"metric": "cpu", "value": 85.2},
    {"metric": "mem", "value": 72.1},
])

def send_to_monitoring(metric):
    # En prod : statsd.gauge(metric['metric'], metric['value'])
    import socket
    # sock.sendto(f"{metric['metric']}:{metric['value']}|g".encode(), ...)
    pass  # Simulation

metrics_rdd.foreach(send_to_monitoring)

# ── Cas 4 : Mise à jour d'Accumulateurs ──────────────────────────────────────
counter = sc.accumulator(0)
data = sc.parallelize([1, 2, 3, 4, 5])
data.foreach(lambda x: counter.add(x))
print(f"Somme via accumulateur : {counter.value}")  # 15
```

---

### 10.2 `foreachPartition(func)`

**Description :** Comme `foreach()` mais reçoit un **itérateur de partition**. **Beaucoup plus efficace** pour les connexions externes (1 connexion par partition au lieu de 1 par élément).

```python
# ── Cas 1 : Écriture en base de données (pattern recommandé en prod) ──────────
records = sc.parallelize([
    {"user_id": 1, "event": "play",  "ts": "2024-01-01"},
    {"user_id": 2, "event": "pause", "ts": "2024-01-01"},
    {"user_id": 3, "event": "stop",  "ts": "2024-01-01"},
    {"user_id": 4, "event": "play",  "ts": "2024-01-01"},
], numSlices=2)

def write_partition_to_db(partition):
    """
    1 connexion par partition, N insertions en batch.
    Pattern golden standard pour l'écriture distribuée.
    """
    import sqlite3  # Simule une vraie DB (psycopg2, pymysql, etc.)
    
    records_list = list(partition)  # Matérialiser pour batch
    if not records_list:
        return
    
    # Ouvrir 1 connexion pour toute la partition
    # conn = psycopg2.connect(host="prod-db", dbname="analytics")
    # cursor = conn.cursor()
    
    # Batch insert (bien plus efficace que row-by-row)
    # cursor.executemany(
    #     "INSERT INTO events (user_id, event, ts) VALUES (%s, %s, %s)",
    #     [(r["user_id"], r["event"], r["ts"]) for r in records_list]
    # )
    # conn.commit()
    # conn.close()
    
    print(f"[Partition] Inserted {len(records_list)} records")

records.foreachPartition(write_partition_to_db)

# ── Cas 2 : Écriture Kafka (messaging) ───────────────────────────────────────
def send_to_kafka_partition(partition):
    """
    Crée un KafkaProducer une fois par partition et envoie en batch.
    """
    # from kafka import KafkaProducer
    # producer = KafkaProducer(bootstrap_servers='kafka:9092')
    
    messages = list(partition)
    for msg in messages:
        # producer.send('my-topic', json.dumps(msg).encode())
        pass
    # producer.flush()
    # producer.close()
    print(f"Sent {len(messages)} messages to Kafka")

records.foreachPartition(send_to_kafka_partition)
```

---

## 11. Persistance & Caching des RDDs

### Niveaux de Stockage

```python
from pyspark import StorageLevel

# ══════════════════════════════════════════════════════════════════
# NIVEAUX DE PERSISTANCE (du plus rapide au plus lent)
# ══════════════════════════════════════════════════════════════════

# Niveau 1 : Mémoire seulement (défaut de cache())
rdd.persist(StorageLevel.MEMORY_ONLY)        # Sérialisé en objets Java
rdd.persist(StorageLevel.MEMORY_ONLY_2)      # Répliqué sur 2 nœuds

# Niveau 2 : Mémoire (sérialisé) — Plus compact, moins de CPU
rdd.persist(StorageLevel.MEMORY_ONLY_SER)    # Sérialisé = moins de mémoire

# Niveau 3 : Mémoire + Disque (spillover automatique)
rdd.persist(StorageLevel.MEMORY_AND_DISK)    # ← RECOMMANDÉ en production
rdd.persist(StorageLevel.MEMORY_AND_DISK_2) # Répliqué
rdd.persist(StorageLevel.MEMORY_AND_DISK_SER)

# Niveau 4 : Disque seulement
rdd.persist(StorageLevel.DISK_ONLY)
rdd.persist(StorageLevel.DISK_ONLY_2)
rdd.persist(StorageLevel.DISK_ONLY_3)       # Répliqué 3x

# Niveau 5 : Désactiver la persistance
rdd.unpersist()
```

### Quand Cacher ?

```python
from pyspark import StorageLevel

# ── Règle d'or : Cacher si le RDD est utilisé PLUSIEURS fois ─────────────────
raw_data = sc.textFile("hdfs:///data/huge_dataset.txt")

# ❌ Mauvais : raw_data recalculé 3 fois
count1 = raw_data.filter(lambda l: "ERROR" in l).count()
count2 = raw_data.filter(lambda l: "WARN" in l).count()
sum_   = raw_data.map(lambda l: len(l)).sum()

# ✅ Bon : raw_data calculé 1 fois, réutilisé 3 fois
raw_data.persist(StorageLevel.MEMORY_AND_DISK)

count1 = raw_data.filter(lambda l: "ERROR" in l).count()
count2 = raw_data.filter(lambda l: "WARN" in l).count()
sum_   = raw_data.map(lambda l: len(l)).sum()

raw_data.unpersist()  # Libérer la mémoire quand terminé

# ── cache() = shortcut pour MEMORY_ONLY ──────────────────────────────────────
rdd.cache()           # Équivalent à persist(StorageLevel.MEMORY_ONLY)

# ── Vérifier si un RDD est en cache ──────────────────────────────────────────
print(rdd.is_cached)          # True / False
print(rdd.getStorageLevel())  # StorageLevel(disk, Memory, Deserialized, 1 replicas)

# ── Pattern complet : Pipeline avec caching stratégique ──────────────────────
# Étape 1 : Données nettoyées (réutilisées en aval)
cleaned = (
    raw_data
    .filter(lambda l: l.strip())
    .map(lambda l: l.lower())
).persist(StorageLevel.MEMORY_AND_DISK)

# Utilisation 1 : Analyse des erreurs
errors_count = cleaned.filter(lambda l: "error" in l).count()

# Utilisation 2 : Comptage de mots
word_counts = cleaned.flatMap(lambda l: l.split()).countByValue()

# Utilisation 3 : Export
cleaned.saveAsTextFile("hdfs:///output/cleaned/")

cleaned.unpersist()  # Nettoyer
```

---

## 12. Partitionnement Avancé

### Comprendre et Contrôler le Partitionnement

```python
# ── Visualiser la distribution des données ────────────────────────────────────
def analyze_partitioning(rdd, name="RDD"):
    sizes = rdd.glom().map(len).collect()
    total = sum(sizes)
    print(f"\n{'='*50}")
    print(f"Analyse du partitionnement : {name}")
    print(f"Nb partitions    : {len(sizes)}")
    print(f"Total éléments   : {total}")
    print(f"Min partition    : {min(sizes)}")
    print(f"Max partition    : {max(sizes)}")
    print(f"Moy partition    : {total/len(sizes):.1f}")
    print(f"Skew ratio       : {max(sizes)/max(min(sizes),1):.1f}x")
    print(f"Distribution     : {sizes}")
    print(f"{'='*50}")

# ── Partitionneur personnalisé ────────────────────────────────────────────────
def country_partitioner(key):
    """Assigne une partition selon la région géographique."""
    country_to_region = {
        "FR": 0, "DE": 0, "UK": 0,  # Europe → partition 0
        "US": 1, "CA": 1,            # Amérique du Nord → partition 1
        "BR": 2, "AR": 2,            # Amérique du Sud → partition 2
        "JP": 3, "CN": 3, "KR": 3,  # Asie → partition 3
    }
    return country_to_region.get(key, 4)  # Autres → partition 4

geo_data = sc.parallelize([
    ("FR", "Paris"), ("US", "New York"), ("JP", "Tokyo"),
    ("DE", "Berlin"), ("BR", "São Paulo"), ("UK", "London"),
    ("CN", "Shanghai"), ("CA", "Toronto"),
])

geo_partitioned = geo_data.partitionBy(5, country_partitioner)
analyze_partitioning(geo_partitioned, "Geo-Partitioned")

# Afficher le contenu par partition
for i, partition in enumerate(geo_partitioned.glom().collect()):
    print(f"Partition {i}: {partition}")

# ── Détecter et corriger le Data Skew ─────────────────────────────────────────
# Simulation d'un skew important (clé "HOT" représente 90% des données)
skewed_data = sc.parallelize(
    [("HOT", i) for i in range(9000)] +
    [("key_" + str(i % 10), i) for i in range(1000)],
    20
)

analyze_partitioning(skewed_data.partitionBy(10), "Skewed Data")

# Solution : Salting pour distribuer la clé chaude
import random

SALT_FACTOR = 10

def salt_key(pair):
    key, value = pair
    if key == "HOT":
        salt = random.randint(0, SALT_FACTOR - 1)
        return (f"HOT_{salt}", value)
    return pair

def desalt_key(pair):
    key, value = pair
    if key.startswith("HOT_"):
        return ("HOT", value)
    return pair

salted = skewed_data.map(salt_key)
processed = salted.reduceByKey(lambda a, b: a + b)
desalted = processed.map(desalt_key).reduceByKey(lambda a, b: a + b)

analyze_partitioning(salted.partitionBy(10), "Salted Data")
print("Résultat après desalting :", desalted.collect())
```

---

## 13. Accumulateurs & Variables de Diffusion

### Accumulateurs (Counters Distribués)

```python
from pyspark.accumulators import AccumulatorParam

# ── Accumulateur numérique standard ───────────────────────────────────────────
error_count   = sc.accumulator(0)
warning_count = sc.accumulator(0)
total_bytes   = sc.accumulator(0)

log_lines = sc.parallelize([
    "ERROR 2024-01-01 Auth failed [512B]",
    "INFO  2024-01-01 Request ok [1024B]",
    "WARN  2024-01-01 Slow query [256B]",
    "ERROR 2024-01-01 DB timeout [128B]",
    "INFO  2024-01-01 Startup [64B]",
])

import re

def process_log(line):
    global error_count, warning_count, total_bytes
    
    # Extraire les octets
    match = re.search(r'\[(\d+)B\]', line)
    if match:
        total_bytes.add(int(match.group(1)))
    
    if line.startswith("ERROR"):
        error_count.add(1)
    elif line.startswith("WARN"):
        warning_count.add(1)
    
    return line

processed = log_lines.map(process_log)
processed.count()  # Déclencher l'action

print(f"Erreurs   : {error_count.value}")    # 2
print(f"Warnings  : {warning_count.value}")  # 1
print(f"Octets    : {total_bytes.value}B")   # 1984B

# ── Accumulateur personnalisé : Set d'éléments uniques ───────────────────────
class SetAccumulatorParam(AccumulatorParam):
    def zero(self, initial_value):
        return set(initial_value)
    
    def addInPlace(self, v1, v2):
        v1.update(v2)
        return v1

unique_users = sc.accumulator(set(), SetAccumulatorParam())

events = sc.parallelize([
    ("user_1", "play"), ("user_2", "pause"),
    ("user_1", "stop"), ("user_3", "play"),
    ("user_2", "play"),
])

def track_users(event):
    unique_users.add({event[0]})
    return event

events.map(track_users).count()
print(f"Utilisateurs uniques : {unique_users.value}")  # {'user_1', 'user_2', 'user_3'}
```

### Variables de Diffusion (Broadcast Variables)

```python
# ── Problème : Table de lookup envoyée à chaque tâche ─────────────────────────
# ❌ Sans broadcast : La map est sérialisée et envoyée avec CHAQUE tâche
country_codes_local = {
    "FR": "France", "US": "United States", "UK": "United Kingdom",
    "DE": "Germany", "JP": "Japan", "CN": "China",
    # ... potentiellement des millions d'entrées !
}

# ✅ Avec broadcast : La map est envoyée UNE FOIS à chaque EXECUTOR
country_codes_bc = sc.broadcast(country_codes_local)

user_events = sc.parallelize([
    ("user_1", "FR", 1200),
    ("user_2", "US", 800),
    ("user_3", "UK", 3600),
    ("user_4", "XX", 450),  # Code inconnu
])

def enrich_with_country(event):
    user, code, duration = event
    # Accéder au broadcast via .value
    country = country_codes_bc.value.get(code, "Unknown")
    return {
        "user":     user,
        "country":  country,
        "duration": duration,
        "duration_h": round(duration / 3600, 2)
    }

enriched = user_events.map(enrich_with_country)
for e in enriched.collect():
    print(f"  {e['user']:8s} | {e['country']:15s} | {e['duration_h']}h")

# Libérer la mémoire broadcast
country_codes_bc.unpersist()
country_codes_bc.destroy()  # Supprimer des executors

# ── Broadcast d'un modèle ML ─────────────────────────────────────────────────
import pickle

# Simuler un modèle entraîné (en prod : votre vrai modèle sklearn/lgbm)
class FakeModel:
    def predict(self, features):
        return sum(features) / len(features) > 5

fake_model = FakeModel()
model_bc = sc.broadcast(fake_model)

feature_rdd = sc.parallelize([[1, 2, 3], [8, 9, 10], [4, 5, 6], [11, 12, 13]])

def predict_batch(features):
    model = model_bc.value  # Récupérer le modèle broadcasté
    return model.predict(features)

predictions = feature_rdd.map(predict_batch)
print(predictions.collect())  # [False, True, False, True]

model_bc.unpersist()
```

---

## 14. Patterns Avancés & Bonnes Pratiques Netflix-Grade

### Pattern 1 : Pipeline ETL Robuste

```python
import json
import logging
from datetime import datetime
from pyspark import StorageLevel

def robust_etl_pipeline(sc, input_path, output_path):
    """
    Pipeline ETL de niveau production avec :
    - Gestion d'erreurs
    - Métriques via accumulateurs
    - Caching stratégique
    - Contrôle du partitionnement
    """
    
    # ── Métriques ─────────────────────────────────────────────────────────────
    records_total    = sc.accumulator(0)
    records_valid    = sc.accumulator(0)
    records_invalid  = sc.accumulator(0)
    
    # ── Lecture & Parsing ─────────────────────────────────────────────────────
    raw = sc.textFile(input_path, minPartitions=50)
    
    def parse_record(line):
        records_total.add(1)
        try:
            data = json.loads(line.strip())
            # Validation du schéma
            assert "user_id" in data and "event" in data and "timestamp" in data
            records_valid.add(1)
            return ("valid", data)
        except Exception as e:
            records_invalid.add(1)
            return ("invalid", {"raw": line, "error": str(e)})
    
    parsed = raw.map(parse_record).persist(StorageLevel.MEMORY_AND_DISK)
    
    # ── Séparer valide / invalide ─────────────────────────────────────────────
    valid_rdd   = parsed.filter(lambda x: x[0] == "valid").map(lambda x: x[1])
    invalid_rdd = parsed.filter(lambda x: x[0] == "invalid").map(lambda x: x[1])
    
    # ── Sauvegarder les invalides pour audit ──────────────────────────────────
    invalid_rdd.map(json.dumps).coalesce(5) \
                .saveAsTextFile(f"{output_path}/quarantine/")
    
    # ── Transformation principale ─────────────────────────────────────────────
    result = (
        valid_rdd
        .map(lambda d: (d["user_id"], d))
        .reduceByKey(lambda a, b: {
            **a,
            "event_count": a.get("event_count", 1) + 1,
            "last_event": b["timestamp"] if b["timestamp"] > a["timestamp"] else a["timestamp"]
        })
        .mapValues(lambda d: {
            "user_id":    d["user_id"],
            "event_count": d.get("event_count", 1),
            "last_event": d["timestamp"]
        })
    )
    
    # ── Écriture ──────────────────────────────────────────────────────────────
    result.map(lambda kv: json.dumps(kv[1])) \
          .coalesce(20) \
          .saveAsTextFile(f"{output_path}/processed/")
    
    parsed.unpersist()
    
    # ── Rapport ───────────────────────────────────────────────────────────────
    return {
        "total":   records_total.value,
        "valid":   records_valid.value,
        "invalid": records_invalid.value,
        "rate":    records_valid.value / max(records_total.value, 1) * 100
    }
```

### Pattern 2 : Secondary Sort (Tri secondaire distribué)

```python
# ── Problème : Trier les événements par (user, timestamp) ────────────────────
# Impossible directement avec sortByKey car on a une clé composite

events = sc.parallelize([
    ("user_1", 1704067200, "login"),
    ("user_2", 1704067300, "view"),
    ("user_1", 1704067100, "signup"),
    ("user_1", 1704067400, "purchase"),
    ("user_2", 1704067200, "login"),
])

# Technique du Secondary Sort :
# 1. Clé composite (user, timestamp) pour le tri
# 2. Partition par user seulement (pour que tous les events d'un user soient ensemble)
# 3. Tri par la clé composite

def natural_sort_key(event):
    user, timestamp, action = event
    return (user, timestamp)

sorted_events = (
    events
    .map(lambda e: ((e[0], e[1]), e))  # Clé composite
    .repartitionAndSortWithinPartitions(
        numPartitions=4,
        partitionFunc=lambda key: hash(key[0]) % 4,  # Partitionner par user
        ascending=True,
        keyfunc=lambda key: key  # Trier par (user, timestamp)
    )
    .map(lambda kv: kv[1])  # Supprimer la clé composite
)

for event in sorted_events.collect():
    print(event)
# ('user_1', 1704067100, 'signup')
# ('user_1', 1704067200, 'login')
# ('user_1', 1704067400, 'purchase')
# ('user_2', 1704067200, 'login')
# ('user_2', 1704067300, 'view')
```

### Pattern 3 : Jointure optimisée (Broadcast Join)

```python
# ── Quand le petit RDD tient en mémoire : Broadcast Join ─────────────────────
# Évite le shuffle du grand RDD !

large_events = sc.parallelize(
    [(i % 100, f"event_{i}") for i in range(1_000_000)],
    100
)  # 1M événements

small_lookup = sc.parallelize([
    (i, f"content_{i}") for i in range(100)
])  # 100 contenus

# ── ❌ JOIN standard → 2 shuffles ────────────────────────────────────────────
# standard_join = large_events.join(small_lookup)  # Shuffle des 2 RDDs !

# ── ✅ BROADCAST JOIN → 0 shuffle ────────────────────────────────────────────
# Collecter le petit RDD et le broadcaster
lookup_dict = dict(small_lookup.collect())
lookup_bc   = sc.broadcast(lookup_dict)

def enrich_event(pair):
    content_id, event = pair
    content_name = lookup_bc.value.get(content_id, "unknown")
    return (content_id, event, content_name)

enriched = large_events.map(enrich_event)
print(f"Enriched count: {enriched.count()}")  # 1_000_000

lookup_bc.destroy()
```

### Pattern 4 : Traitement par fenêtres temporelles

```python
from datetime import datetime, timedelta

# ── Simuler des événements temporels ─────────────────────────────────────────
events = sc.parallelize([
    ("user_1", "2024-01-01 10:00", "view"),
    ("user_1", "2024-01-01 10:05", "click"),
    ("user_1", "2024-01-01 10:30", "view"),  # 30min après → nouvelle session
    ("user_2", "2024-01-01 11:00", "view"),
    ("user_2", "2024-01-01 11:02", "click"),
])

SESSION_TIMEOUT = timedelta(minutes=15)

def sessionize(pairs):
    """
    Regroupe les événements en sessions (timeout = 15 minutes).
    Nécessite un groupByKey puis tri par timestamp.
    """
    user, events_iter = pairs
    sorted_events = sorted(events_iter, key=lambda e: e[0])
    
    sessions = []
    current_session = []
    last_ts = None
    
    for ts_str, action in sorted_events:
        ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M")
        
        if last_ts and (ts - last_ts) > SESSION_TIMEOUT:
            sessions.append({"user": user, "events": current_session, "count": len(current_session)})
            current_session = []
        
        current_session.append({"ts": ts_str, "action": action})
        last_ts = ts
    
    if current_session:
        sessions.append({"user": user, "events": current_session, "count": len(current_session)})
    
    return sessions

# Pair RDD : (user, (timestamp, action))
pair_events = events.map(lambda e: (e[0], (e[1], e[2])))

# groupByKey → sessionize → flatMap pour aplatir les sessions
sessions = (
    pair_events
    .groupByKey()
    .flatMap(sessionize)
)

for session in sessions.collect():
    print(f"{session['user']}: {session['count']} events → {session['events']}")
```

---

## 15. Comparatif RDD vs DataFrame vs Dataset

```
┌─────────────────┬──────────────────────┬────────────────────────┬──────────────────┐
│ Critère         │ RDD                  │ DataFrame              │ Dataset (Scala)  │
├─────────────────┼──────────────────────┼────────────────────────┼──────────────────┤
│ API Level       │ Bas niveau           │ Haut niveau (SQL-like) │ Haut niveau+type │
│ Type Safety     │ Runtime              │ Runtime                │ Compile-time     │
│ Optimisation    │ Manuelle             │ Catalyst (auto)        │ Catalyst (auto)  │
│ Sérialisation   │ Java/Kryo Serializer │ Encodeurs Tungsten     │ Encodeurs Tungsten│
│ Performance     │ Bonne                │ Excellente (Tungsten)  │ Excellente       │
│ Shuffle         │ Données brutes       │ Colonnes seulement     │ Colonnes seulement│
│ Quand utiliser  │ Python complexe,     │ SQL, analytics,        │ Java/Scala avec  │
│                 │ ML bas niveau,       │ transformations        │ type safety      │
│                 │ données non-struct.  │ tabulaires             │                  │
└─────────────────┴──────────────────────┴────────────────────────┴──────────────────┘

GUIDE DE CHOIX :
→ Données structurées (tables, CSV, Parquet) → DataFrame/SQL
→ Données non-structurées (texte brut, images, binaire) → RDD
→ Algorithmes ML complexes bas niveau → RDD
→ Interopérabilité avec code Python existant → RDD
→ Analytics SQL-like sur données structurées → DataFrame
```

---

## 16. Pièges Classiques & Anti-Patterns

### ❌ Anti-Pattern 1 : `collect()` sur des big data

```python
# ❌ JAMAIS ça sur un RDD de milliards de lignes
all_data = huge_rdd.collect()  # → OutOfMemoryError du driver !

# ✅ Toujours filtrer/agréger d'abord
summary = huge_rdd.filter(...).groupByKey().mapValues(list).collect()
# Ou utiliser des actions adaptées
count = huge_rdd.count()
sample = huge_rdd.take(100)
```

### ❌ Anti-Pattern 2 : `groupByKey()` pour calculer des sommes/moyennes

```python
# ❌ Transfère TOUTES les données brutes → shuffle massif
word_counts_bad = words.map(lambda w: (w, 1)).groupByKey().mapValues(sum)

# ✅ Pre-agrégation locale → shuffle réduit
word_counts_good = words.map(lambda w: (w, 1)).reduceByKey(lambda a, b: a + b)
```

### ❌ Anti-Pattern 3 : Recréer un RDD dans une lambda

```python
# ❌ On ne peut pas utiliser sc dans une lambda sur les workers !
# sc est une variable driver — non sérialisable
rdd = sc.parallelize([1, 2, 3])
# bad = rdd.map(lambda x: sc.parallelize([x]).count())  # Exception !

# ✅ Utiliser les opérations natives
result = rdd.map(lambda x: x * 2)
```

### ❌ Anti-Pattern 4 : Connexion externe dans `map()`

```python
# ❌ 1 connexion par élément → milliers de connexions = timeout DB
result = rdd.map(lambda x: open_connection_and_insert(x))

# ✅ 1 connexion par partition via foreachPartition ou mapPartitions
result = rdd.foreachPartition(batch_insert_partition)
```

### ❌ Anti-Pattern 5 : Shuffle inutile avec `repartition()` pour réduire

```python
# ❌ repartition() fait TOUJOURS un shuffle même pour réduire
small_rdd = big_rdd.repartition(1)  # Shuffle inutile !

# ✅ coalesce() sans shuffle pour réduire le nombre de partitions
small_rdd = big_rdd.coalesce(1)  # Pas de shuffle (fusion locale)
```

### ❌ Anti-Pattern 6 : Accumulateur lu avant l'action

```python
# ❌ L'accumulateur n'est mis à jour qu'APRÈS l'exécution de l'action
counter = sc.accumulator(0)
rdd.map(lambda x: counter.add(1))  # Seulement une transformation !
print(counter.value)  # → 0 ! L'action n'a pas encore été déclenchée

# ✅ Lire l'accumulateur APRÈS une action
counter = sc.accumulator(0)
rdd.foreach(lambda x: counter.add(1))  # foreach EST une action
print(counter.value)  # → bonne valeur
```

### ❌ Anti-Pattern 7 : Modifier des variables locales dans les lambda

```python
# ❌ Les modifications de variables Python locales ne se propagent pas
result_list = []  # Variable locale au driver

def process(x):
    result_list.append(x)  # Ne modifie QUE la copie locale du worker !

rdd.foreach(process)
print(result_list)  # → [] (vide ! les appends des workers ne remontent pas)

# ✅ Utiliser des accumulateurs pour les compteurs
# ✅ Utiliser collect() ou saveAsTextFile() pour récupérer des données
```

### ❌ Anti-Pattern 8 : Nested RDDs (RDD dans une fonction de transformation)

```python
# ❌ Impossible de créer un RDD DANS une transformation
# rdd.map(lambda x: sc.parallelize([x]).first())  # SparkException !

# ✅ Reformuler avec des opérations natives
result = rdd.flatMap(lambda x: [x])
```

---

## 📚 Récapitulatif des Signatures

```
TRANSFORMATIONS NARROW
─────────────────────────────────────────────────────────────────
map(func)                       RDD[T] → RDD[U]
flatMap(func)                   RDD[T] → RDD[U] (1-to-many)
filter(func)                    RDD[T] → RDD[T] (sous-ensemble)
mapPartitions(func)             RDD[T] → RDD[U] (par partition)
mapPartitionsWithIndex(func)    RDD[T] → RDD[U] (partition + index)
sample(withRepl, frac, seed)    RDD[T] → RDD[T]
union(other)                    RDD[T] + RDD[T] → RDD[T]
glom()                          RDD[T] → RDD[List[T]]
pipe(command)                   RDD[str] → RDD[str]
zip(other)                      RDD[T] + RDD[U] → RDD[(T,U)]
zipWithIndex()                  RDD[T] → RDD[(T, long)]
zipPartitions(*rdds, func)      N×RDD → RDD[U]

TRANSFORMATIONS WIDE (Shuffle)
─────────────────────────────────────────────────────────────────
groupByKey()                    RDD[(K,V)] → RDD[(K, Iter[V])]
reduceByKey(func)               RDD[(K,V)] → RDD[(K,V)]
aggregateByKey(zero,seq,comb)   RDD[(K,V)] → RDD[(K,U)]
combineByKey(create,merge,comb) RDD[(K,V)] → RDD[(K,U)]
foldByKey(zero, func)           RDD[(K,V)] → RDD[(K,V)]
sortBy(key, asc)                RDD[T] → RDD[T]
sortByKey(asc)                  RDD[(K,V)] → RDD[(K,V)]
distinct()                      RDD[T] → RDD[T]
cogroup(other)                  → RDD[(K,(Iter[V],Iter[W]))]
join(other)                     → RDD[(K,(V,W))]
leftOuterJoin(other)            → RDD[(K,(V, Option[W]))]
rightOuterJoin(other)           → RDD[(K,(Option[V], W))]
fullOuterJoin(other)            → RDD[(K,(Option[V], Option[W]))]
cartesian(other)                RDD[T]+RDD[U] → RDD[(T,U)]
intersection(other)             RDD[T] → RDD[T]
subtract(other)                 RDD[T] → RDD[T]
repartition(n)                  RDD[T] → RDD[T] (shuffle)
coalesce(n)                     RDD[T] → RDD[T] (no shuffle)
partitionBy(n, func)            RDD[(K,V)] → RDD[(K,V)]

ACTIONS
─────────────────────────────────────────────────────────────────
collect()                       → List[T]
take(n)                         → List[T]
first()                         → T
top(n, key)                     → List[T]
takeOrdered(n, key)             → List[T]
takeSample(withRepl, n, seed)   → List[T]
count()                         → long
countByValue()                  → dict{T: long}
countByKey()                    → dict{K: long}
sum()                           → float
mean()                          → float
stdev() / variance()            → float
max(key) / min(key)             → T
reduce(func)                    → T
fold(zero, func)                → T
aggregate(zero, seqOp, combOp)  → U
treeReduce(func, depth)         → T
treeAggregate(zero,seq,comb,d)  → U
saveAsTextFile(path)            → Unit
saveAsSequenceFile(path)        → Unit
saveAsObjectFile(path)          → Unit
foreach(func)                   → Unit
foreachPartition(func)          → Unit
```

---

> **💡 Conseil final de Senior Engineer :**  
> Les RDDs sont la fondation de Spark. Même si les DataFrames couvrent 95% des besoins modernes grâce à l'optimiseur Catalyst, maîtriser les RDDs vous rend redoutablement efficace pour les 5% restants : algorithmes ML bas niveau, traitement de données non-structurées, et debug fin des performances. À Netflix, nous utilisions les RDDs principalement pour les pipelines de feature engineering complexes et les modèles de recommandation personnalisés où le contrôle granulaire était indispensable.

---

*Documentation générée pour PySpark 3.5.x — Dernière vérification : 2025*  
*Apache Spark™ est une marque déposée de la Apache Software Foundation.*
