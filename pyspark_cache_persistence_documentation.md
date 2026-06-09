# 💾 Documentation Pédagogique Complète — Mise en Cache et Persistance PySpark
> **Auteur pédagogique :** Data Engineer Senior | 15+ ans d'expérience Big Data  
> **Version Spark ciblée :** Apache Spark 3.4 / 3.5 (PySpark)  
> **Prérequis :** Bases solides sur les DataFrames et les RDDs PySpark  
> **Objectif :** Comprendre, maîtriser et optimiser la persistance des données en mémoire et sur disque

---

> 💬 **Mot de l'auteur**  
> La mise en cache est l'une des fonctionnalités les plus **puissantes** et les plus **mal utilisées** de PySpark.  
> Mal utilisée, elle consomme de la RAM inutilement, provoque des `OutOfMemoryError` en production, et parfois ralentit au lieu d'accélérer.  
> Bien utilisée, elle peut diviser par 5, 10, voire 50 le temps d'exécution d'un pipeline.  
> La différence entre les deux ? Comprendre **ce qui se passe vraiment** sous le capot.  
> C'est exactement ce que ce guide va t'apporter.

---

## 📑 Table des Matières

1. [Le Problème que la Cache Résout — Le Modèle Lazy de Spark](#1-le-problème-que-la-cache-résout--le-modèle-lazy-de-spark)
2. [Les Deux Interfaces de Cache — cache() et persist()](#2-les-deux-interfaces-de-cache--cache-et-persist)
   - 2.1 [cache() — Le raccourci](#21-cache--le-raccourci)
   - 2.2 [persist() — Le contrôle total](#22-persist--le-contrôle-total)
3. [Les Niveaux de Stockage — StorageLevel](#3-les-niveaux-de-stockage--storagelevel)
   - 3.1 [Anatomie d'un StorageLevel](#31-anatomie-dun-storagelevel)
   - 3.2 [Les niveaux standards](#32-les-niveaux-standards)
   - 3.3 [Comparatif et guide de choix](#33-comparatif-et-guide-de-choix)
4. [Matérialiser le Cache — Pourquoi count() est indispensable](#4-matérialiser-le-cache--pourquoi-count-est-indispensable)
5. [Libérer le Cache — unpersist()](#5-libérer-le-cache--unpersist)
6. [Cache sur les DataFrames](#6-cache-sur-les-dataframes)
   - 6.1 [Comportement et cycle de vie](#61-comportement-et-cycle-de-vie)
   - 6.2 [Cache et transformations chaînées](#62-cache-et-transformations-chaînées)
   - 6.3 [Vérifier si un DataFrame est en cache](#63-vérifier-si-un-dataframe-est-en-cache)
7. [Cache sur les RDDs](#7-cache-sur-les-rdds)
   - 7.1 [Différences avec le cache DataFrame](#71-différences-avec-le-cache-dataframe)
   - 7.2 [Cache et checkpointing RDD](#72-cache-et-checkpointing-rdd)
8. [Checkpointing — Quand le Cache ne Suffit Plus](#8-checkpointing--quand-le-cache-ne-suffit-plus)
   - 8.1 [Checkpoint fiable (HDFS/S3)](#81-checkpoint-fiable-hdfss3)
   - 8.2 [Local Checkpoint — checkpoint en mémoire/disque local](#82-local-checkpoint--checkpoint-en-mémoiredisque-local)
   - 8.3 [Cache vs Checkpoint — la différence fondamentale](#83-cache-vs-checkpoint--la-différence-fondamentale)
9. [Où va la Cache en Mémoire — Le Unified Memory Model](#9-où-va-la-cache-en-mémoire--le-unified-memory-model)
   - 9.1 [Régions mémoire d'un Executor](#91-régions-mémoire-dun-executor)
   - 9.2 [L'éviction du cache — LRU](#92-léviction-du-cache--lru)
   - 9.3 [Sérialisation et format Tungsten](#93-sérialisation-et-format-tungsten)
10. [Surveiller le Cache — Spark UI](#10-surveiller-le-cache--spark-ui)
    - 10.1 [L'onglet Storage](#101-longlet-storage)
    - 10.2 [Interpréter les métriques de cache](#102-interpréter-les-métriques-de-cache)
    - 10.3 [Surveiller programmatiquement](#103-surveiller-programmatiquement)
11. [Anti-Patterns — Ce qu'il ne faut pas faire](#11-anti-patterns--ce-quil-ne-faut-pas-faire)
12. [Patterns Avancés et Stratégies de Production](#12-patterns-avancés-et-stratégies-de-production)
    - 12.1 [Le pattern Cache-Action-Unpersist](#121-le-pattern-cache-action-unpersist)
    - 12.2 [Cache sélectif dans un pipeline multi-branches](#122-cache-sélectif-dans-un-pipeline-multi-branches)
    - 12.3 [Cache et itérations ML](#123-cache-et-itérations-ml)
    - 12.4 [Cache et Structured Streaming](#124-cache-et-structured-streaming)
    - 12.5 [Gérer plusieurs DataFrames en cache simultanément](#125-gérer-plusieurs-dataframes-en-cache-simultanément)
13. [Configuration Avancée de la Mémoire](#13-configuration-avancée-de-la-mémoire)
14. [Récapitulatif et Guide de Décision](#14-récapitulatif-et-guide-de-décision)

---

## 1. Le Problème que la Cache Résout — Le Modèle Lazy de Spark

Avant de parler de cache, il faut comprendre **pourquoi** on en a besoin. Tout commence avec le modèle d'exécution de Spark.

### Spark est paresseux (Lazy Evaluation)

Spark ne calcule rien au moment où vous écrivez vos transformations. Il construit un **graphe logique** (le DAG — Directed Acyclic Graph) et n'exécute les calculs que lors d'une **action** (`count()`, `show()`, `collect()`, `write()`, etc.).

```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("CacheDemo").getOrCreate()

df = spark.read.parquet("/data/transactions/")    # ← rien ne se passe

df_clean = df.filter(F.col("montant") > 0) \
             .withColumn("total", F.col("montant") * F.col("quantite"))
# ← toujours rien. Spark enregistre juste le plan.
```

```python
# C'est ici que tout se calcule
df_clean.count()   # ← ACTION : Spark lit le fichier, filtre, calcule
```

### Le problème du recalcul

Sans cache, **chaque action** sur un DataFrame repart de zéro et rejoue toute la chaîne de transformations.

```python
# Spark rejoue TOUT depuis le début pour chaque action
nb_lignes   = df_clean.count()           # lecture + filtre + calcul → 1ère fois
montant_moy = df_clean.agg(F.mean("total")).collect()  # lecture + filtre + calcul → 2ème fois
df_clean.write.parquet("/output/")       # lecture + filtre + calcul → 3ème fois
```

```
Lecture disque ──► Filtre ──► Calcul ──► count()
Lecture disque ──► Filtre ──► Calcul ──► agg()
Lecture disque ──► Filtre ──► Calcul ──► write()
```

> 🔥 **En production**, si cette transformation prend 10 minutes et que vous l'appelez 5 fois dans votre pipeline, vous attendez **50 minutes** au lieu de **10 minutes + quelques secondes**. La cache est la solution à ce gaspillage.

### La solution : interrompre le recalcul

```python
df_clean.cache()       # ← demande à Spark de mémoriser le résultat

# Maintenant, une seule lecture disque, puis tout vient de la mémoire
nb_lignes   = df_clean.count()
montant_moy = df_clean.agg(F.mean("total")).collect()
df_clean.write.parquet("/output/")

df_clean.unpersist()   # ← libérer la mémoire
```

```
Lecture disque ──► Filtre ──► Calcul ──► CACHE ──► count()
                                                 └──► agg()
                                                 └──► write()
```

---

## 2. Les Deux Interfaces de Cache — cache() et persist()

PySpark offre deux façons de mettre en cache : `cache()` et `persist()`. L'une est un raccourci de l'autre.

### 2.1 cache() — Le raccourci

`cache()` est la version **simple et sans configuration**. Elle utilise toujours le même niveau de stockage par défaut.

**Sur un DataFrame :**

```python
df_cached = df_clean.cache()
```

> 💡 **`cache()` retourne le DataFrame lui-même.** Vous pouvez chaîner directement ou réassigner. Les deux formes sont équivalentes :

```python
# Forme 1 : modification en place (référence au même objet)
df_clean.cache()

# Forme 2 : chaînage (plus idiomatique en PySpark)
df_cached = df_clean.cache()
```

**Niveau de stockage par défaut selon le contexte :**

| Objet | Niveau par défaut de cache() |
|-------|------------------------------|
| DataFrame (Spark 2.0+) | `MEMORY_AND_DISK` (avec format columnar Tungsten) |
| RDD | `MEMORY_ONLY` |

---

### 2.2 persist() — Le contrôle total

`persist()` accepte un **`StorageLevel`** explicite, vous donnant le contrôle complet sur où et comment les données sont stockées.

**Forme minimale — sans argument (identique à cache())**

```python
df_clean.persist()
```

**Avec un niveau de stockage explicite**

```python
from pyspark import StorageLevel

df_clean.persist(StorageLevel.MEMORY_AND_DISK)
```

```python
# Niveau personnalisé — usage avancé (voir section 3)
df_clean.persist(StorageLevel.DISK_ONLY)
```

> 💡 **Règle pratique :** Utilisez `cache()` pour le développement rapide. Utilisez `persist()` avec un `StorageLevel` explicite dès que vous avez des contraintes de mémoire ou que vous êtes en production.

---

## 3. Les Niveaux de Stockage — StorageLevel

`StorageLevel` est le **cœur** de la persistance Spark. Il définit précisément où et comment les données seront stockées.

### 3.1 Anatomie d'un StorageLevel

Un `StorageLevel` est défini par **5 paramètres** :

```python
StorageLevel(
    useDisk,        # bool : autoriser le stockage sur disque ?
    useMemory,      # bool : autoriser le stockage en mémoire RAM ?
    useOffHeap,     # bool : utiliser la mémoire hors JVM (off-heap) ?
    deserialized,   # bool : stocker en format déserializé (objets Java) ?
    replication     # int  : nombre de copies sur des nœuds différents
)
```

> 🧠 **Vocabulaire important :**
> - **Serialized (sérialisé)** : les données sont compactées en bytes — moins de RAM, plus de CPU pour désérialiser
> - **Deserialized (déserializé)** : les données sont stockées comme objets Java — plus de RAM, accès plus rapide
> - **Off-heap** : mémoire gérée hors de la JVM, évite la pression du Garbage Collector

---

### 3.2 Les niveaux standards

PySpark expose des constantes prédéfinies dans `pyspark.StorageLevel`. Voici tous les niveaux, du plus simple au plus complexe.

#### MEMORY_ONLY — Mémoire pure, déserializé

```python
from pyspark import StorageLevel

df.persist(StorageLevel.MEMORY_ONLY)
```

- ✅ Accès le plus rapide (objets Java en RAM, pas de désérialisation)
- ❌ Si la RAM est pleine, les partitions non stockées sont **recalculées** à la demande (pas de spill sur disque)
- 📌 Idéal pour les **petits datasets** qui tiennent facilement en RAM

---

#### MEMORY_ONLY_SER — Mémoire pure, sérialisé

```python
df.persist(StorageLevel.MEMORY_ONLY_SER)
```

- ✅ Occupe 2 à 5x moins de RAM que `MEMORY_ONLY` (données compressées)
- ❌ CPU supplémentaire à chaque lecture (désérialisation)
- ❌ Même comportement que `MEMORY_ONLY` si RAM pleine (recalcul)
- 📌 Bon compromis pour des **datasets moyens** avec de l'espace RAM limité

---

#### MEMORY_AND_DISK — Mémoire avec déversement sur disque ⭐

```python
df.persist(StorageLevel.MEMORY_AND_DISK)
```

- ✅ Les partitions qui ne tiennent pas en RAM sont écrites sur disque local
- ✅ **Jamais de recalcul** — toutes les partitions sont toujours disponibles
- ❌ Accès disque plus lent que RAM
- 📌 **Le niveau le plus sûr et recommandé par défaut** pour les datasets de taille inconnue

---

#### MEMORY_AND_DISK_SER — Mémoire + disque, sérialisé

```python
df.persist(StorageLevel.MEMORY_AND_DISK_SER)
```

- ✅ Même sécurité que `MEMORY_AND_DISK` avec moins de RAM utilisée
- ❌ Overhead CPU à chaque lecture
- 📌 Idéal pour les **gros datasets** où chaque mégaoctet de RAM compte

---

#### DISK_ONLY — Disque uniquement

```python
df.persist(StorageLevel.DISK_ONLY)
```

- ✅ N'utilise aucune RAM
- ❌ Beaucoup plus lent que tous les niveaux RAM
- 📌 À utiliser quand vous voulez **éviter le recalcul** sans consommer de RAM, ou pour des données rarement relues

---

#### OFF_HEAP — Mémoire hors JVM

```python
df.persist(StorageLevel.OFF_HEAP)
```

- ✅ Stockage en mémoire native (hors JVM), réduit la pression du Garbage Collector
- ✅ Très utile pour des executors avec de gros heaps (> 16 Go)
- ❌ Nécessite une configuration supplémentaire dans Spark
- 📌 Réservé aux environnements **haute performance** avec tuning fin

```python
# Configuration requise pour activer off-heap
spark = SparkSession.builder \
    .config("spark.memory.offHeap.enabled", "true") \
    .config("spark.memory.offHeap.size", "4g") \
    .getOrCreate()
```

---

#### Niveaux avec réplication — MEMORY_ONLY_2, MEMORY_AND_DISK_2

```python
df.persist(StorageLevel.MEMORY_ONLY_2)
df.persist(StorageLevel.MEMORY_AND_DISK_2)
```

- ✅ Chaque partition est répliquée sur **2 nœuds différents** du cluster
- ✅ Tolérance aux pannes sans recalcul si un executor tombe
- ❌ Double la consommation mémoire
- 📌 Utile en production pour des calculs **longs et coûteux** où une panne d'executor serait catastrophique

---

### 3.3 Comparatif et guide de choix

| Niveau | RAM | CPU (désér.) | Disque | Sécurité | Quand l'utiliser |
|--------|:---:|:------------:|:------:|:--------:|-----------------|
| `MEMORY_ONLY` | ⬆⬆⬆ | ✅ Rapide | ❌ | ⚠️ Recalcul | Petit dataset, RAM abondante |
| `MEMORY_ONLY_SER` | ⬆⬆ | ⚠️ CPU | ❌ | ⚠️ Recalcul | RAM limitée, dataset moyen |
| `MEMORY_AND_DISK` | ⬆⬆⬆ | ✅ Rapide | ⚠️ Spill | ✅ Sûr | **Choix par défaut recommandé** |
| `MEMORY_AND_DISK_SER` | ⬆⬆ | ⚠️ CPU | ⚠️ Spill | ✅ Sûr | Gros dataset, RAM contrainte |
| `DISK_ONLY` | ✅ Nulle | ⚠️ CPU | ⬆⬆⬆ | ✅ Sûr | RAM précieuse, accès rare |
| `OFF_HEAP` | ✅ JVM | ✅ Rapide | ❌ | ⚠️ Recalcul | Tuning avancé, gros heaps |
| `MEMORY_AND_DISK_2` | ⬆⬆⬆ x2 | ✅ Rapide | ⚠️ Spill | ✅✅ Très sûr | Production critique |

---

## 4. Matérialiser le Cache — Pourquoi count() est indispensable

> 🎯 **C'est le piège numéro 1 des débutants avec Spark.**

Appeler `cache()` ou `persist()` **ne déclenche pas immédiatement le calcul et le stockage en mémoire**. Ces méthodes marquent simplement le DataFrame comme "à mettre en cache lors de la prochaine action".

### Le problème

```python
df_clean.cache()   # ← juste un marqueur, rien n'est encore en mémoire

# La première action déclenche le calcul ET remplit le cache
result = df_clean.agg(F.sum("total")).collect()

# La deuxième action utilise le cache → rapide !
count = df_clean.count()
```

Ce comportement est acceptable. Mais imaginez ce scénario :

```python
df_clean.cache()

# On mesure le temps — ce sera lent car c'est la PREMIÈRE action
import time
t0 = time.time()
df_clean.count()
print(f"Première action : {time.time() - t0:.2f}s")   # lent

# Deuxième action — maintenant on profite du cache
t0 = time.time()
df_clean.count()
print(f"Deuxième action : {time.time() - t0:.2f}s")   # rapide
```

### La bonne pratique : forcer la matérialisation immédiatement

```python
df_clean.cache()
df_clean.count()   # ← force le calcul et remplit le cache immédiatement
```

Désormais, **toutes** les actions suivantes bénéficieront du cache dès le début.

### Pourquoi count() et pas show() ?

```python
# count() : force TOUTES les partitions à être calculées et cachées
df_clean.cache()
df_clean.count()   # ← garantit que 100% des partitions sont en cache

# show() : ne lit que les N premières lignes, donc ne remplit le cache
#          que pour les premières partitions !
df_clean.cache()
df_clean.show()    # ← seules ~1-2 partitions seront en cache
```

> ⚠️ Utiliser `show()` pour matérialiser le cache est un anti-pattern : vous pensez avoir tout en cache, mais seule une fraction des données l'est réellement.

---

## 5. Libérer le Cache — unpersist()

La mémoire de cache n'est **pas infinie**. Un DataFrame en cache qui n'est plus nécessaire doit être libéré explicitement — Spark ne le fait pas automatiquement (sauf éviction LRU sous pression mémoire, ce qui est imprévisible).

### Libération synchrone — la forme recommandée

```python
# Libère le cache et attend la confirmation avant de continuer
df_clean.unpersist(blocking=True)
```

```python
# Libération bloquante : Spark attend que toutes les partitions
# soient supprimées du cache avant de rendre la main
df_clean.unpersist(blocking=True)
print("Cache libéré, RAM disponible pour la suite")
```

### Libération asynchrone — la forme par défaut

```python
# Non bloquant : Spark libère en arrière-plan (comportement par défaut)
df_clean.unpersist()
# ou explicitement :
df_clean.unpersist(blocking=False)
```

> 💡 **Quelle forme choisir ?**
> - `blocking=True` : quand vous avez besoin de la mémoire **immédiatement** pour la prochaine opération. Plus sûr en production.
> - `blocking=False` (défaut) : acceptable dans les scripts simples où le timing exact ne compte pas.

### Vérifier l'état après unpersist

```python
df_clean.cache()
df_clean.count()

# Inspecter avant libération
print("En cache ?", df_clean.is_cached)   # True

df_clean.unpersist(blocking=True)

# Inspecter après libération
print("En cache ?", df_clean.is_cached)   # False
```

### Pattern : libération dans un bloc try/finally

En production, il est recommandé de toujours libérer le cache même en cas d'erreur.

```python
df_clean.cache()
df_clean.count()

try:
    resultat_1 = df_clean.agg(F.sum("total")).collect()
    resultat_2 = df_clean.groupBy("categorie").count().collect()
    # ... autres opérations ...
finally:
    # Garantit la libération même si une exception se produit
    df_clean.unpersist(blocking=True)
```

---

## 6. Cache sur les DataFrames

### 6.1 Comportement et cycle de vie

Le cycle de vie complet d'un DataFrame en cache suit toujours ce schéma :

```
1. Transformation  → df_clean = df.filter(...).withColumn(...)
2. Mise en cache   → df_clean.cache()
3. Matérialisation → df_clean.count()           ← remplit le cache
4. Utilisation     → df_clean.show()            ← depuis le cache ✅
                     df_clean.agg(...).show()   ← depuis le cache ✅
                     df_clean.write.parquet(...) ← depuis le cache ✅
5. Libération      → df_clean.unpersist()
```

### 6.2 Cache et transformations chaînées

Un point souvent mal compris : **la cache mémorise l'état du DataFrame au moment où elle est déclarée**, pas les transformations ultérieures.

```python
df_base = df.filter(F.col("montant") > 0)
df_base.cache()
df_base.count()   # cache de df_base rempli

# Ces transformations repartent DU CACHE de df_base
# mais leurs résultats ne sont PAS en cache
df_filtre_a = df_base.filter(F.col("ville") == "Paris")
df_filtre_b = df_base.filter(F.col("ville") == "Lyon")

# Les deux utilisent df_base depuis le cache ✅
# Mais df_filtre_a et df_filtre_b ne sont pas cachés eux-mêmes
df_filtre_a.show()
df_filtre_b.show()
```

```
                       ┌──► filtre_a.show()
Cache de df_base ──────┤
                       └──► filtre_b.show()
```

Si vous avez besoin de réutiliser `df_filtre_a` plusieurs fois, **cachez-le aussi** :

```python
df_filtre_a.cache()
df_filtre_a.count()
```

---

### 6.3 Vérifier si un DataFrame est en cache

#### Via l'attribut `is_cached`

```python
df_clean.cache()

print(df_clean.is_cached)   # True  ← marqué pour le cache
df_clean.count()            # matérialisation

print(df_clean.is_cached)   # True  ← toujours True

df_clean.unpersist()
print(df_clean.is_cached)   # False ← libéré
```

> ⚠️ `is_cached` indique si le DataFrame est **marqué** pour le cache, pas si le cache est **rempli**. Un DataFrame peut être `is_cached=True` mais n'avoir encore aucune partition chargée si aucune action n't a encore été déclenchée.

#### Via le StorageLevel

```python
# Inspecter le niveau de stockage configuré
print(df_clean.storageLevel)
# StorageLevel(False, True, False, True, 1)
# → MEMORY_AND_DISK déserializé, réplication 1

# Si non caché :
# StorageLevel(False, False, False, False, 1)
```

#### Via le catalogue Spark (pour tous les caches actifs)

```python
# Lister tous les DataFrames actuellement en cache dans la session
spark.catalog.listCachedTables()
```

```python
# Pour les tables SQL enregistrées
spark.sql("CACHE TABLE ma_table")
spark.sql("SELECT * FROM ma_table").show()
spark.sql("UNCACHE TABLE ma_table")
```

---

## 7. Cache sur les RDDs

### 7.1 Différences avec le cache DataFrame

Les RDDs ont la même API `cache()` / `persist()` / `unpersist()`, mais avec quelques différences importantes.

```python
# Cache d'un RDD
rdd = sc.textFile("/data/logs/")
rdd_parsed = rdd.map(lambda line: line.split(","))

rdd_parsed.cache()       # niveau par défaut : MEMORY_ONLY (différent des DataFrames !)
rdd_parsed.count()       # matérialisation
```

**Niveau par défaut différent :**

| Objet | Niveau par défaut de cache() |
|-------|------------------------------|
| DataFrame | `MEMORY_AND_DISK` (Tungsten columnar) |
| RDD | `MEMORY_ONLY` (objets Java déserializés) |

**Persist avec StorageLevel sur un RDD :**

```python
from pyspark import StorageLevel

rdd_parsed.persist(StorageLevel.MEMORY_AND_DISK_SER)
rdd_parsed.count()
```

**Vérifier le StorageLevel d'un RDD :**

```python
print(rdd_parsed.getStorageLevel())
# Disk Memory Deserialized 1x Replicated
```

**Libérer :**

```python
rdd_parsed.unpersist()
```

---

### 7.2 Cache et checkpointing RDD

Les RDDs ont une fonctionnalité unique : le **checkpointing**, qui coupe le graphe de lignage (voir section 8). Sur un RDD, il est conseillé de cacher **avant** de checkpointer.

```python
sc.setCheckpointDir("/checkpoints/")

rdd_long = rdd.map(...).filter(...).flatMap(...)   # longue chaîne

# Cacher AVANT de checkpointer
rdd_long.cache()
rdd_long.count()          # matérialise le cache

rdd_long.checkpoint()     # écrit sur disque et coupe le lignage
rdd_long.count()          # checkpoint utilisé si cache évincé

rdd_long.unpersist()
```

> 💡 **Pourquoi cacher avant de checkpointer ?** Lors du checkpoint, Spark déclenche une action pour écrire les données. Sans cache, il recalculerait tout le lignage pour les écrire. Avec le cache, il lit depuis la mémoire — bien plus rapide.

---

## 8. Checkpointing — Quand le Cache ne Suffit Plus

Le cache et le checkpoint sont souvent confondus. Ce sont deux mécanismes **complémentaires**, pas des alternatives.

### Le problème du lignage (lineage) trop long

Chaque transformation Spark ajoute une étape au DAG. Après des centaines d'itérations (ML, streaming), le DAG devient si long que :
- Spark prend des secondes juste à **planifier** le job
- En cas de panne, la **reconstruction** depuis le début est catastrophiquement longue
- L'historique peut provoquer des `StackOverflowError`

```
df0 → df1 → df2 → ... → df100 → df200 → df300 → ... → df999
```

Le checkpoint **coupe** ce lignage et repart d'un état propre sauvegardé sur disque.

---

### 8.1 Checkpoint fiable (HDFS/S3)

```python
# Étape 1 : définir le répertoire de checkpoint (une seule fois)
sc.setCheckpointDir("hdfs:///checkpoints/mon_pipeline/")
# ou sur S3 :
sc.setCheckpointDir("s3://mon-bucket/checkpoints/")
```

```python
# Étape 2 : cacher avant de checkpointer (bonne pratique)
df_iteratif = df.filter(...).withColumn(...)   # après N itérations

df_iteratif.cache()
df_iteratif.count()        # remplit le cache
```

```python
# Étape 3 : déclencher le checkpoint
df_iteratif.checkpoint()   # écrit sur HDFS/S3, coupe le lignage

# Vérifier
print(df_iteratif.isCheckpointed)   # True
print(df_iteratif.getCheckpointFile())  # chemin HDFS/S3
```

```python
# Étape 4 : maintenant le lignage est réinitialisé
# On peut libérer le cache
df_iteratif.unpersist()
```

---

### 8.2 Local Checkpoint — checkpoint en mémoire/disque local

Le **local checkpoint** est plus rapide que le checkpoint HDFS car il écrit sur le disque **local** de chaque executor — mais il n'est **pas tolérant aux pannes** (si un executor tombe, les données sont perdues).

```python
# Local checkpoint : rapide, sans tolérance aux pannes
df_iteratif.localCheckpoint()
```

```python
# Avec paramètre eager (déclenche immédiatement, sans attendre une action)
df_iteratif.localCheckpoint(eager=True)    # calcule et checkpoint immédiatement
df_iteratif.localCheckpoint(eager=False)   # paresseux, comme persist()
```

---

### 8.3 Cache vs Checkpoint — la différence fondamentale

C'est LA distinction que tout Data Engineer doit maîtriser.

| Caractéristique | `cache()` / `persist()` | `checkpoint()` |
|----------------|------------------------|----------------|
| **Stockage** | RAM / disque local | HDFS / S3 / disque local |
| **Lignage (DAG)** | ✅ Conservé | ❌ Coupé (repart de zéro) |
| **Tolérance aux pannes** | ⚠️ Partielle (recalcul depuis lignage) | ✅ Totale (données sur disque fiable) |
| **Vitesse** | ✅ Très rapide | ⚠️ Plus lent (écriture réseau) |
| **Durée de vie** | Session Spark uniquement | Permanent sur disque |
| **Cas d'usage** | Éviter le recalcul dans une session | Casser le lignage, reprises sur erreur |

```
CACHE : mémorise + conserve le chemin de retour (lignage)
        si le cache est évincé → Spark peut tout recalculer

CHECKPOINT : mémorise + efface le chemin de retour
             si perdu → Spark relit depuis le disque, pas depuis le début
```

---

## 9. Où va la Cache en Mémoire — Le Unified Memory Model

Comprendre comment Spark gère la mémoire est essentiel pour éviter les `OutOfMemoryError` et tuner correctement le cache.

### 9.1 Régions mémoire d'un Executor

Chaque executor Spark divise sa mémoire en régions distinctes.

```
┌─────────────────────────────────────────────────────────┐
│                  Mémoire Totale Executor                 │
│                      (ex: 8 Go)                         │
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │          Reserved Memory (300 Mo fixe)            │   │
│  │         Usage interne Spark (non configurable)   │   │
│  └──────────────────────────────────────────────────┘   │
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │          User Memory (~40% du reste)              │   │
│  │   Structures utilisateur, UDFs, metadata         │   │
│  └──────────────────────────────────────────────────┘   │
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │         Unified Memory (~60% du reste)            │   │
│  │                                                  │   │
│  │   ┌─────────────────┬──────────────────────┐    │   │
│  │   │  Storage Memory │  Execution Memory    │    │   │
│  │   │  (cache ici !)  │  (shuffles, joins,   │    │   │
│  │   │                 │   sorts, aggs)       │    │   │
│  │   └─────────────────┴──────────────────────┘    │   │
│  │    ← frontière dynamique (sparkmemory.fraction) →│   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

> 🧠 **Points clés :**
> - Le **Storage Memory** stocke le cache des DataFrames et RDDs
> - L'**Execution Memory** gère les shuffles, joins, sorts et agrégations
> - La frontière entre les deux est **dynamique** : si le cache prend trop de place, l'execution memory peut l'évincer (et vice-versa)

---

### 9.2 L'éviction du cache — LRU

Quand la mémoire Storage est pleine, Spark utilise une politique **LRU (Least Recently Used)** pour évincer les partitions les moins récemment accédées.

```
Cache plein : [Partition_A, Partition_B, Partition_C, Partition_D]
                                          ↑
                              la moins récemment utilisée

Nouvelle partition à stocker → Partition_C évincée

Cache : [Partition_A, Partition_B, Partition_D, Partition_Nouvelle]
```

**Ce que ça implique en pratique :**

```python
df_a.cache()
df_a.count()   # partitions de df_a en cache

df_b.cache()
df_b.count()   # partitions de df_b en cache

# Si la mémoire est insuffisante pour les deux,
# des partitions de df_a peuvent être évincées !
# La prochaine action sur df_a les recalculera depuis le lignage.
```

> ⚠️ **Conséquence :** Si vous avez plusieurs DataFrames en cache simultanément et que la mémoire est sous pression, le "cache" ne garantit plus rien. Utilisez `MEMORY_AND_DISK` pour que les partitions évincées aillent sur disque plutôt que d'être perdues.

---

### 9.3 Sérialisation et format Tungsten

Depuis Spark 2.0, les DataFrames utilisent un format interne appelé **Tungsten** (format columnar binaire) pour le cache. C'est **différent** du cache sérialisé Java des RDDs.

```
RDD.cache()       → objets Java sérialisés       → comprendre avec Java serialization
DataFrame.cache() → format Tungsten columnar     → plus compact, plus rapide à lire
```

Le format Tungsten est pourquoi `cache()` sur un DataFrame utilise `MEMORY_AND_DISK` (et non `MEMORY_ONLY` comme pour les RDDs) : Spark est plus confiant dans l'efficacité de son format propriétaire.

---

## 10. Surveiller le Cache — Spark UI

Savoir qu'un DataFrame est en cache est une chose. Savoir **combien** il occupe et **combien de partitions** sont réellement stockées en est une autre.

### 10.1 L'onglet Storage

La Spark UI (accessible sur `http://driver-host:4040`) expose un onglet **Storage** dédié au cache.

```
Spark UI → Storage
┌────────────────────────────────────────────────────────────────────────┐
│ RDD Name              | Storage Level        | Cached | Size in Memory │
├────────────────────────────────────────────────────────────────────────┤
│ df_clean              | Disk Memory Deser 1x | 8/8    | 245.3 MB       │
│ df_aggregated         | Disk Memory Deser 1x | 6/8    | 180.1 MB       │
│                       |                      | (2 on disk)             │
└────────────────────────────────────────────────────────────────────────┘
```

**Colonnes clés à surveiller :**
- **Cached Partitions / Total** : combien de partitions sont réellement en cache
- **Size in Memory** : espace RAM utilisé
- **Size on Disk** : espace disque utilisé (spill)
- **Fraction Cached** : pourcentage des données effectivement en cache

---

### 10.2 Interpréter les métriques de cache

**Scénario 1 — Cache complet (idéal)**

```
Cached: 200/200 partitions | Memory: 4.2 GB | Disk: 0 B
```
Tout est en RAM, aucun spill. Performance maximale.

**Scénario 2 — Cache partiel avec spill (normal)**

```
Cached: 200/200 partitions | Memory: 3.1 GB | Disk: 1.8 GB
```
Certaines partitions ont débordé sur disque. Normal avec `MEMORY_AND_DISK`. Performance bonne mais pas maximale.

**Scénario 3 — Cache incomplet (problème !)**

```
Cached: 140/200 partitions | Memory: 3.1 GB | Disk: 0 B
```
60 partitions ne sont **pas** en cache. Avec `MEMORY_ONLY`, elles seront recalculées à chaque action. Si ce n'est pas voulu, passez à `MEMORY_AND_DISK`.

---

### 10.3 Surveiller programmatiquement

```python
# Accéder aux statistiques de cache via le SparkContext
# (disponible via l'API interne)
status = spark.sparkContext.statusTracker()

# Lister les RDDs en cache (inclut les DataFrames internalement)
rdd_infos = spark.sparkContext._jsc.sc().getRDDStorageInfo()
for info in rdd_infos:
    print(f"ID: {info.id()}")
    print(f"Nom: {info.name()}")
    print(f"Niveau: {info.storageLevel()}")
    print(f"Partitions en mémoire: {info.numCachedPartitions()}")
    print(f"Taille mémoire: {info.memSize() / 1024 / 1024:.1f} MB")
    print(f"Taille disque: {info.diskSize() / 1024 / 1024:.1f} MB")
    print("---")
```

```python
# Approche plus simple : estimer la taille d'un DataFrame avant de le cacher
# (utile pour décider quel StorageLevel choisir)
def estimer_taille_df(df, sample_fraction=0.1):
    """Estime la taille en RAM d'un DataFrame via un échantillon."""
    sample = df.sample(fraction=sample_fraction, seed=42)
    sample.cache()
    sample.count()
    
    # Taille de l'échantillon depuis le StatusTracker
    # (méthode simplifiée — voir Spark UI pour la valeur exacte)
    sample.unpersist()
    print(f"Estimez la taille totale comme : taille_sample / {sample_fraction}")

estimer_taille_df(df_clean)
```

---

## 11. Anti-Patterns — Ce qu'il ne faut pas faire

> 🚫 Ces erreurs sont observées régulièrement en production. Chacune a un coût réel en performance ou en stabilité.

### Anti-pattern 1 — Cacher sans jamais libérer

```python
# ❌ Mauvais : accumulation de DataFrames en cache
for categorie in categories:
    df_cat = df.filter(F.col("categorie") == categorie)
    df_cat.cache()
    df_cat.count()
    resultats[categorie] = df_cat.agg(F.sum("montant")).collect()
    # ← df_cat n'est jamais libéré !
    # Après 20 itérations → OutOfMemoryError
```

```python
# ✅ Bon : libérer après chaque usage
for categorie in categories:
    df_cat = df.filter(F.col("categorie") == categorie)
    df_cat.cache()
    df_cat.count()
    resultats[categorie] = df_cat.agg(F.sum("montant")).collect()
    df_cat.unpersist(blocking=True)   # ← libéré immédiatement
```

---

### Anti-pattern 2 — Cacher un DataFrame utilisé une seule fois

```python
# ❌ Inutile : le cache n'apporte rien si le DataFrame n'est lu qu'une fois
df_clean.cache()
df_clean.count()
df_clean.write.parquet("/output/")
df_clean.unpersist()
# On a juste ajouté de l'overhead pour rien
```

```python
# ✅ Bon : cache utile seulement si le DataFrame est lu plusieurs fois
df_clean.cache()
df_clean.count()
metrique_1 = df_clean.agg(F.sum("montant")).collect()   # lecture 2
metrique_2 = df_clean.agg(F.avg("prix")).collect()      # lecture 3
df_clean.write.parquet("/output/")                       # lecture 4
df_clean.unpersist()
# Cache pleinement justifié : 3 lectures supplémentaires évitées
```

> 💡 **Règle :** La cache est rentable si le DataFrame est utilisé **au moins 2 fois** après matérialisation.

---

### Anti-pattern 3 — Cacher trop tôt dans le pipeline

```python
# ❌ Mauvais : cacher avant les filtres importants
df_raw = spark.read.parquet("/data/")
df_raw.cache()         # cache TOUT le fichier brut (potentiellement des To !)
df_raw.count()

df_filtered = df_raw.filter(F.col("pays") == "FR")   # garde 5% des données
# On cache 100% pour n'utiliser que 5%
```

```python
# ✅ Bon : cacher APRÈS les réductions de volume
df_raw = spark.read.parquet("/data/")
df_filtered = df_raw.filter(F.col("pays") == "FR")   # 5% des données
df_filtered.cache()    # cache seulement les 5% utiles
df_filtered.count()
```

---

### Anti-pattern 4 — Utiliser MEMORY_ONLY sur un dataset incertain

```python
# ❌ Risqué : MEMORY_ONLY sans connaître la taille du dataset
df_inconnu.persist(StorageLevel.MEMORY_ONLY)
df_inconnu.count()
# Si le dataset est trop grand → partitions évincées → recalcul silencieux
# Vous pensez bénéficier du cache mais pas du tout
```

```python
# ✅ Sûr : MEMORY_AND_DISK garantit que toutes les partitions sont disponibles
df_inconnu.persist(StorageLevel.MEMORY_AND_DISK)
df_inconnu.count()
# Les partitions qui ne tiennent pas en RAM vont sur disque → toujours disponibles
```

---

### Anti-pattern 5 — Modifier un DataFrame après l'avoir caché

```python
# ❌ Problématique : le cache ne "suit" pas les nouvelles transformations
df_clean.cache()
df_clean.count()

# Cette ligne crée un NOUVEAU DataFrame — df_clean n'est pas modifié en place
df_clean = df_clean.withColumn("nouvelle_col", F.lit(1))

# L'ancien df_clean est toujours en cache mais plus référencé !
# → fuite mémoire : données en cache inaccessibles et non libérables
```

```python
# ✅ Bon : libérer AVANT de réassigner
df_clean.cache()
df_clean.count()

# ... utilisation de df_clean ...

df_clean.unpersist()   # libérer l'ancien avant de réassigner
df_clean = df_clean.withColumn("nouvelle_col", F.lit(1))
df_clean.cache()
df_clean.count()
```

---

### Anti-pattern 6 — Cacher dans une boucle sans stratégie

```python
# ❌ Mauvais : N DataFrames simultanément en cache → pression mémoire
dfs_cached = []
for i in range(50):
    df_i = df.filter(F.col("mois") == i)
    df_i.cache()
    df_i.count()
    dfs_cached.append(df_i)

# Ici, 50 DataFrames sont en cache simultanément
# La plupart seront évincés par LRU avant d'être utilisés
```

```python
# ✅ Bon : ne cacher que ce dont on a besoin, libérer au fur et à mesure
for i in range(50):
    df_i = df.filter(F.col("mois") == i)
    df_i.cache()
    df_i.count()
    
    # Traitement immédiat
    resultat = df_i.groupBy("client").agg(F.sum("montant")).collect()
    
    df_i.unpersist(blocking=True)   # libérer avant la prochaine itération
```

---

## 12. Patterns Avancés et Stratégies de Production

### 12.1 Le pattern Cache-Action-Unpersist

C'est le **pattern fondamental** à systématiser. Il garantit un usage propre et contrôlé du cache.

```python
def avec_cache(df, niveau=None):
    """
    Context manager pour le cache PySpark.
    Garantit la libération même en cas d'exception.
    """
    if niveau:
        df.persist(niveau)
    else:
        df.cache()
    df.count()   # matérialisation immédiate
    try:
        yield df
    finally:
        df.unpersist(blocking=True)
```

```python
# Usage avec un context manager Python
from contextlib import contextmanager

@contextmanager
def cached(df, storage_level=None):
    if storage_level:
        df.persist(storage_level)
    else:
        df.cache()
    df.count()
    try:
        yield df
    finally:
        df.unpersist(blocking=True)

# Utilisation propre et sûre
with cached(df_clean) as df:
    metrique_a = df.agg(F.sum("montant")).collect()
    metrique_b = df.agg(F.avg("prix")).collect()
    df.write.parquet("/output/clean/")
# df_clean est automatiquement libéré ici, même si une exception a eu lieu
```

---

### 12.2 Cache sélectif dans un pipeline multi-branches

Dans les pipelines où un DataFrame sert de **point de jonction** entre plusieurs branches, le cache est particulièrement précieux.

```python
# Lecture et nettoyage coûteux — point de jonction
df_base = spark.read.parquet("/data/gros_fichier/") \
               .filter(F.col("valide") == True) \
               .withColumn("total", F.col("prix") * F.col("quantite"))

# Ce DataFrame est la source de 4 branches différentes
# → Le cacher ici évite 4 relectures du fichier
df_base.cache()
df_base.count()

# Branche 1 : Agrégation par client
rapport_clients = df_base.groupBy("client").agg(
    F.sum("total").alias("ca_client")
)

# Branche 2 : Agrégation par catégorie
rapport_categories = df_base.groupBy("categorie").agg(
    F.count("*").alias("nb_ventes"),
    F.avg("total").alias("panier_moy")
)

# Branche 3 : Top 10 transactions
top_transactions = df_base.orderBy(F.col("total").desc()).limit(10)

# Branche 4 : Écriture des données nettoyées
df_base.write.mode("overwrite").parquet("/output/clean/")

# Libérer après toutes les branches
df_base.unpersist(blocking=True)
```

```
              df_base (CACHÉ)
                    │
        ┌───────────┼────────────┬──────────────┐
        ▼           ▼            ▼              ▼
  clients       categories    top_10         write
   groupBy       groupBy      orderBy      parquet
```

---

### 12.3 Cache et itérations ML

Les algorithmes ML itératifs (K-Means, GBT, ALS...) font des **dizaines à centaines de passes** sur les données d'entraînement. Sans cache, chaque itération relit et recalcule les features depuis le début.

```python
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans

# Pipeline de feature engineering — coûteux
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
scaler    = StandardScaler(inputCol="features_raw", outputCol="features")

df_features = assembler.transform(df_train)
df_features = scaler.fit(df_features).transform(df_features)

# ← CACHER ICI avant l'entraînement iteratif
df_features.cache()
df_features.count()

# KMeans avec 50 itérations : chaque itération lira depuis le cache
kmeans = KMeans(k=5, maxIter=50, seed=42)
model  = kmeans.fit(df_features)

df_features.unpersist(blocking=True)
```

> 📊 **Impact concret :** Sur un dataset de 10 Go avec 50 itérations :
> - Sans cache : 50 × lecture + feature engineering = temps de lecture × 50
> - Avec cache : 1 × lecture + feature engineering + 49 × lecture mémoire
>
> Le gain peut être de **10x à 50x** selon la vitesse du stockage source.

---

### 12.4 Cache et Structured Streaming

En Streaming, le cache a un rôle différent et plus limité. On ne cache pas les DataFrames de stream directement, mais les **tables de référence statiques** utilisées dans les jointures.

```python
# Table de référence statique — chargée une seule fois
df_clients = spark.read.parquet("/data/clients/")
df_clients.cache()
df_clients.count()

# Stream de transactions en temps réel
stream_transactions = spark.readStream \
    .format("kafka") \
    .option("subscribe", "transactions") \
    .load()

# Jointure stream × table statique (la table statique est en cache)
stream_enrichi = stream_transactions.join(
    df_clients,       # ← lu depuis le cache à chaque microbatch
    "client_id",
    how="left"
)

query = stream_enrichi.writeStream \
    .format("parquet") \
    .option("checkpointLocation", "/checkpoints/") \
    .start()

query.awaitTermination()

# Libérer le cache quand le stream s'arrête
df_clients.unpersist()
```

> ⚠️ **Ne jamais cacher un DataFrame de stream** (`readStream`). Le cache n'est pas conçu pour des données continues et Spark lèvera une erreur. Seules les tables **statiques** joinées avec un stream peuvent être cachées.

---

### 12.5 Gérer plusieurs DataFrames en cache simultanément

Quand plusieurs DataFrames coexistent en cache, un registre explicite permet d'éviter les fuites mémoire.

```python
class CacheRegistry:
    """
    Registre de DataFrames en cache.
    Permet de libérer tout le cache proprement en cas d'erreur.
    """
    def __init__(self):
        self._cached = []

    def register(self, df, label="", storage_level=None):
        if storage_level:
            df.persist(storage_level)
        else:
            df.cache()
        df.count()
        self._cached.append((df, label))
        print(f"[Cache] '{label}' enregistré — {len(self._cached)} DataFrames en cache")
        return df

    def release(self, df, label=""):
        df.unpersist(blocking=True)
        self._cached = [(d, l) for d, l in self._cached if d is not df]
        print(f"[Cache] '{label}' libéré — {len(self._cached)} DataFrames en cache")

    def release_all(self):
        for df, label in self._cached:
            df.unpersist(blocking=True)
            print(f"[Cache] '{label}' libéré")
        self._cached = []
        print("[Cache] Tout le cache libéré")
```

```python
# Utilisation du registre
registry = CacheRegistry()

try:
    df_base     = registry.register(df_raw.filter(...), label="base")
    df_clients  = registry.register(df_base.join(df_ref, "id"), label="clients")
    df_produits = registry.register(df_base.groupBy("produit").agg(...), label="produits")

    # Traitement utilisant les 3 DataFrames en cache
    rapport_final = df_clients.join(df_produits, "id")
    rapport_final.write.parquet("/output/rapport/")

finally:
    registry.release_all()   # libère tout, même en cas d'exception
```

---

## 13. Configuration Avancée de la Mémoire

Ces paramètres Spark permettent de tuner précisément le comportement du cache.

### Fractions mémoire

```python
spark = SparkSession.builder \
    .config("spark.memory.fraction", "0.6") \
    .config("spark.memory.storageFraction", "0.5") \
    .getOrCreate()
```

| Paramètre | Défaut | Description |
|-----------|--------|-------------|
| `spark.memory.fraction` | `0.6` | Part de la heap JVM dédiée à Unified Memory (Storage + Execution) |
| `spark.memory.storageFraction` | `0.5` | Part de l'Unified Memory protégée pour le Storage (cache) |

```
Heap totale executor : 8 Go
  → Unified Memory (60%) : 4.8 Go
    → Storage Memory protégée (50% de 4.8) : 2.4 Go  ← cache ici
    → Execution Memory initiale : 2.4 Go              ← shuffles ici
  → User Memory (40%) : 3.2 Go
```

> 💡 **Augmenter `storageFraction`** donne plus de place au cache mais réduit l'Execution Memory → risque de spill sur les shuffles et joins.

### Sérialisation Kryo (améliore les niveaux _SER)

```python
spark = SparkSession.builder \
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
    .config("spark.kryo.registrationRequired", "false") \
    .getOrCreate()
```

Kryo est 5 à 10x plus rapide que la sérialisation Java par défaut. Il améliore significativement les performances de `MEMORY_ONLY_SER` et `MEMORY_AND_DISK_SER`.

### Compression du cache

```python
# Activer la compression des partitions en cache
spark.conf.set("spark.rdd.compress", "true")

# Choisir le codec de compression
spark.conf.set("spark.io.compression.codec", "lz4")
# Codecs disponibles : lz4 (défaut), snappy, zstd, lzf
# lz4 : rapide, compression modérée
# zstd : plus lent, meilleure compression
# snappy : bon équilibre général
```

### Timeout de nettoyage automatique

```python
# Durée avant qu'un cache non utilisé soit automatiquement nettoyé
spark.conf.set("spark.cleaner.ttl", "3600")   # 3600 secondes = 1 heure
```

---

## 14. Récapitulatif et Guide de Décision

### Arbre de décision — Dois-je cacher ?

```
Mon DataFrame est-il utilisé plusieurs fois ?
│
├── NON → Pas de cache nécessaire
│
└── OUI → Quelle est sa taille approximative ?
    │
    ├── Petite (< 20% de la RAM disponible)
    │   └── MEMORY_ONLY ou cache() simple
    │
    ├── Moyenne (20-80% de la RAM disponible)
    │   └── MEMORY_AND_DISK ← recommandé par défaut
    │
    ├── Grande (> 80% de la RAM disponible)
    │   └── MEMORY_AND_DISK_SER (avec Kryo)
    │       ou DISK_ONLY si la RAM est vraiment limitée
    │
    └── Inconnue
        └── MEMORY_AND_DISK ← le plus sûr par défaut
```

### Choisir entre cache et checkpoint

```
J'ai un problème de... ?
│
├── Recalcul répété → cache() / persist()
│
├── Lignage trop long (> 50 transformations) → checkpoint()
│
├── Tolérance aux pannes en production → checkpoint() HDFS/S3
│
└── Les deux (ML itératif long) → cache() PUIS checkpoint()
```

### Checklist de bonne pratique

- [ ] Le DataFrame est utilisé au moins **2 fois** → cache justifié
- [ ] J'ai **matérialisé** le cache avec `count()` après `cache()`
- [ ] J'utilise `MEMORY_AND_DISK` si la taille est inconnue ou grande
- [ ] J'ai un `unpersist(blocking=True)` pour **chaque** `cache()`
- [ ] J'ai encapsulé dans un `try/finally` pour garantir la libération
- [ ] Je cache **après** les filtres majeurs, pas avant
- [ ] Je n'ai pas plus de **N DataFrames en cache simultanément** (N = RAM disponible / taille moyenne d'un DF)
- [ ] En ML itératif, je cache les features **avant** l'entraînement
- [ ] En Streaming, je cache les **tables statiques**, pas le stream

### Tableau de synthèse des méthodes

| Méthode | Niveau | Lignage | Tolérance pannes | Cas d'usage |
|---------|--------|:-------:|:----------------:|-------------|
| `cache()` | `MEMORY_AND_DISK` (DF) / `MEMORY_ONLY` (RDD) | Conservé | ⚠️ Partielle | Développement, usage général |
| `persist(MEMORY_ONLY)` | RAM déserializé | Conservé | ⚠️ Recalcul | Petit dataset, RAM abondante |
| `persist(MEMORY_AND_DISK)` | RAM + disque | Conservé | ✅ Sûr | **Recommandé par défaut** |
| `persist(MEMORY_AND_DISK_SER)` | RAM sérialisé + disque | Conservé | ✅ Sûr | Gros dataset, RAM contrainte |
| `persist(DISK_ONLY)` | Disque uniquement | Conservé | ✅ Sûr | RAM précieuse |
| `persist(MEMORY_AND_DISK_2)` | RAM + disque × 2 | Conservé | ✅✅ Maximum | Production critique |
| `checkpoint()` | HDFS/S3 | **Coupé** | ✅✅ Maximum | Lignage long, ML itératif |
| `localCheckpoint()` | Disque local | **Coupé** | ⚠️ Partielle | Lignage long, tolérance non critique |

---

> 🏁 **Conclusion**  
> La mise en cache est un **multiplicateur de performance** — quand elle est bien utilisée.  
> Les trois règles à retenir :  
> **1.** `cache()` sans `count()` immédiatement après, c'est une illusion de cache.  
> **2.** Chaque `cache()` doit avoir son `unpersist()` — la mémoire n'est pas infinie.  
> **3.** `MEMORY_AND_DISK` est votre meilleur ami par défaut — il est sûr et performant.  
> Le reste, c'est du tuning : comprendre votre cluster, mesurer dans la Spark UI, et ajuster.  
> Un Data Engineer senior ne cache pas instinctivement — il cache **stratégiquement**.
