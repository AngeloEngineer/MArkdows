# 📘 Documentation Pédagogique Complète — PySpark MLlib
> **Auteur pédagogique :** Data Engineer Senior | 15+ ans d'expérience Big Data & Apache Spark  
> **Version Spark ciblée :** Apache Spark 3.4 / 3.5 (PySpark)  
> **Prérequis :** Maîtrise des DataFrames PySpark et des RDDs  
> **Objectif :** Zéro mystère sur MLlib, du fondamental au production-grade

---

## 📑 Table des Matières

1. [Vue d'ensemble de MLlib](#1-vue-densemble-de-mllib)
2. [Architecture interne de MLlib](#2-architecture-interne-de-mllib)
3. [Initialisation et Configuration SparkSession pour ML](#3-initialisation-et-configuration-sparksession-pour-ml)
4. [Les Types de Données MLlib — Vectors et Matrices](#4-les-types-de-données-mllib--vectors-et-matrices)
5. [Feature Engineering — Préparation des Données](#5-feature-engineering--préparation-des-données)
   - 5.1 [Transformations de base des variables numériques](#51-transformations-de-base-des-variables-numériques)
   - 5.2 [Encodage des variables catégorielles](#52-encodage-des-variables-catégorielles)
   - 5.3 [Traitement du texte (NLP)](#53-traitement-du-texte-nlp)
   - 5.4 [Sélection de features](#54-sélection-de-features)
6. [Les Pipelines ML](#6-les-pipelines-ml)
7. [Apprentissage Supervisé — Classification](#7-apprentissage-supervisé--classification)
   - 7.1 [Régression Logistique](#71-régression-logistique)
   - 7.2 [Decision Tree Classifier](#72-decision-tree-classifier)
   - 7.3 [Random Forest Classifier](#73-random-forest-classifier)
   - 7.4 [Gradient Boosted Trees (GBT)](#74-gradient-boosted-trees-gbt)
   - 7.5 [Support Vector Machine (SVM)](#75-support-vector-machine-svm)
   - 7.6 [Naive Bayes](#76-naive-bayes)
   - 7.7 [Multilayer Perceptron (MLP)](#77-multilayer-perceptron-mlp)
8. [Apprentissage Supervisé — Régression](#8-apprentissage-supervisé--régression)
   - 8.1 [Régression Linéaire](#81-régression-linéaire)
   - 8.2 [Decision Tree Regressor](#82-decision-tree-regressor)
   - 8.3 [Random Forest Regressor](#83-random-forest-regressor)
   - 8.4 [GBT Regressor](#84-gbt-regressor)
   - 8.5 [Régression Isotonique](#85-régression-isotonique)
   - 8.6 [Survie — AFT Survival Regression](#86-survie--aft-survival-regression)
9. [Apprentissage Non Supervisé — Clustering](#9-apprentissage-non-supervisé--clustering)
   - 9.1 [K-Means](#91-k-means)
   - 9.2 [Bisecting K-Means](#92-bisecting-k-means)
   - 9.3 [Gaussian Mixture Model (GMM)](#93-gaussian-mixture-model-gmm)
   - 9.4 [DBSCAN (via approche distribuée)](#94-dbscan-via-approche-distribuée)
   - 9.5 [LDA — Latent Dirichlet Allocation](#95-lda--latent-dirichlet-allocation)
10. [Réduction de Dimensionnalité](#10-réduction-de-dimensionnalité)
    - 10.1 [PCA](#101-pca)
    - 10.2 [SVD](#102-svd)
11. [Systèmes de Recommandation — ALS](#11-systèmes-de-recommandation--als)
12. [Évaluation des Modèles](#12-évaluation-des-modèles)
    - 12.1 [Métriques de Classification](#121-métriques-de-classification)
    - 12.2 [Métriques de Régression](#122-métriques-de-régression)
    - 12.3 [Métriques de Clustering](#123-métriques-de-clustering)
13. [Tuning des Hyperparamètres](#13-tuning-des-hyperparamètres)
    - 13.1 [CrossValidator](#131-crossvalidator)
    - 13.2 [TrainValidationSplit](#132-trainvalidationsplit)
14. [MLlib en Production — Sauvegarde et Chargement de Modèles](#14-mllib-en-production--sauvegarde-et-chargement-de-modèles)
15. [MLlib + Streaming — Structured Streaming](#15-mllib--streaming--structured-streaming)
16. [Bonnes Pratiques Big Data avec MLlib](#16-bonnes-pratiques-big-data-avec-mllib)
17. [Patterns Avancés et Cas Réels](#17-patterns-avancés-et-cas-réels)
18. [Récapitulatif des APIs MLlib](#18-récapitulatif-des-apis-mllib)

---

## 1. Vue d'ensemble de MLlib

### Qu'est-ce que MLlib ?

MLlib est la **bibliothèque de Machine Learning distribuée** native d'Apache Spark. Elle est conçue pour fonctionner sur des **clusters de milliers de nœuds** avec des volumes de données qui ne rentrent pas en RAM sur une seule machine.

### Deux APIs MLlib — Laquelle utiliser ?

| API | Module | Statut | À utiliser |
|-----|--------|--------|------------|
| **DataFrame-based (spark.ml)** | `pyspark.ml` | ✅ Active, recommandée | **Toujours** |
| **RDD-based (spark.mllib)** | `pyspark.mllib` | ⚠️ Maintenance mode | Héritage uniquement |

> **⚠️ Règle absolue :** Depuis Spark 2.0, l'API `pyspark.ml` (basée sur les DataFrames) est **l'API officielle**. L'API `pyspark.mllib` (basée sur les RDDs) est en mode maintenance et sera dépréciée. **Toute cette documentation utilise `pyspark.ml`.**

### Philosophie fondamentale de MLlib

MLlib adopte le paradigme **Transformer → Estimator → Pipeline** :

```
Données brutes
     │
     ▼
[Transformer]  → transforme les données sans apprentissage (ex: StandardScaler après fit)
     │
     ▼
[Estimator]    → apprend sur les données et produit un Transformer (ex: RandomForestClassifier.fit())
     │
     ▼
[Pipeline]     → chaîne d'Estimators et Transformers encapsulés
     │
     ▼
   Modèle
```

---

## 2. Architecture interne de MLlib

### Les briques fondamentales

```
pyspark.ml
├── feature          → Feature Engineering (StringIndexer, VectorAssembler, etc.)
├── classification   → Algorithmes de classification
├── regression       → Algorithmes de régression
├── clustering       → Algorithmes de clustering
├── recommendation   → Systèmes de recommandation (ALS)
├── evaluation       → Métriques d'évaluation
├── tuning           → CrossValidator, TrainValidationSplit, ParamGridBuilder
├── pipeline         → Pipeline, PipelineModel
└── stat             → Statistiques (Correlation, ChiSquareTest, etc.)
```

### Comment Spark distribue le ML

```
Driver (coordination)
│
├── Partitionne les données en N partitions
│
├── Envoie le modèle/paramètres à chaque executor
│
└── Executors (calcul parallèle)
    ├── Executor 1 → travaille sur partition 1..k
    ├── Executor 2 → travaille sur partition k+1..2k
    └── Executor N → ...
         │
         └── Agrège les gradients / statistiques → Driver → mise à jour modèle
```

Ce modèle permet de traîter des **datasets de plusieurs téraoctets** en entraînant des modèles en parallèle.

---

## 3. Initialisation et Configuration SparkSession pour ML

### Étape 1 — Session minimale

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("MLlib-Demo") \
    .getOrCreate()
```

### Étape 2 — Session avec configuration ML orientée performance

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("MLlib-Production") \
    .config("spark.executor.memory", "8g") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "200") \
    .getOrCreate()
```

> **💡 Note sur `shuffle.partitions` :** La valeur par défaut est 200. Pour des petits datasets en dev, réduisez à 8 ou 16 pour éviter trop de overhead. En production avec de gros volumes, augmentez jusqu'à 1000+.

### Étape 3 — Vérification de la version

```python
print(spark.version)          # ex: 3.5.0
print(spark.sparkContext.version)
```

---

## 4. Les Types de Données MLlib — Vectors et Matrices

### Pourquoi MLlib utilise des Vectors ?

Tous les algorithmes MLlib consomment les features sous forme d'un **vecteur dense ou sparse**. C'est la représentation fondamentale.

### 4.1 — DenseVector (vecteur dense)

Utilisé quand la **majorité des valeurs sont non-nulles**.

```python
from pyspark.ml.linalg import Vectors

# Création d'un vecteur dense
v_dense = Vectors.dense([1.0, 2.0, 3.0])
print(v_dense)        # [1.0, 2.0, 3.0]
print(type(v_dense))  # DenseVector
print(v_dense[0])     # 1.0 — accès par index
print(v_dense.size)   # 3
```

### 4.2 — SparseVector (vecteur sparse)

Utilisé quand la **majorité des valeurs sont nulles** (ex: TF-IDF, one-hot encoding sur vocabulaire de 100k mots).

```python
from pyspark.ml.linalg import Vectors

# SparseVector(taille_totale, [indices_non_nuls], [valeurs_correspondantes])
v_sparse = Vectors.sparse(10, [2, 5, 8], [1.5, 3.0, 2.0])
print(v_sparse)
# (10,[2,5,8],[1.5,3.0,2.0]) — 10 dimensions, valeurs non-nulles aux indices 2, 5, 8
```

### 4.3 — Vecteurs dans un DataFrame

La vraie utilisation : une **colonne entière de vecteurs** dans un DataFrame.

```python
from pyspark.sql import Row

# Création d'un DataFrame avec une colonne de vecteurs
data = [
    Row(id=1, features=Vectors.dense([1.0, 0.5, -1.0])),
    Row(id=2, features=Vectors.dense([2.0, 1.0,  0.0])),
    Row(id=3, features=Vectors.dense([0.0, 0.0,  3.0])),
]

df = spark.createDataFrame(data)
df.show()
df.printSchema()
```

Sortie :
```
+---+----------------+
| id|        features|
+---+----------------+
|  1|[1.0,0.5,-1.0] |
|  2|[2.0,1.0,0.0]  |
|  3|[0.0,0.0,3.0]  |
+---+----------------+

root
 |-- id: long (nullable = true)
 |-- features: vector (nullable = true)   ← type "vector" propre à Spark
```

### 4.4 — Matrices distribuées (pour info avancée)

```python
from pyspark.ml.linalg import Matrices

# Matrice dense : Matrices.dense(nRows, nCols, [valeurs col-major])
m = Matrices.dense(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
print(m)
# DenseMatrix([[1.0, 3.0, 5.0],
#              [2.0, 4.0, 6.0]])
```

> **💡 Cas d'usage des matrices :** SVD, PCA, corrélations. Dans 95% des cas, vous n'aurez à manipuler que des Vectors dans vos DataFrames.

---

## 5. Feature Engineering — Préparation des Données

Le Feature Engineering est **la partie la plus critique** du pipeline ML. C'est ici que se gagne ou se perd la qualité du modèle.

### 5.1 Transformations de base des variables numériques

#### VectorAssembler — Assemblage des colonnes en un seul vecteur

C'est le **point d'entrée universel** de MLlib : transformer vos colonnes numériques en une seule colonne `features`.

**Étape 1 — Cas le plus simple (2 colonnes)**

```python
from pyspark.ml.feature import VectorAssembler

# Dataset simple
data = [(1, 5.0, 3.0), (2, 2.0, 8.0), (3, 9.0, 1.0)]
df = spark.createDataFrame(data, ["id", "col_a", "col_b"])

assembler = VectorAssembler(
    inputCols=["col_a", "col_b"],
    outputCol="features"
)

df_assembled = assembler.transform(df)
df_assembled.show()
```

Sortie :
```
+---+-----+-----+----------+
| id|col_a|col_b|  features|
+---+-----+-----+----------+
|  1|  5.0|  3.0|[5.0,3.0] |
|  2|  2.0|  8.0|[2.0,8.0] |
|  3|  9.0|  1.0|[9.0,1.0] |
+---+-----+-----+----------+
```

**Étape 2 — Gérer les valeurs nulles avec handleInvalid**

```python
assembler = VectorAssembler(
    inputCols=["col_a", "col_b"],
    outputCol="features",
    handleInvalid="skip"   # "error" (défaut), "skip" (ignore la ligne), "keep" (0.0)
)
```

---

#### StandardScaler — Normalisation (moyenne=0, écart-type=1)

**Étape 1 — Fit et Transform séparés**

```python
from pyspark.ml.feature import StandardScaler

# On part du df_assembled ci-dessus
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features"
)

# fit() apprend la moyenne et l'écart-type sur les données
scaler_model = scaler.fit(df_assembled)

# transform() applique la normalisation
df_scaled = scaler_model.transform(df_assembled)
df_scaled.select("features", "scaled_features").show(truncate=False)
```

**Étape 2 — Activer la normalisation par variance ET moyenne**

```python
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features",
    withStd=True,   # divise par l'écart-type
    withMean=True   # soustrait la moyenne (crée un vecteur dense !)
)
```

> **⚠️ Attention Big Data :** `withMean=True` convertit les SparseVectors en DenseVectors, ce qui peut **exploser la mémoire** sur des vecteurs très larges (ex: TF-IDF avec 100k dimensions). À utiliser avec précaution.

---

#### MinMaxScaler — Normalisation dans [min, max]

```python
from pyspark.ml.feature import MinMaxScaler

# Étape 1 — Scaler simple entre 0 et 1
scaler_mm = MinMaxScaler(
    inputCol="features",
    outputCol="scaled_features"
)
model_mm = scaler_mm.fit(df_assembled)
df_mm = model_mm.transform(df_assembled)
```

```python
# Étape 2 — Scaler personnalisé entre -1 et 1
scaler_mm = MinMaxScaler(
    inputCol="features",
    outputCol="scaled_features",
    min=-1.0,
    max=1.0
)
```

---

#### Normalizer — Normalisation L1 ou L2 par ligne

```python
from pyspark.ml.feature import Normalizer

# Chaque ligne est ramenée à une norme unitaire
normalizer = Normalizer(
    inputCol="features",
    outputCol="norm_features",
    p=2.0   # norme L2 (défaut) — utiliser 1.0 pour L1
)
df_norm = normalizer.transform(df_assembled)
```

---

#### Binarizer — Seuillage d'une variable numérique

```python
from pyspark.ml.feature import Binarizer

data = [(0, 0.3), (1, 0.8), (2, 0.5)]
df = spark.createDataFrame(data, ["id", "score"])

binarizer = Binarizer(
    inputCol="score",
    outputCol="is_high",
    threshold=0.5   # > 0.5 → 1.0, sinon → 0.0
)
df_bin = binarizer.transform(df)
df_bin.show()
```

```
+---+-----+-------+
| id|score|is_high|
+---+-----+-------+
|  0|  0.3|    0.0|
|  1|  0.8|    1.0|
|  2|  0.5|    0.0|   ← strictement supérieur, donc 0
+---+-----+-------+
```

---

#### Bucketizer — Discrétisation en intervalles

```python
from pyspark.ml.feature import Bucketizer

data = [(0, 18.0), (1, 35.0), (2, 55.0), (3, 72.0)]
df = spark.createDataFrame(data, ["id", "age"])

# Définir les splits : [-inf, 25, 45, 65, +inf]
bucketizer = Bucketizer(
    inputCol="age",
    outputCol="age_bucket",
    splits=[-float("inf"), 25.0, 45.0, 65.0, float("inf")]
)
df_bucketed = bucketizer.transform(df)
df_bucketed.show()
```

```
+---+----+----------+
| id| age|age_bucket|
+---+----+----------+
|  0|18.0|       0.0|  ← bucket 0 : < 25
|  1|35.0|       1.0|  ← bucket 1 : 25-45
|  2|55.0|       2.0|  ← bucket 2 : 45-65
|  3|72.0|       3.0|  ← bucket 3 : > 65
+---+----+----------+
```

---

#### QuantileDiscretizer — Discrétisation en quantiles équilibrés

```python
from pyspark.ml.feature import QuantileDiscretizer

discretizer = QuantileDiscretizer(
    inputCol="age",
    outputCol="age_quantile",
    numBuckets=4   # 4 buckets de taille approximativement égale
)
# Note: QuantileDiscretizer est un Estimator (il fait un fit)
model = discretizer.fit(df)
df_quantile = model.transform(df)
```

---

### 5.2 Encodage des variables catégorielles

#### StringIndexer — Encodage Label (String → Index numérique)

**Étape 1 — Cas de base**

```python
from pyspark.ml.feature import StringIndexer

data = [("chat",), ("chien",), ("chat",), ("lapin",), ("chien",)]
df = spark.createDataFrame(data, ["animal"])

indexer = StringIndexer(
    inputCol="animal",
    outputCol="animal_index"
)

# fit() apprend le vocabulaire (le plus fréquent = index 0)
model_idx = indexer.fit(df)
df_indexed = model_idx.transform(df)
df_indexed.show()
```

```
+------+------------+
|animal|animal_index|
+------+------------+
|  chat|         0.0|  ← le plus fréquent (2 fois)
| chien|         1.0|  ← 2ème plus fréquent
|  chat|         0.0|
| lapin|         2.0|  ← moins fréquent
| chien|         1.0|
+------+------------+
```

**Étape 2 — Gérer les nouvelles catégories en production**

```python
indexer = StringIndexer(
    inputCol="animal",
    outputCol="animal_index",
    handleInvalid="keep"   # crée un bucket spécial pour les catégories inconnues
    # "error" (défaut), "skip", "keep"
)
```

**Étape 3 — Inverser l'encodage (Index → String)**

```python
from pyspark.ml.feature import IndexToString

# Retrouver la valeur originale
converter = IndexToString(
    inputCol="animal_index",
    outputCol="animal_original",
    labels=model_idx.labels   # les labels appris par le StringIndexer
)
df_back = converter.transform(df_indexed)
```

---

#### OneHotEncoder — Encodage One-Hot (Index → Vecteur binaire)

> **⚠️ Important :** OneHotEncoder s'applique **après** StringIndexer. Il ne travaille pas directement sur des strings.

**Étape 1 — OneHotEncoder simple**

```python
from pyspark.ml.feature import OneHotEncoder

# df_indexed a déjà la colonne "animal_index" (0.0, 1.0, 2.0)
encoder = OneHotEncoder(
    inputCol="animal_index",
    outputCol="animal_ohe"
)

model_ohe = encoder.fit(df_indexed)
df_ohe = model_ohe.transform(df_indexed)
df_ohe.select("animal", "animal_index", "animal_ohe").show()
```

```
+------+------------+-------------+
|animal|animal_index|   animal_ohe|
+------+------------+-------------+
|  chat|         0.0|(2,[0],[1.0])|  ← SparseVector: 2 dim, index 0 → 1
| chien|         1.0|(2,[1],[1.0])|  ← index 1 → 1
|  lapin|        2.0|    (2,[],[])|  ← dernière catégorie = vecteur zéro (drop last)
+------+------------+-------------+
```

> **💡 Pourquoi "drop last" ?** Pour éviter la **multicolinéarité** (dummy variable trap). Avec N catégories, N-1 bits suffisent à encoder toute l'information.

**Étape 2 — Encodage de plusieurs colonnes à la fois**

```python
encoder = OneHotEncoder(
    inputCols=["animal_index", "couleur_index"],
    outputCols=["animal_ohe", "couleur_ohe"]
)
```

---

### 5.3 Traitement du texte (NLP)

#### Tokenizer — Découpage en mots

```python
from pyspark.ml.feature import Tokenizer

data = [(1, "Spark est génial pour le Big Data"),
        (2, "MLlib simplifie le Machine Learning distribué")]
df = spark.createDataFrame(data, ["id", "texte"])

tokenizer = Tokenizer(
    inputCol="texte",
    outputCol="mots"
)
df_tokens = tokenizer.transform(df)
df_tokens.select("mots").show(truncate=False)
```

```
+-----------------------------------------------+
|mots                                           |
+-----------------------------------------------+
|[spark, est, génial, pour, le, big, data]      |
|[mllib, simplifie, le, machine, learning, ...] |
+-----------------------------------------------+
```

#### RegexTokenizer — Tokenisation avancée

```python
from pyspark.ml.feature import RegexTokenizer

tokenizer_regex = RegexTokenizer(
    inputCol="texte",
    outputCol="mots",
    pattern="\\W+",   # split sur tout caractère non-alphanumériq
    minTokenLength=2  # ignore les tokens de moins de 2 caractères
)
```

---

#### StopWordsRemover — Suppression des mots vides

```python
from pyspark.ml.feature import StopWordsRemover

remover = StopWordsRemover(
    inputCol="mots",
    outputCol="mots_filtres"
)
# Par défaut : stop words anglais
# Pour le français :
remover = StopWordsRemover(
    inputCol="mots",
    outputCol="mots_filtres",
    stopWords=StopWordsRemover.loadDefaultStopWords("french")
)
df_filtered = remover.transform(df_tokens)
```

---

#### HashingTF — Term Frequency par hashing

```python
from pyspark.ml.feature import HashingTF

# Étape 1 — Hashing simple
htf = HashingTF(
    inputCol="mots_filtres",
    outputCol="tf_features"
)
df_tf = htf.transform(df_filtered)
```

```python
# Étape 2 — Contrôle du nombre de features (taille du vecteur)
htf = HashingTF(
    inputCol="mots_filtres",
    outputCol="tf_features",
    numFeatures=2**16   # 65536 — choisir une puissance de 2
)
```

> **💡 HashingTF vs CountVectorizer :** HashingTF est plus rapide (pas de fit, one-pass), mais peut avoir des **collisions**. CountVectorizer construit un vocabulaire exact mais nécessite un pass sur tout le corpus (fit).

---

#### CountVectorizer — Term Frequency avec vocabulaire exact

```python
from pyspark.ml.feature import CountVectorizer

# Étape 1 — Vocabulaire automatique
cv = CountVectorizer(
    inputCol="mots_filtres",
    outputCol="tf_features"
)
cv_model = cv.fit(df_filtered)
df_cv = cv_model.transform(df_filtered)

# Inspecter le vocabulaire appris
print(cv_model.vocabulary[:10])  # les 10 premiers mots
```

```python
# Étape 2 — Limiter la taille du vocabulaire
cv = CountVectorizer(
    inputCol="mots_filtres",
    outputCol="tf_features",
    vocabSize=10000,    # garde les 10k mots les plus fréquents
    minDF=2.0           # ignore les mots qui apparaissent dans < 2 documents
)
```

---

#### IDF — Inverse Document Frequency (pondération TF-IDF)

```python
from pyspark.ml.feature import IDF

# IDF s'applique APRÈS HashingTF ou CountVectorizer
idf = IDF(
    inputCol="tf_features",
    outputCol="tfidf_features"
)
idf_model = idf.fit(df_cv)
df_tfidf = idf_model.transform(df_cv)
```

```python
# Avec seuillage minimum de documents
idf = IDF(
    inputCol="tf_features",
    outputCol="tfidf_features",
    minDocFreq=2   # ignore les termes qui apparaissent dans < 2 docs
)
```

---

#### Word2Vec — Embeddings de mots

```python
from pyspark.ml.feature import Word2Vec

# Étape 1 — Entraînement simple
w2v = Word2Vec(
    inputCol="mots_filtres",
    outputCol="word2vec_features",
    vectorSize=100,   # dimension des embeddings
    minCount=1        # ignore les mots avec < 1 occurrence
)
w2v_model = w2v.fit(df_filtered)
df_w2v = w2v_model.transform(df_filtered)
```

```python
# Étape 2 — Trouver les synonymes
synonyms = w2v_model.findSynonymsArray("spark", 5)
for word, score in synonyms:
    print(f"{word}: {score:.4f}")
```

---

### 5.4 Sélection de features

#### ChiSqSelector — Sélection par Chi-2 (classification)

```python
from pyspark.ml.feature import ChiSqSelector

selector = ChiSqSelector(
    featuresCol="features",
    labelCol="label",
    outputCol="selected_features",
    numTopFeatures=10   # garder les 10 features les plus importantes
)
selector_model = selector.fit(df_labeled)
df_selected = selector_model.transform(df_labeled)
```

```python
# Alternative : sélection par percentile
selector = ChiSqSelector(
    featuresCol="features",
    labelCol="label",
    outputCol="selected_features",
    selectorType="percentile",
    percentile=0.5   # garder les 50% meilleures features
)
```

#### VarianceThresholdSelector — Suppression des features à faible variance

```python
from pyspark.ml.feature import VarianceThresholdSelector

selector = VarianceThresholdSelector(
    featuresCol="features",
    outputCol="selected_features",
    varianceThreshold=0.01   # supprime les features avec variance < 0.01
)
model = selector.fit(df_assembled)
df_selected = model.transform(df_assembled)
```

#### UnivariateFeatureSelector — Sélection statistique générique

```python
from pyspark.ml.feature import UnivariateFeatureSelector

# Pour des features continues et une cible continue : ANOVA F-test
selector = UnivariateFeatureSelector(
    featuresCol="features",
    labelCol="label",
    outputCol="selected_features",
    featureType="continuous",
    labelType="continuous",
    selectionMode="numTopFeatures",
    selectionThreshold=10
)
```

---

## 6. Les Pipelines ML

Le Pipeline est le **concept central** de `pyspark.ml`. Il encapsule toute la chaîne de traitement, garantit la reproductibilité et facilite le déploiement.

### 6.1 — Construction d'un Pipeline basique

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression

# Données fictives
data = [
    (0, "chat",  1.5, 2.0, 0),
    (1, "chien", 3.0, 4.0, 1),
    (2, "chat",  2.5, 1.0, 0),
    (3, "lapin", 5.0, 6.0, 1),
]
df = spark.createDataFrame(data, ["id", "animal", "feature1", "feature2", "label"])

# Étape 1 : StringIndexer
indexer = StringIndexer(inputCol="animal", outputCol="animal_idx")

# Étape 2 : Assembler
assembler = VectorAssembler(
    inputCols=["animal_idx", "feature1", "feature2"],
    outputCol="features_raw"
)

# Étape 3 : Scaler
scaler = StandardScaler(inputCol="features_raw", outputCol="features")

# Étape 4 : Modèle
lr = LogisticRegression(featuresCol="features", labelCol="label")

# Construction du Pipeline
pipeline = Pipeline(stages=[indexer, assembler, scaler, lr])
```

### 6.2 — Entraînement du Pipeline

```python
# split train/test
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

# fit() enclenche tout le pipeline sur train_df
pipeline_model = pipeline.fit(train_df)

# transform() applique tout le pipeline sur test_df
predictions = pipeline_model.transform(test_df)
predictions.select("id", "label", "prediction", "probability").show()
```

### 6.3 — Inspecter les étapes du Pipeline

```python
# Accéder aux étapes transformées
stages = pipeline_model.stages

indexer_model = stages[0]    # StringIndexerModel
assembler_obj = stages[1]    # VectorAssembler (pas de model, c'est un Transformer)
scaler_model  = stages[2]    # StandardScalerModel
lr_model      = stages[3]    # LogisticRegressionModel

print(lr_model.coefficients)
print(lr_model.intercept)
```

### 6.4 — Sauvegarde et rechargement du Pipeline complet

```python
# Sauvegarder
pipeline_model.save("/chemin/vers/mon_modele")

# Recharger
from pyspark.ml import PipelineModel
loaded_model = PipelineModel.load("/chemin/vers/mon_modele")

# Prédire directement
new_predictions = loaded_model.transform(new_data_df)
```

> **💡 Production :** Avec ce pattern, le Pipeline rechargé contient **toutes les transformations + le modèle**. Vous pouvez envoyer des données brutes en entrée et obtenir des prédictions en sortie sans aucune transformation manuelle.

---

## 7. Apprentissage Supervisé — Classification

### Dataset de référence pour cette section

```python
from pyspark.ml.feature import VectorAssembler
from sklearn.datasets import make_classification
import pandas as pd

# Génération d'un dataset de classification
X, y = make_classification(n_samples=10000, n_features=10, random_state=42)
pdf = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
pdf["label"] = y.astype(float)

df_class = spark.createDataFrame(pdf)

# Assemblage des features
assembler = VectorAssembler(
    inputCols=[f"f{i}" for i in range(10)],
    outputCol="features"
)
df_class = assembler.transform(df_class)
train_df, test_df = df_class.randomSplit([0.8, 0.2], seed=42)
```

---

### 7.1 Régression Logistique

#### Forme la plus simple

```python
from pyspark.ml.classification import LogisticRegression

lr = LogisticRegression(featuresCol="features", labelCol="label")
lr_model = lr.fit(train_df)
predictions = lr_model.transform(test_df)
predictions.select("label", "prediction", "probability").show(5)
```

#### Ajout de la régularisation

```python
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    regParam=0.01,      # force de régularisation (λ) — plus grand = plus régularisé
    elasticNetParam=0.0 # 0.0 = L2 (Ridge), 1.0 = L1 (Lasso), intermédiaire = ElasticNet
)
```

#### Contrôle de la convergence

```python
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    regParam=0.01,
    maxIter=100,      # nombre max d'itérations
    tol=1e-6          # seuil de convergence
)
```

#### Classification multiclasse

```python
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    family="multinomial"   # "auto" (défaut), "binomial", "multinomial"
)
```

#### Inspection du modèle

```python
lr_model = lr.fit(train_df)

print("Coefficients :", lr_model.coefficients)
print("Intercept    :", lr_model.intercept)

# Historique des métriques pendant l'entraînement
summary = lr_model.summary
print("AUC (train)  :", summary.areaUnderROC)
print("Accuracy     :", summary.accuracy)
```

---

### 7.2 Decision Tree Classifier

#### Forme la plus simple

```python
from pyspark.ml.classification import DecisionTreeClassifier

dt = DecisionTreeClassifier(featuresCol="features", labelCol="label")
dt_model = dt.fit(train_df)
predictions = dt_model.transform(test_df)
```

#### Contrôle de la profondeur et des splits

```python
dt = DecisionTreeClassifier(
    featuresCol="features",
    labelCol="label",
    maxDepth=5,           # profondeur max de l'arbre (défaut: 5)
    minInstancesPerNode=5 # min d'exemples par nœud feuille
)
```

#### Visualisation de l'arbre

```python
print(dt_model.toDebugString)
# Affiche la structure de l'arbre en texte

# Feature importances
print(dt_model.featureImportances)
# SparseVector : importance de chaque feature
```

---

### 7.3 Random Forest Classifier

#### Forme la plus simple

```python
from pyspark.ml.classification import RandomForestClassifier

rf = RandomForestClassifier(featuresCol="features", labelCol="label")
rf_model = rf.fit(train_df)
predictions = rf_model.transform(test_df)
```

#### Ajout du nombre d'arbres et de la profondeur

```python
rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=100,     # nombre d'arbres (défaut: 20)
    maxDepth=10       # profondeur max de chaque arbre
)
```

#### Configuration avancée

```python
rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=200,
    maxDepth=10,
    featureSubsetStrategy="sqrt",  # "auto", "all", "sqrt", "log2", fraction
    subsamplingRate=0.8,           # fraction des données par arbre (bagging)
    seed=42
)
rf_model = rf.fit(train_df)

# Importance des features
print(rf_model.featureImportances)
```

#### Prédiction avec probabilités

```python
predictions = rf_model.transform(test_df)
predictions.select(
    "label",
    "prediction",
    "probability",         # vecteur [P(classe=0), P(classe=1)]
    "rawPrediction"        # log-odds avant softmax
).show(5, truncate=False)
```

---

### 7.4 Gradient Boosted Trees (GBT)

> **Principe :** Contrairement au Random Forest (parallèle), le GBT entraîne des arbres **séquentiellement**, chaque arbre corrigeant les erreurs du précédent. Souvent plus performant, mais plus lent.

#### Forme la plus simple

```python
from pyspark.ml.classification import GBTClassifier

gbt = GBTClassifier(featuresCol="features", labelCol="label")
gbt_model = gbt.fit(train_df)
predictions = gbt_model.transform(test_df)
```

#### Ajout du taux d'apprentissage et des itérations

```python
gbt = GBTClassifier(
    featuresCol="features",
    labelCol="label",
    maxIter=50,          # nombre de boosting rounds
    stepSize=0.1,        # learning rate (défaut: 0.1)
    maxDepth=5
)
```

#### Configuration complète

```python
gbt = GBTClassifier(
    featuresCol="features",
    labelCol="label",
    maxIter=100,
    stepSize=0.05,
    maxDepth=6,
    subsamplingRate=0.8,      # stochastic gradient boosting
    featureSubsetStrategy="sqrt",
    lossType="logistic",      # "logistic" pour classif binaire
    seed=42
)
```

> **⚠️ Limitation actuelle :** GBTClassifier ne supporte que la **classification binaire**. Pour multiclasse, utilisez RandomForest ou LogisticRegression avec `family="multinomial"`.

---

### 7.5 Support Vector Machine (SVM)

```python
from pyspark.ml.classification import LinearSVC

# Étape 1 — SVM linéaire simple
svm = LinearSVC(featuresCol="features", labelCol="label")
svm_model = svm.fit(train_df)
```

```python
# Étape 2 — Avec régularisation et iterations
svm = LinearSVC(
    featuresCol="features",
    labelCol="label",
    regParam=0.1,
    maxIter=100,
    standardization=True   # normalise les features en interne
)
```

---

### 7.6 Naive Bayes

```python
from pyspark.ml.classification import NaiveBayes

# Étape 1 — Naive Bayes multinomial (adapté aux TF ou comptages)
nb = NaiveBayes(
    featuresCol="features",
    labelCol="label",
    modelType="multinomial"   # "multinomial", "bernoulli", "gaussian", "complement"
)
nb_model = nb.fit(train_df)
```

```python
# Étape 2 — Avec lissage (smoothing)
nb = NaiveBayes(
    featuresCol="features",
    labelCol="label",
    modelType="multinomial",
    smoothing=1.0   # lissage de Laplace (défaut: 1.0)
)
```

> **💡 Cas d'usage NLP :** Naive Bayes + TF-IDF est un excellent et rapide classifieur de texte de base (spam detection, sentiment analysis).

---

### 7.7 Multilayer Perceptron (MLP)

```python
from pyspark.ml.classification import MultilayerPerceptronClassifier

# Étape 1 — Réseau simple : 10 inputs → 8 hidden → 2 outputs (binaire)
mlp = MultilayerPerceptronClassifier(
    featuresCol="features",
    labelCol="label",
    layers=[10, 8, 2]   # [taille_entrée, hidden_1, ..., taille_sortie]
)
mlp_model = mlp.fit(train_df)
```

```python
# Étape 2 — Réseau plus profond avec paramètres d'optimisation
mlp = MultilayerPerceptronClassifier(
    featuresCol="features",
    labelCol="label",
    layers=[10, 64, 32, 2],
    maxIter=200,
    blockSize=128,    # taille du mini-batch (défaut: 128)
    stepSize=0.03,    # learning rate
    solver="l-bfgs",  # "l-bfgs" (défaut) ou "gd" (gradient descent)
    seed=42
)
```

> **💡 Quand utiliser MLP ?** Quand les autres algorithmes plafonnent et que les données sont volumineuses. Pour du deep learning vrai, utilisez TensorFlow/PyTorch avec Spark (ex: HorovodRunner ou Ray on Spark).

---

## 8. Apprentissage Supervisé — Régression

### Dataset de référence pour cette section

```python
from sklearn.datasets import make_regression

X_reg, y_reg = make_regression(n_samples=10000, n_features=10, noise=0.1, random_state=42)
pdf_reg = pd.DataFrame(X_reg, columns=[f"f{i}" for i in range(10)])
pdf_reg["label"] = y_reg

df_reg = spark.createDataFrame(pdf_reg)

assembler = VectorAssembler(inputCols=[f"f{i}" for i in range(10)], outputCol="features")
df_reg = assembler.transform(df_reg)
train_reg, test_reg = df_reg.randomSplit([0.8, 0.2], seed=42)
```

---

### 8.1 Régression Linéaire

#### Forme la plus simple

```python
from pyspark.ml.regression import LinearRegression

lr_reg = LinearRegression(featuresCol="features", labelCol="label")
lr_reg_model = lr_reg.fit(train_reg)
predictions = lr_reg_model.transform(test_reg)
predictions.select("label", "prediction").show(5)
```

#### Avec régularisation

```python
lr_reg = LinearRegression(
    featuresCol="features",
    labelCol="label",
    regParam=0.01,
    elasticNetParam=0.5   # 0.5 = mélange L1 et L2 (ElasticNet)
)
```

#### Inspection du modèle

```python
model = lr_reg.fit(train_reg)
summary = model.summary

print(f"R² : {summary.r2:.4f}")
print(f"RMSE : {summary.rootMeanSquaredError:.4f}")
print(f"Coefficients : {model.coefficients}")
print(f"Intercept : {model.intercept}")

# Résidus
summary.residuals.show(5)
```

---

### 8.2 Decision Tree Regressor

```python
from pyspark.ml.regression import DecisionTreeRegressor

# Étape 1
dt_reg = DecisionTreeRegressor(featuresCol="features", labelCol="label")
dt_reg_model = dt_reg.fit(train_reg)
```

```python
# Étape 2 — Contrôle de la complexité
dt_reg = DecisionTreeRegressor(
    featuresCol="features",
    labelCol="label",
    maxDepth=8,
    minInstancesPerNode=10,
    impurity="variance"   # critère de split en régression (seul disponible)
)
```

---

### 8.3 Random Forest Regressor

```python
from pyspark.ml.regression import RandomForestRegressor

rf_reg = RandomForestRegressor(
    featuresCol="features",
    labelCol="label",
    numTrees=100,
    maxDepth=10,
    seed=42
)
rf_reg_model = rf_reg.fit(train_reg)
predictions_reg = rf_reg_model.transform(test_reg)
```

---

### 8.4 GBT Regressor

```python
from pyspark.ml.regression import GBTRegressor

# Étape 1 — Simple
gbt_reg = GBTRegressor(featuresCol="features", labelCol="label")

# Étape 2 — Avec paramètres
gbt_reg = GBTRegressor(
    featuresCol="features",
    labelCol="label",
    maxIter=100,
    stepSize=0.1,
    maxDepth=5,
    lossType="squared",   # "squared" (défaut) ou "absolute"
    subsamplingRate=0.8
)
gbt_reg_model = gbt_reg.fit(train_reg)
```

---

### 8.5 Régression Isotonique

Utile pour des prédictions **monotones** (ex: risque croissant avec l'âge).

```python
from pyspark.ml.regression import IsotonicRegression

# Nécessite une seule feature scalaire
iso = IsotonicRegression(
    featuresCol="feature_single",
    labelCol="label",
    isotonic=True   # True = croissante, False = décroissante
)
iso_model = iso.fit(df_single_feature)
```

---

### 8.6 Survie — AFT Survival Regression

Modèle de **durée de vie** (time-to-event), utile en churn, médecine, maintenance.

```python
from pyspark.ml.regression import AFTSurvivalRegression

# La colonne "censor" : 1.0 si l'événement s'est produit, 0.0 si censuré
aft = AFTSurvivalRegression(
    featuresCol="features",
    labelCol="duration",
    censorCol="censor",
    quantileProbabilities=[0.25, 0.5, 0.75],
    quantilesCol="quantiles"
)
aft_model = aft.fit(train_df_survival)
predictions = aft_model.transform(test_df_survival)
# "prediction" = temps médian prédit, "quantiles" = quartiles
```

---

## 9. Apprentissage Non Supervisé — Clustering

### 9.1 K-Means

#### Forme la plus simple

```python
from pyspark.ml.clustering import KMeans

# Données sans label
data_cluster = [(Vectors.dense([1.0, 2.0]),),
                (Vectors.dense([1.5, 1.8]),),
                (Vectors.dense([8.0, 7.0]),),
                (Vectors.dense([9.0, 8.0]),),]
df_cluster = spark.createDataFrame(data_cluster, ["features"])

kmeans = KMeans(featuresCol="features", k=2)
km_model = kmeans.fit(df_cluster)
predictions = km_model.transform(df_cluster)
predictions.show()
```

#### Ajout de la convergence et du seed

```python
kmeans = KMeans(
    featuresCol="features",
    k=3,
    maxIter=20,
    tol=1e-4,
    initMode="k-means||",   # "random" ou "k-means||" (défaut, plus robuste)
    seed=42
)
```

#### Trouver le bon k — Méthode du coude (Elbow Method)

```python
from pyspark.ml.evaluation import ClusteringEvaluator

costs = []
for k in range(2, 11):
    km = KMeans(featuresCol="features", k=k, seed=42)
    model = km.fit(df_cluster)
    
    # WSSSE (Within Set Sum of Squared Errors)
    wssse = model.summary.trainingCost
    costs.append((k, wssse))
    print(f"k={k} → WSSSE={wssse:.2f}")
```

#### Inspecter les centres de clusters

```python
centers = km_model.clusterCenters()
for i, center in enumerate(centers):
    print(f"Centre du cluster {i}: {center}")
```

---

### 9.2 Bisecting K-Means

> **Principe :** Commence avec 1 cluster, le divise récursivement. Plus rapide que K-Means pour de grands k.

```python
from pyspark.ml.clustering import BisectingKMeans

bkm = BisectingKMeans(
    featuresCol="features",
    k=4,
    maxIter=20,
    minDivisibleClusterSize=1.0   # taille min d'un cluster divisible
)
bkm_model = bkm.fit(df_cluster)
predictions = bkm_model.transform(df_cluster)
print("WSSSE:", bkm_model.summary.trainingCost)
```

---

### 9.3 Gaussian Mixture Model (GMM)

> **Principe :** Assigne des **probabilités d'appartenance** à chaque cluster (soft clustering). Chaque cluster est modélisé par une distribution gaussienne.

```python
from pyspark.ml.clustering import GaussianMixture

gmm = GaussianMixture(
    featuresCol="features",
    k=3,
    maxIter=100,
    tol=0.01,
    seed=42
)
gmm_model = gmm.fit(df_cluster)
predictions = gmm_model.transform(df_cluster)

# "prediction" = cluster le plus probable
# "probability" = vecteur [P(cluster_0), P(cluster_1), P(cluster_2)]
predictions.select("features", "prediction", "probability").show(truncate=False)
```

#### Inspecter les gaussiennes

```python
for i, gaussian in enumerate(gmm_model.gaussiansDF.collect()):
    print(f"Cluster {i}:")
    print(f"  Moyenne  : {gaussian['mean']}")
    print(f"  Covariance: {gaussian['cov']}")
```

---

### 9.4 DBSCAN (via approche distribuée)

> **Note :** DBSCAN natif n'est pas implémenté dans MLlib car difficile à distribuer. L'approche recommandée en production : utiliser des approximations ou des bibliothèques complémentaires comme **spark-rapids-ml** ou partitionner l'espace.

```python
# Approche pragmatique : DBSCAN sur chaque partition via Pandas UDF
from pyspark.sql.functions import pandas_udf, col
from sklearn.cluster import DBSCAN
import pandas as pd
import numpy as np

# On assigne d'abord un bucket spatial (ex: par géohash ou par grille)
# Puis on applique DBSCAN localement sur chaque bucket

@pandas_udf("int")
def dbscan_local(features_series: pd.Series) -> pd.Series:
    X = np.array(features_series.tolist())
    labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
    return pd.Series(labels)

# À utiliser avec groupBy sur une colonne de partition spatiale
```

---

### 9.5 LDA — Latent Dirichlet Allocation

> **LDA** est un modèle génératif pour découvrir des **topics** dans un corpus de textes. Chaque document est une mixture de topics, chaque topic est une distribution sur les mots.

#### Étape 1 — Préparation du corpus

```python
from pyspark.ml.feature import CountVectorizer, StopWordsRemover, Tokenizer

corpus = [
    (0, "spark machine learning distribué big data"),
    (1, "tensorflow pytorch deep learning réseau neurones"),
    (2, "kafka streaming données temps réel pipeline"),
    (3, "spark streaming kafka pipeline données"),
    (4, "machine learning neuronal réseau deep"),
]
df_corpus = spark.createDataFrame(corpus, ["id", "texte"])

tokenizer = Tokenizer(inputCol="texte", outputCol="mots")
cv = CountVectorizer(inputCol="mots", outputCol="features", vocabSize=50)

df_tok = tokenizer.transform(df_corpus)
cv_model = cv.fit(df_tok)
df_tf = cv_model.transform(df_tok)
```

#### Étape 2 — Entraînement du LDA

```python
from pyspark.ml.clustering import LDA

lda = LDA(
    featuresCol="features",
    k=3,           # nombre de topics
    maxIter=10
)
lda_model = lda.fit(df_tf)
```

#### Étape 3 — Inspection des topics

```python
vocab = cv_model.vocabulary

# Topics avec leurs mots-clés
topics = lda_model.describeTopics(maxTermsPerTopic=5)
for row in topics.collect():
    topic_idx = row["topic"]
    term_indices = row["termIndices"]
    term_weights = row["termWeights"]
    mots = [vocab[i] for i in term_indices]
    print(f"\nTopic {topic_idx}:")
    for mot, poids in zip(mots, term_weights):
        print(f"  {mot}: {poids:.4f}")
```

```python
# Distribution des topics par document
doc_topics = lda_model.transform(df_tf)
doc_topics.select("id", "topicDistribution").show(truncate=False)
```

---

## 10. Réduction de Dimensionnalité

### 10.1 PCA

> **PCA (Principal Component Analysis)** réduit la dimensionnalité en trouvant les directions de variance maximale.

#### Étape 1 — PCA simple

```python
from pyspark.ml.feature import PCA

pca = PCA(
    inputCol="features",
    outputCol="pca_features",
    k=3   # nombre de composantes principales à garder
)
pca_model = pca.fit(df_assembled)
df_pca = pca_model.transform(df_assembled)
df_pca.select("pca_features").show(5, truncate=False)
```

#### Étape 2 — Analyser la variance expliquée

```python
# Variance expliquée par chaque composante
explained_variance = pca_model.explainedVariance
for i, var in enumerate(explained_variance):
    print(f"PC{i+1}: {var:.4f} ({var*100:.1f}%)")

# Variance cumulée
cumulative = 0
for i, var in enumerate(explained_variance):
    cumulative += var
    print(f"PC1..PC{i+1}: {cumulative*100:.1f}% de la variance totale")
```

#### Étape 3 — Choisir k automatiquement (95% de variance)

```python
# Entraîner avec toutes les composantes d'abord
pca_full = PCA(inputCol="features", outputCol="tmp", k=10)
pca_full_model = pca_full.fit(df_assembled)

# Trouver le k pour 95% de variance
cumulative = 0
k_optimal = 10
for i, var in enumerate(pca_full_model.explainedVariance):
    cumulative += var
    if cumulative >= 0.95:
        k_optimal = i + 1
        break

print(f"k optimal pour 95% de variance : {k_optimal}")

# Réentraîner avec le bon k
pca_final = PCA(inputCol="features", outputCol="pca_features", k=k_optimal)
pca_final_model = pca_final.fit(df_assembled)
```

---

### 10.2 SVD

SVD (Singular Value Decomposition) est disponible via l'API RDD (pour des matrices distribuées).

```python
from pyspark.mllib.linalg.distributed import RowMatrix
from pyspark.mllib.linalg import Vectors as MLlibVectors

# Convertir DataFrame → RDD de Vectors (API mllib)
rdd_vectors = df_assembled.select("features").rdd \
    .map(lambda row: MLlibVectors.dense(row.features.toArray()))

matrix = RowMatrix(rdd_vectors)

# SVD : garder les 5 valeurs singulières principales
svd = matrix.computeSVD(k=5, computeU=True)

print("Valeurs singulières :", svd.s)
print("Matrice V (5x10)    :", svd.V)
```

---

## 11. Systèmes de Recommandation — ALS

> **ALS (Alternating Least Squares)** est l'algorithme de **collaborative filtering** distribué de MLlib. Il factorise la matrice utilisateur-item en deux matrices latentes.

### 11.1 — Données de base

```python
# Données : (userId, itemId, rating)
ratings_data = [
    (1, 101, 5.0), (1, 102, 3.0), (1, 103, 2.5),
    (2, 101, 2.0), (2, 104, 4.0), (2, 105, 4.5),
    (3, 103, 1.0), (3, 104, 3.5), (3, 106, 5.0),
    (4, 102, 5.0), (4, 105, 2.0), (4, 106, 4.0),
]
df_ratings = spark.createDataFrame(ratings_data, ["userId", "itemId", "rating"])
```

### 11.2 — Entraînement ALS simple

```python
from pyspark.ml.recommendation import ALS

als = ALS(
    userCol="userId",
    itemCol="itemId",
    ratingCol="rating"
)
als_model = als.fit(df_ratings)
```

### 11.3 — Paramètres importants

```python
als = ALS(
    userCol="userId",
    itemCol="itemId",
    ratingCol="rating",
    rank=10,             # dimension des facteurs latents (défaut: 10)
    maxIter=10,          # nombre d'itérations ALS
    regParam=0.1,        # régularisation
    coldStartStrategy="drop",  # "nan" ou "drop" — gère les users/items inconnus
    implicitPrefs=False  # True pour des données implicites (clics, vues)
)
als_model = als.fit(df_ratings)
```

### 11.4 — Prédictions et recommandations

```python
# Prédire les ratings pour des paires (user, item)
test_pairs = spark.createDataFrame([(1, 104), (2, 103)], ["userId", "itemId"])
predictions = als_model.transform(test_pairs)
predictions.show()

# Recommander les N meilleurs items pour chaque utilisateur
user_recs = als_model.recommendForAllUsers(numItems=5)
user_recs.show(truncate=False)

# Recommander les N meilleurs utilisateurs pour chaque item
item_recs = als_model.recommendForAllItems(numUsers=3)
item_recs.show(truncate=False)
```

### 11.5 — Recommandations pour un sous-ensemble

```python
# Recommandations pour des users spécifiques uniquement
specific_users = df_ratings.select("userId").distinct().limit(2)
user_subset_recs = als_model.recommendForUserSubset(specific_users, numItems=5)
user_subset_recs.show(truncate=False)
```

### 11.6 — ALS en mode implicite (données comportementales)

```python
als_implicit = ALS(
    userCol="userId",
    itemCol="itemId",
    ratingCol="count",        # nombre de clics, vues, achats
    implicitPrefs=True,       # active le mode implicite
    alpha=40.0,               # contrôle la confiance (défaut: 1.0)
    rank=50,
    maxIter=15
)
```

---

## 12. Évaluation des Modèles

### 12.1 Métriques de Classification

#### BinaryClassificationEvaluator

```python
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# Étape 1 — AUC-ROC
evaluator_auc = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction"
)
auc = evaluator_auc.evaluate(predictions)
print(f"AUC-ROC : {auc:.4f}")
```

```python
# Étape 2 — AUC-PR (Area Under Precision-Recall curve)
evaluator_aupr = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"   # "areaUnderROC" (défaut) ou "areaUnderPR"
)
aupr = evaluator_aupr.evaluate(predictions)
print(f"AUC-PR : {aupr:.4f}")
```

#### MulticlassClassificationEvaluator

```python
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Accuracy
evaluator_acc = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)
print(f"Accuracy : {evaluator_acc.evaluate(predictions):.4f}")
```

```python
# F1-score
evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

# Autres métriques disponibles :
# "weightedPrecision", "weightedRecall", "weightedFMeasure",
# "weightedTruePositiveRate", "weightedFalsePositiveRate",
# "accuracy", "hammingLoss", "logLoss"
```

#### Matrice de Confusion (calcul manuel)

```python
# MLlib n'a pas de matrice de confusion native — calcul SQL
confusion = predictions.groupBy("label", "prediction").count()
confusion.orderBy("label", "prediction").show()
```

---

### 12.2 Métriques de Régression

```python
from pyspark.ml.evaluation import RegressionEvaluator

# RMSE
evaluator_rmse = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="rmse"
)
print(f"RMSE : {evaluator_rmse.evaluate(predictions_reg):.4f}")
```

```python
# Toutes les métriques disponibles
for metric in ["rmse", "mse", "mae", "r2", "var"]:
    ev = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName=metric)
    print(f"{metric.upper():5s} : {ev.evaluate(predictions_reg):.4f}")

# rmse : Root Mean Squared Error
# mse  : Mean Squared Error
# mae  : Mean Absolute Error
# r2   : R² (coefficient de détermination)
# var  : Explained Variance
```

---

### 12.3 Métriques de Clustering

```python
from pyspark.ml.evaluation import ClusteringEvaluator

# Silhouette Score (entre -1 et 1, plus proche de 1 = meilleur)
evaluator_sil = ClusteringEvaluator(
    featuresCol="features",
    predictionCol="prediction",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"   # "squaredEuclidean" ou "cosine"
)
silhouette = evaluator_sil.evaluate(km_predictions)
print(f"Silhouette : {silhouette:.4f}")
```

---

## 13. Tuning des Hyperparamètres

### 13.1 CrossValidator

> **K-Fold Cross Validation** : divise les données en k plis, entraîne sur k-1 et évalue sur 1, répète k fois.

#### Étape 1 — Grille de paramètres simple

```python
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

lr = LogisticRegression(featuresCol="features", labelCol="label")

# Grille avec un seul paramètre
param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.01, 0.1, 1.0]) \
    .build()

evaluator = BinaryClassificationEvaluator(labelCol="label")

cv = CrossValidator(
    estimator=lr,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=3
)

cv_model = cv.fit(train_df)
best_model = cv_model.bestModel
print("Meilleur regParam:", best_model._java_obj.getRegParam())
```

#### Étape 2 — Grille multi-paramètres

```python
param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.001, 0.01, 0.1]) \
    .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
    .addGrid(lr.maxIter, [50, 100]) \
    .build()

# Nombre de modèles entraînés = 3 × 3 × 2 × numFolds = 54 modèles
print(f"Nombre de modèles : {len(param_grid)}")
```

#### Étape 3 — CrossValidator sur un Pipeline complet

```python
pipeline = Pipeline(stages=[indexer, assembler, scaler, lr])

param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.01, 0.1]) \
    .addGrid(lr.maxIter, [50, 100]) \
    .build()

cv = CrossValidator(
    estimator=pipeline,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=5,
    parallelism=4   # nombre de modèles entraînés en parallèle
)

cv_model = cv.fit(train_df)
predictions = cv_model.transform(test_df)
```

> **⚠️ Big Data Alert :** CrossValidator peut être **très coûteux**. Avec 100 combinaisons × 5 folds = 500 entraînements. Utilisez `parallelism` pour tirer parti du cluster.

---

### 13.2 TrainValidationSplit

> Plus rapide que CrossValidator : entraîne une seule fois par configuration (80% train / 20% validation).

```python
from pyspark.ml.tuning import TrainValidationSplit

tvs = TrainValidationSplit(
    estimator=lr,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    trainRatio=0.8,   # 80% train, 20% validation
    parallelism=4
)

tvs_model = tvs.fit(train_df)
best_lr = tvs_model.bestModel

# Scores de validation pour chaque combinaison
for params, metric in zip(param_grid, tvs_model.validationMetrics):
    print(f"Params: {params} → Metric: {metric:.4f}")
```

---

## 14. MLlib en Production — Sauvegarde et Chargement de Modèles

### 14.1 — Sauvegarde d'un modèle simple

```python
# Sauvegarde sur le système de fichiers local ou HDFS/S3
rf_model.save("/data/models/random_forest_v1")

# Sauvegarde sur S3
rf_model.save("s3://mon-bucket/models/random_forest_v1")

# Sauvegarde sur HDFS
rf_model.save("hdfs:///user/data/models/random_forest_v1")
```

### 14.2 — Chargement selon le type

```python
from pyspark.ml.classification import RandomForestClassificationModel

# Chargement du modèle de type spécifique
loaded_rf = RandomForestClassificationModel.load("/data/models/random_forest_v1")
new_predictions = loaded_rf.transform(new_test_df)
```

### 14.3 — Sauvegarde et chargement d'un PipelineModel

```python
# Sauvegarder tout le pipeline
pipeline_model.save("/data/models/full_pipeline_v1")

# Recharger sans connaître les types individuels
from pyspark.ml import PipelineModel
loaded_pipeline = PipelineModel.load("/data/models/full_pipeline_v1")

# Prédire directement sur des données brutes
raw_predictions = loaded_pipeline.transform(raw_new_data)
```

### 14.4 — MLWriter et MLReader pour le contrôle fin

```python
# Surcharge si le modèle existe déjà
rf_model.write().overwrite().save("/data/models/rf_v2")

# Sauvegarder les métadonnées supplémentaires
rf_model.write() \
    .option("note", "Modèle entraîné le 2024-01-15") \
    .save("/data/models/rf_v3")
```

### 14.5 — Versioning avec MLflow (pattern production)

```python
import mlflow
import mlflow.spark

with mlflow.start_run():
    rf = RandomForestClassifier(numTrees=100, maxDepth=10, seed=42)
    rf_model = rf.fit(train_df)
    
    # Logger les métriques
    auc = evaluator_auc.evaluate(rf_model.transform(test_df))
    mlflow.log_metric("auc", auc)
    mlflow.log_param("numTrees", 100)
    
    # Enregistrer le modèle Spark
    mlflow.spark.log_model(rf_model, "model")
```

---

## 15. MLlib + Streaming — Structured Streaming

> **Pattern :** Entraîner un modèle en batch sur des données historiques, puis appliquer ce modèle en temps réel sur un stream.

### 15.1 — Scoring en temps réel sur un stream Kafka

```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.types import StructType, FloatType, IntegerType
from pyspark.ml import PipelineModel

spark = SparkSession.builder \
    .appName("MLlib-Streaming-Scoring") \
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0") \
    .getOrCreate()

# 1. Charger le modèle pré-entraîné
model = PipelineModel.load("/data/models/full_pipeline_v1")

# 2. Définir le schéma du message Kafka
schema = StructType() \
    .add("feature1", FloatType()) \
    .add("feature2", FloatType()) \
    .add("feature3", FloatType()) \
    .add("customer_id", IntegerType())

# 3. Lire le stream Kafka
stream_df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "transactions") \
    .load()

# 4. Parser les messages JSON
parsed_df = stream_df \
    .select(from_json(col("value").cast("string"), schema).alias("data")) \
    .select("data.*")

# 5. Appliquer le modèle MLlib en streaming
scored_df = model.transform(parsed_df)

# 6. Écrire les prédictions en temps réel
query = scored_df \
    .select("customer_id", "prediction", "probability") \
    .writeStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("topic", "predictions") \
    .option("checkpointLocation", "/checkpoints/scoring") \
    .start()

query.awaitTermination()
```

> **💡 Key Insight :** Le modèle MLlib est **stateless** (pas d'état entre les microbatches). Il s'applique indépendamment sur chaque microbatch comme sur un DataFrame normal. C'est ce qui rend l'intégration aussi naturelle.

### 15.2 — Foreground Scoring avec watermark

```python
from pyspark.sql.functions import window, to_timestamp

# Ajouter un timestamp et une fenêtre glissante
stream_with_ts = parsed_df \
    .withColumn("event_time", to_timestamp(col("event_timestamp"))) \
    .withWatermark("event_time", "10 minutes")

# Agréger avant le scoring (ex: features rolling window)
aggregated = stream_with_ts \
    .groupBy(
        "customer_id",
        window("event_time", "5 minutes", "1 minute")
    ) \
    .agg({"amount": "sum", "count": "count"}) \
    .withColumnRenamed("sum(amount)", "total_amount") \
    .withColumnRenamed("count(1)", "transaction_count")
```

---

## 16. Bonnes Pratiques Big Data avec MLlib

### 16.1 — Partitionnement des données

```python
# TOUJOURS vérifier le nombre de partitions avant l'entraînement
print("Nombre de partitions:", train_df.rdd.getNumPartitions())

# Repartitionner si trop peu (sous-utilisation du cluster)
train_df = train_df.repartition(200)

# Ou repartitionner par colonne stratégique
train_df = train_df.repartition(200, "label")

# Après un filter, coalescer pour éviter les petites partitions
filtered_df = large_df.filter(col("score") > 0.8).coalesce(50)
```

### 16.2 — Caching stratégique

```python
# Mettre en cache le DataFrame transformé avant l'entraînement
# (évite de recalculer les transformations à chaque passe du modèle)

train_df_assembled = assembler.transform(train_df)
train_df_assembled.cache()
train_df_assembled.count()  # force le calcul du cache

# Entraîner le modèle (plusieurs passes sur les données)
model = rf.fit(train_df_assembled)

# Libérer le cache après usage
train_df_assembled.unpersist()
```

### 16.3 — Niveaux de persistance

```python
from pyspark import StorageLevel

# MEMORY_AND_DISK : si données trop grandes pour RAM → spill sur disque
train_df_assembled.persist(StorageLevel.MEMORY_AND_DISK)

# DISK_ONLY : pour très gros datasets
train_df_assembled.persist(StorageLevel.DISK_ONLY)

# MEMORY_ONLY_SER : sérialisé en mémoire (moins de RAM, plus de CPU)
train_df_assembled.persist(StorageLevel.MEMORY_ONLY_SER)
```

### 16.4 — Gestion des données déséquilibrées (Class Imbalance)

```python
from pyspark.sql.functions import col, count, when

# 1. Analyser la distribution des classes
class_counts = train_df.groupBy("label").count()
class_counts.show()

# 2. Calculer les poids par classe
total = train_df.count()
n_classes = 2
class_0_count = train_df.filter(col("label") == 0).count()
class_1_count = train_df.filter(col("label") == 1).count()

weight_0 = total / (n_classes * class_0_count)
weight_1 = total / (n_classes * class_1_count)

# 3. Ajouter la colonne de poids
train_df_weighted = train_df.withColumn(
    "classWeight",
    when(col("label") == 0, weight_0).otherwise(weight_1)
)

# 4. Entraîner avec les poids
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    weightCol="classWeight"
)
```

### 16.5 — Optimisation des Shuffles

```python
# Régler spark.sql.shuffle.partitions selon le volume
spark.conf.set("spark.sql.shuffle.partitions", "500")  # gros volume

# Adaptive Query Execution (Spark 3.x) — laisse Spark optimiser
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
```

### 16.6 — Broadcast pour les petits DataFrames dans les joins

```python
from pyspark.sql.functions import broadcast

# Si un des DataFrames est petit (< quelques centaines de MB)
result = large_df.join(broadcast(small_lookup_df), "id")
```

### 16.7 — Éviter les UDFs Python quand possible

```python
# ❌ Lent : UDF Python (sort du JVM, sérialisation)
from pyspark.sql.functions import udf
from pyspark.sql.types import DoubleType

@udf(DoubleType())
def my_transform(x):
    return x * 2.0

df.withColumn("result", my_transform(col("value")))

# ✅ Rapide : fonctions Spark natives (restent dans JVM)
from pyspark.sql.functions import col
df.withColumn("result", col("value") * 2.0)

# ✅ Acceptable pour du ML : Pandas UDF (Arrow, vectorisé)
from pyspark.sql.functions import pandas_udf
import pandas as pd

@pandas_udf(DoubleType())
def fast_transform(series: pd.Series) -> pd.Series:
    return series * 2.0
```

---

## 17. Patterns Avancés et Cas Réels

### 17.1 — Pipeline complet : Détection de fraude

```python
from pyspark.ml.feature import (
    StringIndexer, VectorAssembler, StandardScaler,
    Bucketizer, OneHotEncoder
)
from pyspark.ml.classification import GBTClassifier
from pyspark.ml import Pipeline
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# --- Données ---
# Colonnes : montant, heure, type_transaction (str), pays (str), is_fraud (label)

# Étape 1 : Encodage des catégorielles
type_indexer = StringIndexer(inputCol="type_transaction", outputCol="type_idx", handleInvalid="keep")
pays_indexer  = StringIndexer(inputCol="pays",             outputCol="pays_idx",  handleInvalid="keep")

type_ohe = OneHotEncoder(inputCol="type_idx", outputCol="type_ohe")
pays_ohe  = OneHotEncoder(inputCol="pays_idx", outputCol="pays_ohe")

# Étape 2 : Discrétisation du montant
bucketizer = Bucketizer(
    inputCol="montant",
    outputCol="montant_bucket",
    splits=[0, 100, 500, 1000, 5000, float("inf")]
)

# Étape 3 : Assemblage
assembler = VectorAssembler(
    inputCols=["type_ohe", "pays_ohe", "montant_bucket", "heure"],
    outputCol="features_raw"
)

# Étape 4 : Normalisation
scaler = StandardScaler(inputCol="features_raw", outputCol="features")

# Étape 5 : Modèle
gbt = GBTClassifier(featuresCol="features", labelCol="is_fraud")

# Pipeline
fraud_pipeline = Pipeline(stages=[
    type_indexer, pays_indexer,
    type_ohe, pays_ohe,
    bucketizer, assembler, scaler,
    gbt
])

# Tuning
param_grid = ParamGridBuilder() \
    .addGrid(gbt.maxIter, [50, 100]) \
    .addGrid(gbt.stepSize, [0.05, 0.1]) \
    .build()

evaluator = BinaryClassificationEvaluator(labelCol="is_fraud", metricName="areaUnderPR")

cv = CrossValidator(
    estimator=fraud_pipeline,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=5,
    parallelism=4
)

best_fraud_model = cv.fit(train_fraud_df)
best_fraud_model.save("/models/fraud_detection_v1")
```

---

### 17.2 — Pipeline NLP : Classification de texte

```python
from pyspark.ml.feature import (
    Tokenizer, StopWordsRemover,
    CountVectorizer, IDF, VectorAssembler
)
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml import Pipeline

# Données : (texte, label) — ex: classification de sentiment
# label : 0 = négatif, 1 = positif

# Étape 1 : Tokenisation
tokenizer = Tokenizer(inputCol="texte", outputCol="tokens")

# Étape 2 : Suppression stop words
remover = StopWordsRemover(
    inputCol="tokens",
    outputCol="tokens_clean",
    stopWords=StopWordsRemover.loadDefaultStopWords("french")
)

# Étape 3 : TF
cv = CountVectorizer(
    inputCol="tokens_clean",
    outputCol="tf",
    vocabSize=20000,
    minDF=3.0
)

# Étape 4 : IDF
idf = IDF(inputCol="tf", outputCol="tfidf", minDocFreq=3)

# Étape 5 : Modèle
lr = LogisticRegression(
    featuresCol="tfidf",
    labelCol="label",
    regParam=0.01,
    maxIter=100
)

nlp_pipeline = Pipeline(stages=[tokenizer, remover, cv, idf, lr])
nlp_model = nlp_pipeline.fit(train_nlp_df)

# Test
predictions = nlp_model.transform(test_nlp_df)
```

---

### 17.3 — Recommandation + Feature Store Pattern

```python
# Pattern : combiner ALS + features utilisateur pour une recommandation enrichie

# Étape 1 : Entraîner ALS
als_model = ALS(
    userCol="userId", itemCol="itemId", ratingCol="rating",
    rank=50, maxIter=15, coldStartStrategy="drop"
).fit(df_ratings)

# Étape 2 : Extraire les facteurs utilisateurs et items
user_factors = als_model.userFactors   # DataFrame : id, features (liste de floats)
item_factors = als_model.itemFactors

# Étape 3 : Convertir en vecteurs pour clustering
from pyspark.sql.functions import col
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql.functions import udf

list_to_vector = udf(lambda l: Vectors.dense(l), VectorUDT())

user_vectors = user_factors.withColumn(
    "user_embedding",
    list_to_vector(col("features"))
)

# Étape 4 : Clustériser les utilisateurs par comportement
km_users = KMeans(featuresCol="user_embedding", k=10, seed=42)
user_clusters = km_users.fit(user_vectors).transform(user_vectors)
user_clusters.select("id", "prediction").show()
# → Segmentation utilisateurs basée sur leurs préférences ML
```

---

### 17.4 — Corrélations et Statistiques (pyspark.ml.stat)

```python
from pyspark.ml.stat import Correlation, ChiSquareTest

# Matrice de corrélation de Pearson
pearson_matrix = Correlation.corr(df_assembled, "features", method="pearson")
corr_array = pearson_matrix.collect()[0][0].toArray()
print("Matrice de corrélation :\n", corr_array)

# Corrélation de Spearman
spearman_matrix = Correlation.corr(df_assembled, "features", method="spearman")
```

```python
# Test du Chi-2 : indépendance entre features catégorielles et label
chi2_result = ChiSquareTest.test(df_labeled, "features", "label")
chi2_result.select("pValues", "statistics", "degreesOfFreedom").show()
# p-values < 0.05 → feature corrélée avec le label
```

```python
# Résumé des statistiques descriptives
from pyspark.ml.stat import Summarizer
from pyspark.ml.stat import Summarizer

summary = df_assembled.select(
    Summarizer.mean(col("features")).alias("mean"),
    Summarizer.std(col("features")).alias("std"),
    Summarizer.min(col("features")).alias("min"),
    Summarizer.max(col("features")).alias("max"),
    Summarizer.count(col("features")).alias("count")
)
summary.show(truncate=False)
```

---

### 17.5 — Custom Transformer (étendre MLlib)

```python
from pyspark.ml import Transformer
from pyspark.ml.param.shared import HasInputCol, HasOutputCol, Param, Params
from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable
from pyspark.sql.functions import col, log1p
from pyspark.sql import DataFrame

class LogTransformer(Transformer, HasInputCol, HasOutputCol,
                     DefaultParamsReadable, DefaultParamsWritable):
    """Applique log(1+x) sur une colonne numérique."""
    
    def __init__(self, inputCol=None, outputCol=None):
        super().__init__()
        self._set(inputCol=inputCol, outputCol=outputCol)
    
    def _transform(self, dataset: DataFrame) -> DataFrame:
        return dataset.withColumn(
            self.getOutputCol(),
            log1p(col(self.getInputCol()))
        )

# Utilisation dans un Pipeline comme un Transformer natif
log_tf = LogTransformer(inputCol="montant", outputCol="log_montant")
pipeline = Pipeline(stages=[log_tf, assembler, scaler, lr])
```

---

## 18. Récapitulatif des APIs MLlib

### Tableau de référence — Algorithmes

| Catégorie | Algorithme | Classe PySpark | Remarques |
|-----------|-----------|----------------|-----------|
| **Classification** | Régression Logistique | `LogisticRegression` | Binaire + Multiclasse |
| | Decision Tree | `DecisionTreeClassifier` | Interprétable |
| | Random Forest | `RandomForestClassifier` | Robuste, parallèle |
| | GBT | `GBTClassifier` | Binaire seulement |
| | SVM | `LinearSVC` | Linéaire |
| | Naive Bayes | `NaiveBayes` | Texte, multinomial |
| | MLP | `MultilayerPerceptronClassifier` | Réseau de neurones |
| **Régression** | Linéaire | `LinearRegression` | L1/L2/ElasticNet |
| | Decision Tree | `DecisionTreeRegressor` | |
| | Random Forest | `RandomForestRegressor` | |
| | GBT | `GBTRegressor` | Squared/Absolute loss |
| | Isotonique | `IsotonicRegression` | Contrainte monotone |
| | Survie | `AFTSurvivalRegression` | Time-to-event |
| **Clustering** | K-Means | `KMeans` | Classique |
| | Bisecting K-Means | `BisectingKMeans` | Hiérarchique |
| | GMM | `GaussianMixture` | Soft clustering |
| | LDA | `LDA` | Topic Modeling |
| **Recommandation** | ALS | `ALS` | Collaborative Filtering |
| **Réduction** | PCA | `PCA` | Analyse en composantes |

### Tableau de référence — Feature Engineering

| Transformation | Classe | Estimator ? |
|---------------|--------|-------------|
| Assemblage colonnes | `VectorAssembler` | Non (Transformer) |
| Normalisation z-score | `StandardScaler` | Oui |
| Normalisation [0,1] | `MinMaxScaler` | Oui |
| Normalisation L2 | `Normalizer` | Non |
| Encodage label | `StringIndexer` | Oui |
| One-Hot Encoding | `OneHotEncoder` | Oui |
| Discrétisation | `Bucketizer` | Non |
| Discrétisation quantiles | `QuantileDiscretizer` | Oui |
| Tokenisation | `Tokenizer` | Non |
| Stop Words | `StopWordsRemover` | Non |
| TF par hashing | `HashingTF` | Non |
| TF avec vocabulaire | `CountVectorizer` | Oui |
| IDF | `IDF` | Oui |
| Embeddings | `Word2Vec` | Oui |
| Sélection Chi-2 | `ChiSqSelector` | Oui |
| PCA | `PCA` | Oui |

---

## 🏁 Conclusion et Checklist Production

Avant de déployer un modèle MLlib en production, vérifiez :

- [ ] Toutes les transformations sont dans un **Pipeline** (reproductibilité)
- [ ] Le Pipeline est sauvegardé et rechargeable (`save` / `load`)
- [ ] Les hyperparamètres ont été tunés via **CrossValidator** ou **TrainValidationSplit**
- [ ] Les données déséquilibrées sont gérées (poids, SMOTE, seuil de décision)
- [ ] Le modèle est évalué sur un **test set** jamais vu pendant le tuning
- [ ] Les métriques métier (et pas juste accuracy) sont validées
- [ ] Le cache est géré proprement (`cache()` / `unpersist()`)
- [ ] Les partitions sont configurées (`repartition`, `shuffle.partitions`)
- [ ] `handleInvalid` est configuré sur tous les StringIndexers en production
- [ ] `coldStartStrategy="drop"` est activé sur ALS
- [ ] Le versioning du modèle est en place (MLflow ou autre)
- [ ] Le scoring en streaming est testé avec des données hors distribution

---

> **📌 Note finale :** MLlib évolue rapidement avec Spark. Gardez un œil sur les [Release Notes Spark](https://spark.apache.org/releases/) et privilégiez toujours `pyspark.ml` (DataFrame-based API). Depuis Spark 3.4, l'intégration avec **Pandas API on Spark** (`pyspark.pandas`) permet aussi d'utiliser des modèles scikit-learn de manière distribuée via des patterns hybrides — une piste excellente pour les cas où MLlib n'a pas l'algorithme exact dont vous avez besoin.
