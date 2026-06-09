# 📘 Documentation Pédagogique — PySpark MLlib API RDD
> **Auteur pédagogique :** Data Engineer Senior | 15+ ans d'expérience Big Data & Apache Spark  
> **Module ciblé :** `pyspark.mllib` — API historique basée sur les RDDs  
> **Version Spark :** Apache Spark 3.x (mllib toujours disponible, maintenance mode)  
> **Prérequis :** Maîtrise des RDDs PySpark et des DataFrames

---

## ⚠️ Positionnement de cette API — À lire absolument

`pyspark.mllib` est l'**API originelle** de MLlib, conçue autour des **RDDs**. Elle est en **maintenance mode** depuis Spark 2.0 : plus de nouvelles fonctionnalités, mais elle reste **stable, fonctionnelle et largement utilisée** dans des systèmes legacy et des cas où le contrôle bas-niveau sur les données est nécessaire.

### Pourquoi apprendre `pyspark.mllib` malgré tout ?

- Comprendre les **fondements distribués** du ML (comment ça marche vraiment)
- Travailler sur des **codebases existantes** qui l'utilisent
- Certains algorithmes (`PowerIterationClustering`, `PrefixSpan`, `FPGrowth`) **n'existent que dans mllib**
- La **flexibilité des RDDs** pour des transformations ML non standard
- Comprendre le **lien direct** entre RDD et calcul distribué ML

### Différences fondamentales avec `pyspark.ml`

| Aspect | `pyspark.mllib` (RDD) | `pyspark.ml` (DataFrame) |
|--------|----------------------|--------------------------|
| Structure de données | `RDD[LabeledPoint]` | `DataFrame` avec colonnes |
| Pipeline | Manuel (étape par étape) | `Pipeline` objet |
| API | Méthodes statiques de classe | Estimator / Transformer |
| Optimisation | Moins optimisé (pas de Catalyst) | Optimisé par Catalyst + Tungsten |
| Statut | Maintenance mode | Active, recommandée |
| Flexibilité bas-niveau | ✅ Haute | Limitée |

---

## 📑 Table des Matières

1. [Initialisation et Contexte RDD pour MLlib](#1-initialisation-et-contexte-rdd-pour-mllib)
2. [Types de Données Fondamentaux](#2-types-de-données-fondamentaux)
   - 2.1 [Vectors (Dense et Sparse)](#21-vectors-dense-et-sparse)
   - 2.2 [LabeledPoint — La brique de base](#22-labeledpoint--la-brique-de-base)
   - 2.3 [Rating — Pour la recommandation](#23-rating--pour-la-recommandation)
3. [Statistiques Descriptives Distribuées](#3-statistiques-descriptives-distribuées)
   - 3.1 [Statistics.colStats](#31-statisticscolstats)
   - 3.2 [Corrélations](#32-corrélations)
   - 3.3 [Tests statistiques](#33-tests-statistiques)
   - 3.4 [Échantillonnage stratifié](#34-échantillonnage-stratifié)
4. [Feature Engineering sur RDDs](#4-feature-engineering-sur-rdds)
   - 4.1 [HashingTF](#41-hashingtf)
   - 4.2 [IDF](#42-idf)
   - 4.3 [Word2Vec](#43-word2vec)
   - 4.4 [StandardScaler](#44-standardscaler)
   - 4.5 [Normalizer](#45-normalizer)
   - 4.6 [ChiSqSelector](#46-chisqselector)
   - 4.7 [ElementwiseProduct](#47-elementwiseproduct)
5. [Classification](#5-classification)
   - 5.1 [Régression Logistique](#51-régression-logistique)
   - 5.2 [SVM — Support Vector Machine](#52-svm--support-vector-machine)
   - 5.3 [Naive Bayes](#53-naive-bayes)
   - 5.4 [Decision Tree](#54-decision-tree)
   - 5.5 [Random Forest](#55-random-forest)
   - 5.6 [Gradient Boosted Trees](#56-gradient-boosted-trees)
6. [Régression](#6-régression)
   - 6.1 [Régression Linéaire](#61-régression-linéaire)
   - 6.2 [Ridge Regression](#62-ridge-regression)
   - 6.3 [Lasso](#63-lasso)
   - 6.4 [Decision Tree Regressor](#64-decision-tree-regressor)
   - 6.5 [Random Forest Regressor](#65-random-forest-regressor)
   - 6.6 [GBT Regressor](#66-gbt-regressor)
   - 6.7 [Isotonic Regression](#67-isotonic-regression)
7. [Clustering](#7-clustering)
   - 7.1 [K-Means](#71-k-means)
   - 7.2 [Gaussian Mixture Model](#72-gaussian-mixture-model)
   - 7.3 [Power Iteration Clustering](#73-power-iteration-clustering)
   - 7.4 [LDA — Topic Modeling](#74-lda--topic-modeling)
   - 7.5 [Streaming K-Means](#75-streaming-k-means)
8. [Réduction de Dimensionnalité](#8-réduction-de-dimensionnalité)
   - 8.1 [SVD — Singular Value Decomposition](#81-svd--singular-value-decomposition)
   - 8.2 [PCA](#82-pca)
9. [Systèmes de Recommandation — ALS](#9-systèmes-de-recommandation--als)
10. [Frequent Pattern Mining](#10-frequent-pattern-mining)
    - 10.1 [FP-Growth](#101-fp-growth)
    - 10.2 [PrefixSpan](#102-prefixspan)
11. [Évaluation des Modèles](#11-évaluation-des-modèles)
    - 11.1 [BinaryClassificationMetrics](#111-binaryclassificationmetrics)
    - 11.2 [MulticlassMetrics](#112-multiclassmetrics)
    - 11.3 [RegressionMetrics](#113-regressionmetrics)
    - 11.4 [RankingMetrics](#114-rankingmetrics)
12. [Chargement de Données — MLUtils](#12-chargement-de-données--mlutils)
13. [Sauvegarde et Chargement des Modèles](#13-sauvegarde-et-chargement-des-modèles)
14. [Matrices Distribuées](#14-matrices-distribuées)
    - 14.1 [RowMatrix](#141-rowmatrix)
    - 14.2 [IndexedRowMatrix](#142-indexedrowmatrix)
    - 14.3 [CoordinateMatrix](#143-coordinatematrix)
    - 14.4 [BlockMatrix](#144-blockmatrix)
15. [Patterns et Bonnes Pratiques RDD + MLlib](#15-patterns-et-bonnes-pratiques-rdd--mllib)
16. [Interopérabilité mllib ↔ ml (DataFrame)](#16-interopérabilité-mllib--ml-dataframe)

---

## 1. Initialisation et Contexte RDD pour MLlib

L'API `pyspark.mllib` fonctionne avec le **SparkContext** (`sc`), qui est la porte d'entrée vers les RDDs.

### Initialisation minimale

```python
from pyspark import SparkContext, SparkConf

conf = SparkConf().setAppName("MLlib-RDD-Demo")
sc = SparkContext(conf=conf)
```

### Avec SparkSession (recommandé même pour les RDDs)

La `SparkSession` expose le `SparkContext` via `.sparkContext`.  
C'est la façon moderne d'initialiser Spark même quand on travaille avec les RDDs.

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("MLlib-RDD") \
    .getOrCreate()

sc = spark.sparkContext   # ← accès au SparkContext
```

### Configuration orientée ML et RDD

```python
spark = SparkSession.builder \
    .appName("MLlib-RDD") \
    .config("spark.executor.memory", "8g") \
    .config("spark.executor.cores", "4") \
    .config("spark.default.parallelism", "200") \
    .getOrCreate()

sc = spark.sparkContext
```

> **💡 `default.parallelism` vs `sql.shuffle.partitions` :**  
> Pour les RDDs, c'est `spark.default.parallelism` qui contrôle le niveau de parallélisme par défaut (pas `sql.shuffle.partitions`, qui est réservé aux DataFrames/SQL).

---

## 2. Types de Données Fondamentaux

### 2.1 Vectors (Dense et Sparse)

Les vecteurs de `pyspark.mllib.linalg` sont la **représentation numérique** de toutes les features. Ils diffèrent de ceux de `pyspark.ml.linalg` : ce sont des classes distinctes.

#### DenseVector

```python
from pyspark.mllib.linalg import Vectors

v = Vectors.dense([1.0, 2.0, 3.0])
print(v)          # [1.0,2.0,3.0]
print(v[0])       # 1.0
print(v.size)     # 3
print(v.toArray()) # array([1., 2., 3.])
```

#### SparseVector

Utilisé quand la plupart des valeurs sont nulles (NLP, one-hot sur de grands vocabulaires).

```python
# SparseVector(taille_totale, {index: valeur})
v_sparse = Vectors.sparse(1000, {5: 1.5, 42: 3.0, 999: 2.0})
print(v_sparse)
# (1000,[5,42,999],[1.5,3.0,2.0])
```

```python
# Forme alternative avec listes parallèles
v_sparse = Vectors.sparse(1000, [5, 42, 999], [1.5, 3.0, 2.0])
```

#### Conversion entre les deux

```python
# Dense → Sparse
v_dense = Vectors.dense([0.0, 1.5, 0.0, 3.0])
v_as_sparse = v_dense.toSparse()
print(v_as_sparse)  # (4,[1,3],[1.5,3.0])

# Sparse → Dense
v_as_dense = v_sparse.toDense()
```

---

### 2.2 LabeledPoint — La brique de base

`LabeledPoint` est le **type universel** de données en entrée pour tous les algorithmes supervisés de `pyspark.mllib`. Il associe un vecteur de features à un label numérique.

```python
from pyspark.mllib.regression import LabeledPoint
from pyspark.mllib.linalg import Vectors

# Un seul LabeledPoint
point = LabeledPoint(label=1.0, features=Vectors.dense([2.5, 0.8, -1.2]))
print(point.label)    # 1.0
print(point.features) # [2.5,0.8,-1.2]
```

#### Construction d'un RDD de LabeledPoints

C'est ainsi que vous préparez **réellement** les données pour l'entraînement.

```python
# Depuis une liste Python (développement/test)
data = [
    LabeledPoint(0.0, Vectors.dense([1.0, 2.0])),
    LabeledPoint(1.0, Vectors.dense([3.0, 4.0])),
    LabeledPoint(0.0, Vectors.dense([1.5, 1.8])),
]
rdd = sc.parallelize(data)
```

```python
# Depuis un DataFrame PySpark (cas le plus courant en production)
from pyspark.sql.functions import col
from pyspark.mllib.regression import LabeledPoint

df = spark.read.parquet("/data/features.parquet")

rdd_labeled = df.rdd.map(
    lambda row: LabeledPoint(
        row["label"],
        Vectors.dense(row["feature1"], row["feature2"], row["feature3"])
    )
)
```

```python
# Depuis un CSV via RDD
raw_rdd = sc.textFile("/data/train.csv")

def parse_line(line):
    parts = line.split(",")
    label = float(parts[-1])
    features = Vectors.dense([float(x) for x in parts[:-1]])
    return LabeledPoint(label, features)

rdd_labeled = raw_rdd.map(parse_line)
```

#### Split Train / Test

```python
# Diviser le RDD en train (80%) et test (20%)
train_rdd, test_rdd = rdd_labeled.randomSplit([0.8, 0.2], seed=42)

print("Train:", train_rdd.count())
print("Test: ", test_rdd.count())
```

---

### 2.3 Rating — Pour la recommandation

```python
from pyspark.mllib.recommendation import Rating

# Rating(userId, productId, rating)
r = Rating(user=1, product=101, rating=4.5)
print(r.user)    # 1
print(r.product) # 101
print(r.rating)  # 4.5
```

Un RDD de Ratings :

```python
ratings_data = [
    Rating(1, 101, 5.0),
    Rating(1, 102, 3.0),
    Rating(2, 101, 2.0),
    Rating(2, 103, 4.5),
]
ratings_rdd = sc.parallelize(ratings_data)
```

---

## 3. Statistiques Descriptives Distribuées

### 3.1 Statistics.colStats

`colStats` calcule les statistiques descriptives **colonne par colonne** sur un RDD de Vectors, de manière entièrement distribuée.

```python
from pyspark.mllib.stat import Statistics

# RDD de vecteurs (sans labels)
vectors_rdd = sc.parallelize([
    Vectors.dense([1.0, 10.0, 100.0]),
    Vectors.dense([2.0, 20.0, 200.0]),
    Vectors.dense([3.0, 30.0, 300.0]),
])

summary = Statistics.colStats(vectors_rdd)
```

```python
# Accéder aux statistiques par colonne
print("Moyenne    :", summary.mean())    # array([2., 20., 200.])
print("Variance   :", summary.variance())
print("Min        :", summary.min())
print("Max        :", summary.max())
print("Count      :", summary.count())
print("Non-zeros  :", summary.numNonzeros())
```

> **💡 Utilité Big Data :** `colStats` fait un **seul passage** sur le RDD pour calculer toutes les statistiques. C'est l'équivalent distribué de `df.describe()`.

---

### 3.2 Corrélations

```python
from pyspark.mllib.stat import Statistics

# Corrélation entre deux séries (RDDs de scalaires)
serie_x = sc.parallelize([1.0, 2.0, 3.0, 4.0, 5.0])
serie_y = sc.parallelize([2.0, 4.1, 6.2, 8.0, 9.8])

corr_pearson  = Statistics.corr(serie_x, serie_y, method="pearson")
corr_spearman = Statistics.corr(serie_x, serie_y, method="spearman")

print(f"Pearson  : {corr_pearson:.4f}")
print(f"Spearman : {corr_spearman:.4f}")
```

#### Matrice de corrélation sur un RDD de Vectors

```python
# Corrélation entre toutes les colonnes
corr_matrix = Statistics.corr(vectors_rdd, method="pearson")
print("Matrice de corrélation :\n", corr_matrix)
# Retourne une matrice NumPy locale (np.ndarray)
```

---

### 3.3 Tests statistiques

#### Test du Chi-2 — Indépendance feature / label

```python
from pyspark.mllib.stat import Statistics

# Test d'indépendance : features vs label
# RDD de LabeledPoints (les features doivent être des comptages ou fréquences)
chi2_result = Statistics.chiSqTest(rdd_labeled)

for i, result in enumerate(chi2_result):
    print(f"Feature {i}:")
    print(f"  p-value   : {result.pValue:.6f}")
    print(f"  statistic : {result.statistic:.4f}")
    print(f"  dof       : {result.degreesOfFreedom}")
    print(f"  Indépendant ? {'Non' if result.pValue < 0.05 else 'Oui'}")
```

#### Test du Chi-2 sur une matrice

```python
import numpy as np
from pyspark.mllib.linalg import Matrices

# Table de contingence sous forme de matrice
contingency = Matrices.dense(2, 2, [10.0, 20.0, 30.0, 40.0])
result = Statistics.chiSqTest(contingency)
print("p-value :", result.pValue)
```

---

### 3.4 Échantillonnage stratifié

```python
# RDD de paires (clé, valeur) — clé = strate
# Ex: clé = classe (0 ou 1), valeur = données
keyed_rdd = rdd_labeled.map(lambda p: (int(p.label), p))

# Fraction d'échantillonnage par strate
fractions = {0: 0.5, 1: 0.8}   # 50% de la classe 0, 80% de la classe 1

# Échantillon stratifié SANS remise
sample_rdd = keyed_rdd.sampleByKey(
    withReplacement=False,
    fractions=fractions,
    seed=42
)
```

```python
# AVEC remise (bootstrap)
sample_rdd = keyed_rdd.sampleByKey(
    withReplacement=True,
    fractions=fractions,
    seed=42
)
```

---

## 4. Feature Engineering sur RDDs

### 4.1 HashingTF

Convertit une liste de mots en un vecteur de Term Frequency par hashing. C'est un **Transformer** (pas de fit).

```python
from pyspark.mllib.feature import HashingTF

# Corpus : RDD de listes de mots
corpus_rdd = sc.parallelize([
    ["spark", "machine", "learning", "big", "data"],
    ["kafka", "streaming", "pipeline", "spark"],
    ["deep", "learning", "neural", "network"],
])
```

```python
# Étape 1 — Hashing simple (2^20 features par défaut)
htf = HashingTF()
tf_rdd = htf.transform(corpus_rdd)
print(tf_rdd.first())
# (1048576,[...],[...])  ← SparseVector énorme
```

```python
# Étape 2 — Réduire la taille du vecteur
htf = HashingTF(numFeatures=2**14)   # 16384 features
tf_rdd = htf.transform(corpus_rdd)
```

```python
# Accéder à l'index d'un mot
print(htf.indexOf("spark"))   # index de hashing du mot "spark"
```

---

### 4.2 IDF

Se calcule **après** HashingTF. `IDF` est un **Estimator** : il nécessite un `fit()` pour apprendre les fréquences documentaires.

```python
from pyspark.mllib.feature import IDF

# Étape 1 — Fit sur le corpus TF
idf = IDF()
idf_model = idf.fit(tf_rdd)   # apprend les DF de chaque terme

# Transform → TF-IDF
tfidf_rdd = idf_model.transform(tf_rdd)
print(tfidf_rdd.first())
```

```python
# Étape 2 — Ignorer les termes trop rares
idf = IDF(minDocFreq=2)   # ignorer les termes qui apparaissent dans < 2 docs
idf_model = idf.fit(tf_rdd)
tfidf_rdd = idf_model.transform(tf_rdd)
```

---

### 4.3 Word2Vec

Apprend des **embeddings denses** de mots à partir du corpus.

```python
from pyspark.mllib.feature import Word2Vec

# Étape 1 — Entraînement minimal
w2v = Word2Vec()
w2v_model = w2v.fit(corpus_rdd)
```

```python
# Étape 2 — Avec paramètres
w2v = Word2Vec()
w2v.setVectorSize(100)     # dimension des embeddings
w2v.setMinCount(1)         # ignorer les mots < N occurrences
w2v.setNumIterations(10)

w2v_model = w2v.fit(corpus_rdd)
```

```python
# Utilisation du modèle
synonyms = w2v_model.findSynonyms("spark", 3)
for word, distance in synonyms:
    print(f"{word}: {distance:.4f}")

# Transformer une phrase en vecteur moyen des mots
vectors = w2v_model.transform(corpus_rdd)
print(vectors.first())   # DenseVector de taille 100
```

---

### 4.4 StandardScaler

Normalise les features (moyenne=0, écart-type=1). Nécessite un `fit()`.

```python
from pyspark.mllib.feature import StandardScaler

# RDD de Vectors (sans labels)
features_rdd = rdd_labeled.map(lambda p: p.features)
```

```python
# Étape 1 — Scaling par variance seulement (withMean=False par défaut)
scaler = StandardScaler()
scaler_model = scaler.fit(features_rdd)
scaled_rdd = scaler_model.transform(features_rdd)
```

```python
# Étape 2 — Centrage ET normalisation
scaler = StandardScaler(withMean=True, withStd=True)
scaler_model = scaler.fit(features_rdd)
scaled_features_rdd = scaler_model.transform(features_rdd)
```

```python
# Réassembler avec les labels
scaled_labeled_rdd = rdd_labeled.zip(scaled_features_rdd).map(
    lambda pair: LabeledPoint(pair[0].label, pair[1])
)
```

> **⚠️ withMean=True et SparseVectors :** Centrer par la moyenne transforme les SparseVectors en DenseVectors. Sur un vocabulaire TF-IDF de 50k mots, c'est un multiplicateur de mémoire x50 à x100. À éviter.

---

### 4.5 Normalizer

Normalise **chaque vecteur individuellement** (norme L1 ou L2). C'est un Transformer (pas de fit).

```python
from pyspark.mllib.feature import Normalizer

# Étape 1 — Norme L2 (défaut)
normalizer = Normalizer()
normalized_rdd = normalizer.transform(features_rdd)
```

```python
# Étape 2 — Norme L1
normalizer = Normalizer(p=1.0)
normalized_rdd = normalizer.transform(features_rdd)
```

---

### 4.6 ChiSqSelector

Sélectionne les N features les plus corrélées avec le label selon le test du Chi-2.

```python
from pyspark.mllib.feature import ChiSqSelector

# Étape 1 — Sélectionner les 5 meilleures features
selector = ChiSqSelector(numTopFeatures=5)
selector_model = selector.fit(rdd_labeled)

# Appliquer la sélection sur les features
selected_features_rdd = selector_model.transform(
    rdd_labeled.map(lambda p: p.features)
)
```

```python
# Inspecter les indices des features sélectionnées
print("Indices sélectionnés :", selector_model.selectedFeatures)
# Ex: [2, 7, 12, 45, 98]
```

```python
# Réassembler avec les labels
selected_labeled_rdd = rdd_labeled.zip(selected_features_rdd).map(
    lambda pair: LabeledPoint(pair[0].label, pair[1])
)
```

---

### 4.7 ElementwiseProduct

Applique une **pondération par feature** (produit élément par élément).

```python
from pyspark.mllib.feature import ElementwiseProduct

# Vecteur de poids (un poids par feature)
weights = Vectors.dense([0.5, 2.0, 1.0])

transformer = ElementwiseProduct(scalingVector=weights)
weighted_rdd = transformer.transform(features_rdd)
```

---

## 5. Classification

> **Principe commun :** Tous les algorithmes de classification `pyspark.mllib` :
> - Prennent un `RDD[LabeledPoint]` en entrée
> - Ont une méthode de classe **statique** `.train()`
> - Retournent un **modèle** avec une méthode `.predict()`

---

### 5.1 Régression Logistique

#### Forme la plus simple

```python
from pyspark.mllib.classification import LogisticRegressionWithLBFGS

model = LogisticRegressionWithLBFGS.train(train_rdd)
```

#### Prédictions et évaluation

```python
# Prédire sur un RDD de LabeledPoints
predictions_rdd = test_rdd.map(
    lambda p: (model.predict(p.features), p.label)
)
# → RDD de tuples (prediction, label_réel)

accuracy = predictions_rdd.filter(
    lambda pair: pair[0] == pair[1]
).count() / test_rdd.count()

print(f"Accuracy : {accuracy:.4f}")
```

#### Ajout des paramètres

```python
model = LogisticRegressionWithLBFGS.train(
    train_rdd,
    iterations=100,       # nombre max d'itérations LBFGS
    regParam=0.01,        # force de régularisation
    regType="l2"          # "l1", "l2" (défaut), ou None
)
```

#### Classification multiclasse

```python
# Pour des labels 0, 1, 2, ...N
model = LogisticRegressionWithLBFGS.train(
    train_rdd,
    numClasses=3   # nombre de classes
)
```

#### Variante SGD (plus ancienne, moins stable)

```python
from pyspark.mllib.classification import LogisticRegressionWithSGD

model_sgd = LogisticRegressionWithSGD.train(
    train_rdd,
    iterations=100,
    step=0.1       # learning rate
)
```

---

### 5.2 SVM — Support Vector Machine

SVM linéaire entraîné par SGD (Stochastic Gradient Descent).

```python
from pyspark.mllib.classification import SVMWithSGD

# Étape 1 — Entraînement simple
model = SVMWithSGD.train(train_rdd)
```

```python
# Étape 2 — Avec paramètres
model = SVMWithSGD.train(
    train_rdd,
    iterations=100,
    step=1.0,         # learning rate
    regParam=0.01,    # régularisation L2
    regType="l2"
)
```

```python
# Prédictions brutes (score, pas 0/1)
raw_scores = test_rdd.map(
    lambda p: (float(model.predict(p.features)), p.label)
)

# Seuillage manuel
threshold = 0.0
predictions = test_rdd.map(
    lambda p: (1.0 if model.predict(p.features) > threshold else 0.0, p.label)
)
```

---

### 5.3 Naive Bayes

```python
from pyspark.mllib.classification import NaiveBayes

# Étape 1 — Multinomial (pour des features de type comptages ≥ 0)
model = NaiveBayes.train(train_rdd)
```

```python
# Étape 2 — Avec lissage
model = NaiveBayes.train(
    train_rdd,
    lambda_=1.0,         # lissage de Laplace (défaut: 1.0)
    modelType="multinomial"   # "multinomial" (défaut) ou "bernoulli"
)
```

```python
# Cas d'usage typique : NLP pipeline complet
# corpus_rdd → HashingTF → IDF → LabeledPoint → NaiveBayes.train()
```

---

### 5.4 Decision Tree

> **Note :** Les arbres de décision dans `mllib` utilisent une API différente (pas une méthode de classe `train`, mais le module `DecisionTree`).

```python
from pyspark.mllib.tree import DecisionTree

# Étape 1 — Arbre minimal
# categoricalFeaturesInfo : {} = toutes les features sont continues
model = DecisionTree.trainClassifier(
    train_rdd,
    numClasses=2,
    categoricalFeaturesInfo={}
)
```

```python
# Étape 2 — Avec profondeur et impureté
model = DecisionTree.trainClassifier(
    train_rdd,
    numClasses=2,
    categoricalFeaturesInfo={},
    impurity="gini",      # "gini" ou "entropy"
    maxDepth=5,
    maxBins=32
)
```

```python
# Déclarer des features catégorielles
# {index_feature: nb_catégories}
categoricalFeaturesInfo = {0: 3, 2: 5}  # feature 0 a 3 catégories, feature 2 en a 5

model = DecisionTree.trainClassifier(
    train_rdd,
    numClasses=2,
    categoricalFeaturesInfo=categoricalFeaturesInfo,
    maxDepth=6
)
```

```python
# Visualiser l'arbre
print(model.toDebugString())
```

---

### 5.5 Random Forest

```python
from pyspark.mllib.tree import RandomForest

# Étape 1 — Forêt minimale
model = RandomForest.trainClassifier(
    train_rdd,
    numClasses=2,
    categoricalFeaturesInfo={},
    numTrees=10
)
```

```python
# Étape 2 — Paramètres complets
model = RandomForest.trainClassifier(
    train_rdd,
    numClasses=2,
    categoricalFeaturesInfo={},
    numTrees=100,
    featureSubsetStrategy="auto",  # "auto","all","sqrt","log2", ou "onethird"
    impurity="gini",
    maxDepth=10,
    maxBins=32,
    seed=42
)
```

```python
# Feature importances
print(model.featureImportances())
# SparseVector indiquant l'importance relative de chaque feature
```

---

### 5.6 Gradient Boosted Trees

```python
from pyspark.mllib.tree import GradientBoostedTrees
from pyspark.mllib.tree import GradientBoostedTreesModel

# Étape 1 — Simple
model = GradientBoostedTrees.trainClassifier(
    train_rdd,
    categoricalFeaturesInfo={}
)
```

```python
# Étape 2 — Avec paramètres
from pyspark.mllib.tree import BoostingStrategy

boosting_strategy = BoostingStrategy.defaultParams("Classification")
boosting_strategy.numIterations = 50
boosting_strategy.learningRate = 0.1
boosting_strategy.treeStrategy.maxDepth = 5

model = GradientBoostedTrees.train(
    train_rdd,
    boostingStrategy=boosting_strategy
)
```

---

## 6. Régression

> **Principe :** Mêmes conventions que la classification. Le label est un **nombre réel** (pas une classe discrète).

---

### 6.1 Régression Linéaire

```python
from pyspark.mllib.regression import LinearRegressionWithSGD

# Étape 1 — Entraînement minimal
model = LinearRegressionWithSGD.train(train_rdd)
```

```python
# Étape 2 — Avec learning rate et iterations
model = LinearRegressionWithSGD.train(
    train_rdd,
    iterations=100,
    step=0.1           # learning rate (crucial : à tuner !)
)
```

```python
# Prédictions
predictions = test_rdd.map(
    lambda p: (model.predict(p.features), p.label)
)

# MSE manuel
mse = predictions.map(
    lambda pair: (pair[0] - pair[1]) ** 2
).mean()

print(f"MSE : {mse:.4f}")
print(f"RMSE: {mse**0.5:.4f}")
```

> **💡 Conseil :** `LinearRegressionWithSGD` est sensible au **learning rate**. Normalisez toujours vos features avant (avec `StandardScaler`) et testez plusieurs valeurs de `step`.

---

### 6.2 Ridge Regression

Régression linéaire avec régularisation **L2**. Réduit l'overfitting.

```python
from pyspark.mllib.regression import RidgeRegressionWithSGD

model = RidgeRegressionWithSGD.train(
    train_rdd,
    iterations=100,
    step=0.1,
    regParam=0.1      # force de la régularisation L2
)
```

---

### 6.3 Lasso

Régression linéaire avec régularisation **L1**. Produit de la sparsité (sélection de features).

```python
from pyspark.mllib.regression import LassoWithSGD

model = LassoWithSGD.train(
    train_rdd,
    iterations=100,
    step=0.1,
    regParam=0.01     # plus grand = plus de coefficients à zéro
)

# Inspecter les coefficients (beaucoup seront ~0 avec L1)
print(model.weights)
print(model.intercept)
```

---

### 6.4 Decision Tree Regressor

```python
from pyspark.mllib.tree import DecisionTree

# Étape 1 — Régresseur simple
model = DecisionTree.trainRegressor(
    train_rdd,
    categoricalFeaturesInfo={}
)
```

```python
# Étape 2 — Avec profondeur
model = DecisionTree.trainRegressor(
    train_rdd,
    categoricalFeaturesInfo={},
    impurity="variance",  # seul critère disponible en régression
    maxDepth=8,
    maxBins=32
)
```

---

### 6.5 Random Forest Regressor

```python
from pyspark.mllib.tree import RandomForest

model = RandomForest.trainRegressor(
    train_rdd,
    categoricalFeaturesInfo={},
    numTrees=100,
    featureSubsetStrategy="onethird",
    impurity="variance",
    maxDepth=10,
    seed=42
)
```

---

### 6.6 GBT Regressor

```python
from pyspark.mllib.tree import GradientBoostedTrees, BoostingStrategy

# Étape 1 — Simple
model = GradientBoostedTrees.trainRegressor(
    train_rdd,
    categoricalFeaturesInfo={}
)
```

```python
# Étape 2 — Stratégie personnalisée
boosting_strategy = BoostingStrategy.defaultParams("Regression")
boosting_strategy.numIterations = 100
boosting_strategy.learningRate = 0.05
boosting_strategy.treeStrategy.maxDepth = 6
boosting_strategy.treeStrategy.subsamplingRate = 0.8

model = GradientBoostedTrees.train(
    train_rdd,
    boostingStrategy=boosting_strategy
)
```

---

### 6.7 Isotonic Regression

Régression sous contrainte **monotone** (croissante ou décroissante).

```python
from pyspark.mllib.regression import IsotonicRegression

# RDD de tuples (label, feature, poids)
# ← format différent ! Pas un LabeledPoint
isotonic_rdd = sc.parallelize([
    (1.0, 1.0, 1.0),
    (2.0, 2.0, 1.0),
    (3.0, 3.0, 1.0),
    (1.0, 4.0, 1.0),   # ← anomalie que l'isotonie va lisser
])

model = IsotonicRegression.train(
    isotonic_rdd,
    isotonic=True    # True = croissante, False = décroissante
)

# Prédire
print(model.predict(2.5))
print(model.predict(sc.parallelize([1.0, 2.5, 4.0])).collect())
```

---

## 7. Clustering

> **Principe :** Les algorithmes de clustering prennent un `RDD[Vector]` (sans labels).

---

### 7.1 K-Means

#### Forme la plus simple

```python
from pyspark.mllib.clustering import KMeans

# RDD de Vectors (pas de LabeledPoints ici)
vectors_rdd = rdd_labeled.map(lambda p: p.features)

model = KMeans.train(vectors_rdd, k=3)
```

#### Prédictions

```python
# Assigner chaque point à un cluster
cluster_assignments = vectors_rdd.map(
    lambda v: model.predict(v)
)
print(cluster_assignments.take(10))

# Avec les données originales
labeled_clusters = vectors_rdd.map(
    lambda v: (model.predict(v), v)
)
```

#### Ajout des paramètres

```python
model = KMeans.train(
    vectors_rdd,
    k=5,
    maxIterations=20,
    initializationMode="k-means||",  # "random" ou "k-means||"
    seed=42,
    initializationSteps=5,           # étapes pour l'init k-means||
    epsilon=1e-4                     # seuil de convergence
)
```

#### Coût intra-cluster (WSSSE)

```python
# Within Set Sum of Squared Errors
wssse = model.computeCost(vectors_rdd)
print(f"WSSSE : {wssse:.2f}")

# Méthode du coude
for k in range(2, 11):
    m = KMeans.train(vectors_rdd, k=k, seed=42)
    cost = m.computeCost(vectors_rdd)
    print(f"k={k:2d} → WSSSE={cost:.2f}")
```

#### Centres des clusters

```python
centers = model.clusterCenters
for i, center in enumerate(centers):
    print(f"Cluster {i}: {center}")
```

---

### 7.2 Gaussian Mixture Model

```python
from pyspark.mllib.clustering import GaussianMixture

# Étape 1 — Simple
model = GaussianMixture.train(vectors_rdd, k=3)
```

```python
# Étape 2 — Avec convergence
model = GaussianMixture.train(
    vectors_rdd,
    k=3,
    convergenceTol=0.01,
    maxIterations=100,
    seed=42
)
```

```python
# Inspection des gaussiennes
for i in range(model.k):
    print(f"\nComposante {i}:")
    print(f"  Poids   : {model.weights[i]:.4f}")
    print(f"  Moyenne : {model.gaussians[i].mu}")
    print(f"  Sigma   : {model.gaussians[i].sigma}")
```

```python
# Soft assignment : probabilité d'appartenance à chaque cluster
soft_assignments = model.predictSoft(vectors_rdd)
# RDD de tableaux numpy [P(cluster_0), P(cluster_1), P(cluster_2)]

# Hard assignment
assignments = model.predict(vectors_rdd)
```

---

### 7.3 Power Iteration Clustering

> **PIC** est un algorithme de clustering sur **graphes** (spectral clustering). Il est **unique à `pyspark.mllib`** et n'a pas d'équivalent dans `pyspark.ml`.  
> Cas d'usage : détection de communautés dans des réseaux sociaux, clustering de documents via similarité.

```python
from pyspark.mllib.clustering import PowerIterationClustering

# RDD de similarités : (i, j, similarité)
# Les paires représentent des arêtes dans un graphe de similarité
similarities_rdd = sc.parallelize([
    (0, 1, 0.9),
    (0, 2, 0.8),
    (1, 2, 0.7),
    (3, 4, 0.95),
    (3, 5, 0.85),
    (4, 5, 0.9),
])

model = PowerIterationClustering.train(
    similarities_rdd,
    k=2,              # nombre de clusters
    maxIterations=10
)
```

```python
# Résultat : RDD de (id_nœud, cluster)
assignments = model.assignments().collect()
for assignment in sorted(assignments, key=lambda x: x.id):
    print(f"Nœud {assignment.id} → Cluster {assignment.cluster}")
```

---

### 7.4 LDA — Topic Modeling

```python
from pyspark.mllib.clustering import LDA

# RDD de tuples (document_id, tf_vector)
# le tf_vector est issu de HashingTF ou CountVectorizer
corpus_with_id = tf_rdd.zipWithIndex().map(lambda pair: (pair[1], pair[0]))
# → RDD de (long_id, SparseVector)
```

```python
# Étape 1 — LDA simple
model = LDA.train(corpus_with_id, k=5)
```

```python
# Étape 2 — LDA avec paramètres
model = LDA.train(
    corpus_with_id,
    k=5,
    maxIterations=20,
    docConcentration=-1.0,    # prior Dirichlet sur les topics (< 0 = auto)
    topicConcentration=-1.0,  # prior Dirichlet sur les mots
    seed=42,
    optimizer="em"            # "em" (EM exact) ou "online" (online variational)
)
```

```python
# Topics : matrice (k topics × V mots)
topics_matrix = model.topicsMatrix()
print("Shape topics:", topics_matrix.numRows, "×", topics_matrix.numCols)

# Top N mots par topic
vocab_size = topics_matrix.numCols
for topic_idx in range(model.k):
    topic = [topics_matrix[word_idx, topic_idx]
             for word_idx in range(vocab_size)]
    top_words = sorted(enumerate(topic), key=lambda x: -x[1])[:5]
    print(f"\nTopic {topic_idx}:")
    for word_idx, weight in top_words:
        print(f"  mot_{word_idx}: {weight:.4f}")
```

```python
# Distribution document → topics
doc_topics = model.topicDistributions(corpus_with_id)
# RDD de (doc_id, distributions)
for doc_id, dist in doc_topics.take(3):
    print(f"Doc {doc_id}: {dist}")
```

---

### 7.5 Streaming K-Means

> **Cas unique :** MLlib propose un K-Means qui **se met à jour en continu** sur un stream.

```python
from pyspark.mllib.clustering import StreamingKMeans

# Modèle initialisé avec k=3 clusters de dimension 2
model = StreamingKMeans(k=3, decayFactor=1.0) \
    .setRandomCenters(dim=2, weight=0.0, seed=42)
# decayFactor : 1.0 = toutes les données ont le même poids
#               0.0 = seul le dernier batch compte
```

```python
from pyspark.streaming import StreamingContext

ssc = StreamingContext(sc, batchDuration=5)  # microbatch de 5s

# Stream de vecteurs (ex: depuis socket ou Kafka)
stream = ssc.socketTextStream("localhost", 9999).map(
    lambda line: Vectors.dense([float(x) for x in line.split(",")])
)

# Entraînement en continu (met à jour les centres à chaque batch)
model.trainOn(stream)

# Prédictions en continu sur un autre stream
predictions_stream = model.predictOn(stream)
predictions_stream.pprint()

ssc.start()
ssc.awaitTermination()
```

---

## 8. Réduction de Dimensionnalité

### 8.1 SVD — Singular Value Decomposition

SVD décompose une matrice **A** en **U · Σ · Vᵀ**.  
En ML : réduit la dimensionnalité, extrait les composantes latentes (comme dans LSA pour le NLP).

#### Construction de la RowMatrix

```python
from pyspark.mllib.linalg.distributed import RowMatrix

# Chaque ligne du RDD = une ligne de la matrice
row_matrix = RowMatrix(features_rdd)   # features_rdd = RDD[Vector]

print("Nombre de lignes   :", row_matrix.numRows())
print("Nombre de colonnes :", row_matrix.numCols())
```

#### Calcul de la SVD

```python
# Étape 1 — Garder les k valeurs singulières principales
k = 5
svd = row_matrix.computeSVD(k, computeU=False)
# computeU=False est plus économique si on n'a pas besoin de U

print("Valeurs singulières (Σ):", svd.s)
print("Matrice V (k × n)      :", svd.V)
```

```python
# Étape 2 — Avec U (pour projection des lignes)
svd = row_matrix.computeSVD(k, computeU=True)

# svd.U : RowMatrix — projection des documents dans l'espace réduit
# svd.s : vecteur des k valeurs singulières
# svd.V : matrice locale (k × n) des directions principales
```

#### Utilisation : LSA (Latent Semantic Analysis)

```python
# Pipeline NLP → LSA
# corpus_rdd → HashingTF → IDF → RowMatrix → SVD

tfidf_matrix = RowMatrix(tfidf_rdd)
svd_lsa = tfidf_matrix.computeSVD(k=100, computeU=True)

# svd_lsa.U donne la représentation des documents
# dans un espace sémantique de 100 dimensions
```

---

### 8.2 PCA

```python
from pyspark.mllib.feature import PCA

# Étape 1 — Réduire à k dimensions
k = 3
pca = PCA(k=k)
pca_model = pca.fit(features_rdd)
```

```python
# Transformer les données
reduced_rdd = pca_model.transform(features_rdd)
print("Dimension originale  :", features_rdd.first().size)
print("Dimension réduite    :", reduced_rdd.first().size)
```

```python
# La matrice de projection (k × original_dim)
print(pca_model.pc)   # matrice des k composantes principales
```

---

## 9. Systèmes de Recommandation — ALS

`ALS` (Alternating Least Squares) est disponible dans `pyspark.mllib.recommendation`.

### 9.1 — Données et entraînement simple

```python
from pyspark.mllib.recommendation import ALS, Rating

ratings_rdd = sc.parallelize([
    Rating(1, 101, 5.0),
    Rating(1, 102, 3.0),
    Rating(2, 101, 2.0),
    Rating(2, 103, 4.5),
    Rating(3, 102, 5.0),
    Rating(3, 103, 1.0),
])

# Étape 1 — ALS minimal (ratings explicites)
model = ALS.train(ratings_rdd, rank=10)
```

### 9.2 — Paramètres progressifs

```python
# Étape 2 — Avec iterations et régularisation
model = ALS.train(
    ratings_rdd,
    rank=10,           # dimension des facteurs latents
    iterations=10,     # nombre d'itérations ALS
    lambda_=0.1        # régularisation (évite l'overfitting)
)
```

```python
# Étape 3 — Avec graine pour reproductibilité
model = ALS.train(
    ratings_rdd,
    rank=50,
    iterations=15,
    lambda_=0.01,
    nonnegative=True,  # contraindre les facteurs à être positifs
    seed=42
)
```

### 9.3 — ALS implicite (données comportementales)

```python
# Pour des données de type "nombre de clics", "vues", "achats"
# (pas des notes explicites)

implicit_rdd = sc.parallelize([
    Rating(1, 101, 10.0),   # user 1 a vu l'item 101 → 10 fois
    Rating(1, 102, 3.0),
    Rating(2, 103, 20.0),
])

model_implicit = ALS.trainImplicit(
    implicit_rdd,
    rank=10,
    iterations=10,
    lambda_=0.1,
    alpha=40.0          # contrôle la confiance dans les données implicites
)
```

### 9.4 — Prédictions et recommandations

```python
# Prédire un rating pour des paires (user, item)
pairs_rdd = sc.parallelize([(1, 103), (2, 102)])
predictions = model.predict(pairs_rdd)
# → RDD de Rating(user, item, predicted_rating)
predictions.collect()
```

```python
# Top N recommandations pour tous les utilisateurs
user_recs = model.recommendProductsForUsers(numProducts=5)
# → RDD de (userId, [Rating, Rating, ...])
for user_id, recs in user_recs.take(2):
    print(f"User {user_id}:")
    for r in recs:
        print(f"  Item {r.product}: {r.rating:.2f}")
```

```python
# Top N utilisateurs pour tous les items
item_recs = model.recommendUsersForProducts(numUsers=3)
```

```python
# Pour un utilisateur spécifique
recs_user1 = model.recommendProducts(user=1, num=5)
# → liste de Rating

# Pour un item spécifique
recs_item101 = model.recommendUsers(product=101, num=3)
```

### 9.5 — Accès aux facteurs latents

```python
# Facteurs utilisateurs : RDD de (userId, array)
user_features = model.userFeatures()
for user_id, factors in user_features.take(2):
    print(f"User {user_id}: {factors[:3]}...")  # 3 premiers facteurs

# Facteurs items : RDD de (itemId, array)
product_features = model.productFeatures()
```

---

## 10. Frequent Pattern Mining

Ces deux algorithmes sont **exclusifs à `pyspark.mllib`** — ils n'ont pas d'équivalent dans `pyspark.ml`.

### 10.1 FP-Growth

> **FP-Growth** trouve les **ensembles d'items fréquents** (itemsets) et les **règles d'association** dans un dataset de transactions. Cas d'usage : recommandation produits, analyse de panier d'achat.

```python
from pyspark.mllib.fpm import FPGrowth

# RDD de transactions : chaque transaction est une liste d'items
transactions_rdd = sc.parallelize([
    ["pain", "lait", "beurre"],
    ["pain", "couches", "bière"],
    ["lait", "couches", "bière", "cola"],
    ["pain", "lait", "couches", "bière"],
    ["pain", "lait", "couches", "cola"],
])
```

```python
# Étape 1 — Extraction des itemsets fréquents
model = FPGrowth.train(
    transactions_rdd,
    minSupport=0.4   # un itemset doit apparaître dans ≥ 40% des transactions
)

# Itemsets fréquents
for item_set in model.freqItemsets().collect():
    print(f"{item_set.items} → support: {item_set.freq}")
```

```python
# Étape 2 — Génération de règles d'association
from pyspark.mllib.fpm import FPGrowth

model = FPGrowth.train(
    transactions_rdd,
    minSupport=0.3,
    numPartitions=4      # contrôler le parallélisme
)

# Règles avec confidence minimale
rules = model.generateAssociationRules(minConfidence=0.6)
# → RDD de Rule(antecedent, consequent, confidence)

for rule in rules.collect():
    print(f"{rule.antecedent} → {rule.consequent} (conf: {rule.confidence:.2f})")
```

---

### 10.2 PrefixSpan

> **PrefixSpan** mine des **séquences fréquentes** dans des données ordonnées. Cas d'usage : analyse de parcours utilisateur (clickstream), séquences d'achats.

```python
from pyspark.mllib.fpm import PrefixSpan

# RDD de séquences : chaque séquence est une liste d'itemsets ordonnés
# [[itemset1], [itemset2], ...] — ordonnés dans le temps
sequences_rdd = sc.parallelize([
    [["a"], ["b", "c"], ["d"]],
    [["a"], ["b"], ["c", "d"]],
    [["a", "b"], ["c"], ["d"]],
    [["b"], ["c"], ["d"]],
])
```

```python
# Étape 1 — Séquences fréquentes minimales
model = PrefixSpan.train(
    sequences_rdd,
    minSupport=0.5    # doit apparaître dans ≥ 50% des séquences
)

for freq_seq in model.freqSequences().collect():
    print(f"{freq_seq.sequence} → freq: {freq_seq.freq}")
```

```python
# Étape 2 — Limiter la longueur des séquences
model = PrefixSpan.train(
    sequences_rdd,
    minSupport=0.3,
    maxPatternLength=4,    # séquences de longueur max 4
    maxLocalProjDBSize=32000000   # taille max de la base projetée en mémoire
)
```

---

## 11. Évaluation des Modèles

L'API d'évaluation de `pyspark.mllib` travaille directement sur des **RDDs de paires** `(prédiction, label_réel)`.

### Construction du RDD de prédictions (commun à toutes les évaluations)

```python
# Pour un modèle de classification ou régression
score_and_labels = test_rdd.map(
    lambda p: (float(model.predict(p.features)), p.label)
)
```

---

### 11.1 BinaryClassificationMetrics

```python
from pyspark.mllib.evaluation import BinaryClassificationMetrics

metrics = BinaryClassificationMetrics(score_and_labels)
```

```python
# AUC-ROC
print(f"AUC-ROC : {metrics.areaUnderROC:.4f}")

# AUC-PR (Precision-Recall)
print(f"AUC-PR  : {metrics.areaUnderPR:.4f}")
```

```python
# Courbe ROC : RDD de (FPR, TPR)
roc_points = metrics.roc()
for fpr, tpr in roc_points.take(5):
    print(f"FPR={fpr:.3f}, TPR={tpr:.3f}")

# Courbe Precision-Recall : RDD de (recall, precision)
pr_points = metrics.pr()
```

```python
# Precision et Recall par seuil
thresholds = metrics.precisionByThreshold()
recalls    = metrics.recallByThreshold()
f1_scores  = metrics.fMeasureByThreshold()     # F1 = beta=1
f2_scores  = metrics.fMeasureByThreshold(beta=2.0)  # F2 (recall pondéré)
```

---

### 11.2 MulticlassMetrics

```python
from pyspark.mllib.evaluation import MulticlassMetrics

# score_and_labels : (prediction, label) — les deux doivent être des floats
multi_metrics = MulticlassMetrics(score_and_labels)
```

```python
# Métriques globales
print(f"Accuracy  : {multi_metrics.accuracy:.4f}")
print(f"F1 (weighted) : {multi_metrics.weightedFMeasure():.4f}")
print(f"Precision (weighted) : {multi_metrics.weightedPrecision:.4f}")
print(f"Recall    (weighted) : {multi_metrics.weightedRecall:.4f}")
```

```python
# Métriques par classe
for label in [0.0, 1.0, 2.0]:
    print(f"\nClasse {label}:")
    print(f"  Precision : {multi_metrics.precision(label):.4f}")
    print(f"  Recall    : {multi_metrics.recall(label):.4f}")
    print(f"  F1        : {multi_metrics.fMeasure(label):.4f}")
```

```python
# Matrice de confusion (numpy array local)
confusion_matrix = multi_metrics.confusionMatrix().toArray()
print("Matrice de confusion :\n", confusion_matrix)
```

---

### 11.3 RegressionMetrics

```python
from pyspark.mllib.evaluation import RegressionMetrics

reg_metrics = RegressionMetrics(score_and_labels)

print(f"MSE  : {reg_metrics.meanSquaredError:.4f}")
print(f"RMSE : {reg_metrics.rootMeanSquaredError:.4f}")
print(f"MAE  : {reg_metrics.meanAbsoluteError:.4f}")
print(f"R²   : {reg_metrics.r2:.4f}")
print(f"Variance expliquée : {reg_metrics.explainedVariance:.4f}")
```

---

### 11.4 RankingMetrics

> Pour évaluer des systèmes de recommandation (ALS) ou des modèles de ranking.

```python
from pyspark.mllib.evaluation import RankingMetrics

# RDD de paires : (items_recommandés, items_réels)
# Les deux sont des listes ordonnées par pertinence décroissante
predictions_and_labels_rdd = sc.parallelize([
    ([1, 3, 2, 4], [1, 2]),    # a recommandé [1,3,2,4], réels sont [1,2]
    ([1, 2, 3, 4], [1, 4]),
    ([2, 1, 3, 4], [2, 3]),
])

ranking_metrics = RankingMetrics(predictions_and_labels_rdd)

print(f"Precision@1  : {ranking_metrics.precisionAt(1):.4f}")
print(f"Precision@3  : {ranking_metrics.precisionAt(3):.4f}")
print(f"MAP          : {ranking_metrics.meanAveragePrecision:.4f}")
print(f"NDCG@3       : {ranking_metrics.ndcgAt(3):.4f}")
```

---

## 12. Chargement de Données — MLUtils

`MLUtils` fournit des utilitaires pour charger des données dans des formats standards du ML.

### Format LibSVM (format sparse standard)

```python
from pyspark.mllib.util import MLUtils

# Charger un fichier LibSVM
# Format : label index1:valeur1 index2:valeur2 ...
rdd = MLUtils.loadLibSVMFile(sc, "/data/train.libsvm")
# → RDD[LabeledPoint]

print(rdd.first())
# LabeledPoint(1.0, (784,[0,2,5,...],[0.5,1.2,...]))
```

```python
# Charger avec configuration
rdd = MLUtils.loadLibSVMFile(
    sc,
    "/data/train.libsvm",
    numFeatures=784,     # forcer la taille du vecteur
    minPartitions=100    # niveau de parallélisme
)
```

```python
# Sauvegarder en format LibSVM
MLUtils.saveAsLibSVMFile(rdd_labeled, "/data/output.libsvm")
```

### Accéder aux k meilleurs voisins (pour la validation)

```python
# appendBias : ajoute un 1.0 en fin de vecteur (pour l'intercept manuel)
rdd_with_bias = MLUtils.appendBias(features_rdd)
```

---

## 13. Sauvegarde et Chargement des Modèles

Tous les modèles `pyspark.mllib` ont des méthodes `save()` et `load()`.

### Pattern de sauvegarde

```python
# Tous les modèles se sauvegardent de la même manière
model.save(sc, "/data/models/my_model")
```

```python
# Sur S3 ou HDFS
model.save(sc, "s3://mon-bucket/models/my_model")
model.save(sc, "hdfs:///user/data/models/my_model")
```

### Pattern de chargement — selon le type de modèle

```python
from pyspark.mllib.classification import LogisticRegressionModel

loaded_lr = LogisticRegressionModel.load(sc, "/data/models/lr_model")
```

```python
from pyspark.mllib.classification import RandomForestModel

loaded_rf = RandomForestModel.load(sc, "/data/models/rf_model")
```

```python
from pyspark.mllib.clustering import KMeansModel

loaded_km = KMeansModel.load(sc, "/data/models/kmeans_model")
```

```python
from pyspark.mllib.recommendation import MatrixFactorizationModel

loaded_als = MatrixFactorizationModel.load(sc, "/data/models/als_model")
```

### Contenu sauvegardé

Le modèle est sauvegardé dans un répertoire avec cette structure :

```
/data/models/my_model/
├── metadata/
│   └── part-00000          ← JSON : type du modèle, paramètres, version Spark
└── data/
    └── part-r-00000.snappy.parquet  ← poids, centres, facteurs, etc.
```

---

## 14. Matrices Distribuées

`pyspark.mllib.linalg.distributed` propose quatre types de matrices pour des calculs d'algèbre linéaire à grande échelle.

### 14.1 RowMatrix

Une matrice dont **chaque ligne est stockée dans un RDD**. Pas d'index de ligne.

```python
from pyspark.mllib.linalg.distributed import RowMatrix

row_matrix = RowMatrix(features_rdd)

print("Lignes   :", row_matrix.numRows())
print("Colonnes :", row_matrix.numCols())
```

```python
# Calculs intégrés
# Statistiques par colonne
col_stats = row_matrix.computeColumnSummaryStatistics()
print("Moyenne :", col_stats.mean())

# Matrice de corrélation
corr = row_matrix.computeCovariance()   # matrice de covariance locale

# SVD
svd = row_matrix.computeSVD(k=5, computeU=True)

# PCA intégré
pca_result = row_matrix.computePrincipalComponents(k=3)
# pca_result = matrice locale (numCols × k)

# Projeter les lignes dans l'espace PCA
projected = row_matrix.multiply(pca_result)
# → RowMatrix de dimension (n_lignes × k)
```

---

### 14.2 IndexedRowMatrix

Comme RowMatrix mais **chaque ligne a un index long** (utile pour les jointures et la traçabilité).

```python
from pyspark.mllib.linalg.distributed import IndexedRow, IndexedRowMatrix

indexed_rdd = features_rdd.zipWithIndex().map(
    lambda pair: IndexedRow(pair[1], pair[0])
    # IndexedRow(index, vector)
)

indexed_matrix = IndexedRowMatrix(indexed_rdd)
```

```python
# Convertir en RowMatrix (perd les indices)
row_matrix = indexed_matrix.toRowMatrix()

# Convertir en CoordinateMatrix
coord_matrix = indexed_matrix.toCoordinateMatrix()

# Convertir en BlockMatrix
block_matrix = indexed_matrix.toBlockMatrix()
```

---

### 14.3 CoordinateMatrix

Matrice **sparse** : stocke uniquement les entrées non-nulles sous forme `(i, j, valeur)`.  
Cas d'usage : matrices de similarité, matrices de co-occurrence de très grande taille.

```python
from pyspark.mllib.linalg.distributed import CoordinateMatrix, MatrixEntry

# RDD de MatrixEntry(i, j, valeur)
entries_rdd = sc.parallelize([
    MatrixEntry(0, 0, 1.5),
    MatrixEntry(0, 2, 3.0),
    MatrixEntry(1, 1, 2.0),
    MatrixEntry(2, 3, 4.5),
])

coord_matrix = CoordinateMatrix(entries_rdd)
print("Lignes   :", coord_matrix.numRows())
print("Colonnes :", coord_matrix.numCols())
```

```python
# Transposer
transposed = coord_matrix.transpose()

# Convertir
indexed_matrix = coord_matrix.toIndexedRowMatrix()
block_matrix   = coord_matrix.toBlockMatrix()
```

---

### 14.4 BlockMatrix

Matrice partitionnée en **blocs**, permettant les opérations d'algèbre linéaire distribuées (addition, multiplication).

```python
from pyspark.mllib.linalg.distributed import BlockMatrix

# Créer depuis une CoordinateMatrix
block_matrix = coord_matrix.toBlockMatrix(rowsPerBlock=1024, colsPerBlock=1024)

# Valider la structure (vérifie pas de chevauchements)
block_matrix.validate()
```

```python
# Opérations algébriques distribuées
mat_A = coord_A.toBlockMatrix()
mat_B = coord_B.toBlockMatrix()

# Addition
mat_sum = mat_A.add(mat_B)

# Multiplication matricielle distribuée
mat_product = mat_A.multiply(mat_B)

# Transposer
mat_transposed = mat_A.transpose()
```

---

## 15. Patterns et Bonnes Pratiques RDD + MLlib

### 15.1 — Caching avant l'entraînement

Les algorithmes itératifs (K-Means, ALS, GBT...) font **plusieurs passes** sur le RDD. Sans cache, le RDD est recalculé à chaque itération.

```python
# ✅ Toujours cacher avant un entraînement itératif
train_rdd.cache()
train_rdd.count()   # force le matérialisation du cache

model = KMeans.train(train_rdd, k=10, maxIterations=50)

train_rdd.unpersist()   # libérer après usage
```

### 15.2 — Choisir le bon niveau de persistance

```python
from pyspark import StorageLevel

# MEMORY_ONLY : le plus rapide si ça rentre en RAM
train_rdd.persist(StorageLevel.MEMORY_ONLY)

# MEMORY_AND_DISK : spill sur disque si RAM insuffisante
train_rdd.persist(StorageLevel.MEMORY_AND_DISK)

# MEMORY_ONLY_SER : sérialisé (Kryo) — moins de RAM, plus de CPU
train_rdd.persist(StorageLevel.MEMORY_ONLY_SER)

# DISK_ONLY : pour les très gros RDDs
train_rdd.persist(StorageLevel.DISK_ONLY)
```

### 15.3 — Repartitionner pour équilibrer la charge

```python
# Vérifier la distribution
print("Partitions:", train_rdd.getNumPartitions())

# Augmenter le parallélisme
train_rdd = train_rdd.repartition(200)

# Réduire après filter (évite les partitions vides)
filtered_rdd = train_rdd.filter(lambda p: p.label == 1.0)
filtered_rdd = filtered_rdd.coalesce(50)
```

### 15.4 — Pipeline manuel sur RDD

L'API `mllib` n'a pas de Pipeline objet. Construisez-le manuellement avec des fonctions.

```python
def preprocess(raw_rdd):
    """Preprocessing pipeline : parse → scale → retourner RDD[LabeledPoint]"""
    labeled_rdd = raw_rdd.map(parse_line)
    features_rdd = labeled_rdd.map(lambda p: p.features)

    scaler = StandardScaler(withMean=False, withStd=True)
    scaler_model = scaler.fit(features_rdd)

    scaled_features = scaler_model.transform(features_rdd)

    return labeled_rdd.zip(scaled_features).map(
        lambda pair: LabeledPoint(pair[0].label, pair[1])
    ), scaler_model


def train_model(labeled_rdd):
    model = RandomForest.trainClassifier(
        labeled_rdd,
        numClasses=2,
        categoricalFeaturesInfo={},
        numTrees=100,
        seed=42
    )
    return model


def predict(model, scaler_model, raw_rdd):
    features_rdd = raw_rdd.map(lambda p: p.features)
    scaled_rdd   = scaler_model.transform(features_rdd)
    return scaled_rdd.map(lambda v: model.predict(v))
```

### 15.5 — Sérialisation Kryo pour les Vectors

Kryo est un sérialiseur plus rapide que Java pour les RDDs.

```python
spark = SparkSession.builder \
    .appName("MLlib-Optimized") \
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
    .config("spark.kryo.registrationRequired", "false") \
    .getOrCreate()
```

### 15.6 — Éviter les collect() sur de gros RDDs

```python
# ❌ Dangereux sur un gros RDD
all_predictions = predictions_rdd.collect()

# ✅ Prendre un échantillon représentatif
sample = predictions_rdd.take(1000)

# ✅ Sauvegarder sur disque puis analyser
predictions_rdd.saveAsTextFile("/data/predictions/")

# ✅ Agréger avant de ramener au Driver
avg_score = predictions_rdd.map(lambda p: p[0]).mean()
```

---

## 16. Interopérabilité mllib ↔ ml (DataFrame)

### Convertir un RDD[LabeledPoint] en DataFrame

```python
from pyspark.ml.linalg import Vectors as MLVectors
from pyspark.sql import Row

# RDD mllib → DataFrame ml
def labeled_point_to_row(lp):
    # Convertit le Vector mllib en Vector ml (types différents !)
    return Row(
        label=lp.label,
        features=MLVectors.dense(lp.features.toArray())
    )

df = spark.createDataFrame(train_rdd.map(labeled_point_to_row))
df.printSchema()
```

### Convertir un DataFrame en RDD[LabeledPoint]

```python
from pyspark.mllib.regression import LabeledPoint
from pyspark.mllib.linalg import Vectors as MllibVectors

# DataFrame ml → RDD mllib
rdd = df.rdd.map(
    lambda row: LabeledPoint(
        row["label"],
        MllibVectors.dense(row["features"].toArray())
    )
)
```

### Convertir les types de Vectors

```python
# ATTENTION : pyspark.ml.linalg.Vector ≠ pyspark.mllib.linalg.Vector
# Ils ont le même contenu mais ne sont pas interchangeables directement

from pyspark.mllib.linalg import Vectors as MllibVectors

# Convertir via toArray()
ml_vector   = MLVectors.dense([1.0, 2.0, 3.0])
mllib_vector = MllibVectors.dense(ml_vector.toArray())
```

### Utiliser un modèle mllib pour scorer un DataFrame

```python
# Convertir le DataFrame en RDD, scorer, puis revenir en DataFrame
scored_rdd = df.rdd.map(
    lambda row: Row(
        **row.asDict(),
        prediction=float(model.predict(
            MllibVectors.dense(row["features"].toArray())
        ))
    )
)
scored_df = spark.createDataFrame(scored_rdd)
scored_df.show(5)
```

---

## 📊 Récapitulatif — Tableau des APIs mllib

### Algorithmes supervisés

| Algorithme | Classification | Régression | Classe mllib |
|-----------|:--------------:|:----------:|--------------|
| Régression Logistique | ✅ | — | `LogisticRegressionWithLBFGS` / `WithSGD` |
| SVM | ✅ | — | `SVMWithSGD` |
| Naive Bayes | ✅ | — | `NaiveBayes` |
| Decision Tree | ✅ | ✅ | `DecisionTree` |
| Random Forest | ✅ | ✅ | `RandomForest` |
| GBT | ✅ | ✅ | `GradientBoostedTrees` |
| Régression Linéaire | — | ✅ | `LinearRegressionWithSGD` |
| Ridge | — | ✅ | `RidgeRegressionWithSGD` |
| Lasso | — | ✅ | `LassoWithSGD` |
| Isotonic | — | ✅ | `IsotonicRegression` |

### Algorithmes non supervisés

| Algorithme | Classe | Unique à mllib ? |
|-----------|--------|:----------------:|
| K-Means | `KMeans` | Non |
| Streaming K-Means | `StreamingKMeans` | ✅ Oui |
| GMM | `GaussianMixture` | Non |
| Power Iteration Clustering | `PowerIterationClustering` | ✅ Oui |
| LDA | `LDA` | Non |
| ALS | `ALS` | Non |
| FP-Growth | `FPGrowth` | ✅ Oui |
| PrefixSpan | `PrefixSpan` | ✅ Oui |

### Feature Engineering

| Transformation | Classe | Estimator (fit) ? |
|---------------|--------|:-----------------:|
| Hashing TF | `HashingTF` | Non |
| IDF | `IDF` | ✅ Oui |
| Word2Vec | `Word2Vec` | ✅ Oui |
| Standard Scaler | `StandardScaler` | ✅ Oui |
| Normalizer | `Normalizer` | Non |
| Chi-2 Selector | `ChiSqSelector` | ✅ Oui |
| Elementwise Product | `ElementwiseProduct` | Non |
| PCA | `PCA` | ✅ Oui |

---

## 🏁 Conclusion

L'API `pyspark.mllib` vous donne un accès **bas-niveau et direct** au calcul ML distribué sur RDDs. Elle reste incontournable pour :

- Les algorithmes **exclusifs** : PIC, FP-Growth, PrefixSpan, Streaming K-Means
- Le contrôle fin sur le **partitionnement et la sérialisation**
- La **compréhension profonde** de comment le ML distribué fonctionne
- Les **systèmes legacy** à maintenir

Pour tout nouveau développement ML, préférez `pyspark.ml` (DataFrames). En pratique, les deux APIs coexistent dans les systèmes de production, et la maîtrise des deux — avec leurs ponts d'interopérabilité — est ce qui distingue un Data Engineer senior.
