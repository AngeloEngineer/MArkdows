# ⚡ Documentation Pédagogique Complète — `pyspark.sql.functions`
> **Auteur pédagogique :** Data Engineer Senior | 15+ ans d'expérience Big Data  
> **Version Spark ciblée :** Apache Spark 3.4 / 3.5 (PySpark)  
> **Prérequis :** Bases solides sur les DataFrames PySpark  
> **Objectif :** Maîtriser l'intégralité des fonctions SQL de PySpark — du quotidien à l'avancé

---

> 💬 **Mot de l'auteur**  
> `pyspark.sql.functions` est le **couteau suisse absolu** de PySpark.  
> C'est le module que vous importerez dans **chaque pipeline de données** que vous écrirez.  
> Il contient plus de 300 fonctions — des arithmétiques les plus simples aux fenêtres analytiques les plus sophistiquées.  
> Ce guide vous fait passer de l'utilisation instinctive à la maîtrise raisonnée, fonction par fonction, concept par concept.  
> Une règle d'or à retenir : **toujours préférer une fonction native de ce module à une UDF Python** — les fonctions natives restent dans la JVM et sont optimisées par Catalyst. Les UDFs sortent de la JVM et sérialisent les données.

---

## 📑 Table des Matières

1. [Import et Conventions](#1-import-et-conventions)
2. [Fonctions de Colonnes — Manipulation de Base](#2-fonctions-de-colonnes--manipulation-de-base)
   - 2.1 [col, lit, expr](#21-col-lit-expr)
   - 2.2 [when / otherwise — La logique conditionnelle](#22-when--otherwise--la-logique-conditionnelle)
   - 2.3 [coalesce et nullif](#23-coalesce-et-nullif)
3. [Fonctions Mathématiques et Numériques](#3-fonctions-mathématiques-et-numériques)
   - 3.1 [Arithmétique de base](#31-arithmétique-de-base)
   - 3.2 [Arrondis et troncatures](#32-arrondis-et-troncatures)
   - 3.3 [Fonctions mathématiques avancées](#33-fonctions-mathématiques-avancées)
4. [Fonctions de Chaînes de Caractères](#4-fonctions-de-chaînes-de-caractères)
   - 4.1 [Nettoyage et casse](#41-nettoyage-et-casse)
   - 4.2 [Découpe et extraction](#42-découpe-et-extraction)
   - 4.3 [Recherche et remplacement](#43-recherche-et-remplacement)
   - 4.4 [Padding, formatage et encodage](#44-padding-formatage-et-encodage)
5. [Fonctions de Dates et Timestamps](#5-fonctions-de-dates-et-timestamps)
   - 5.1 [Création et conversion](#51-création-et-conversion)
   - 5.2 [Extraction de composantes](#52-extraction-de-composantes)
   - 5.3 [Arithmétique de dates](#53-arithmétique-de-dates)
   - 5.4 [Fonctions avancées de temps](#54-fonctions-avancées-de-temps)
6. [Fonctions d'Agrégation](#6-fonctions-dagrégation)
   - 6.1 [Agrégations classiques](#61-agrégations-classiques)
   - 6.2 [Agrégations statistiques](#62-agrégations-statistiques)
   - 6.3 [Agrégations de collections](#63-agrégations-de-collections)
7. [Fonctions de Tri et de Rang](#7-fonctions-de-tri-et-de-rang)
8. [Fonctions de Fenêtrage — Window Functions](#8-fonctions-de-fenêtrage--window-functions)
   - 8.1 [Concept et structure d'une Window](#81-concept-et-structure-dune-window)
   - 8.2 [Fonctions de ranking](#82-fonctions-de-ranking)
   - 8.3 [Fonctions analytiques](#83-fonctions-analytiques)
   - 8.4 [Fonctions de décalage temporel](#84-fonctions-de-décalage-temporel)
   - 8.5 [Agrégations glissantes](#85-agrégations-glissantes)
9. [Fonctions sur les Collections — Arrays et Maps](#9-fonctions-sur-les-collections--arrays-et-maps)
   - 9.1 [Création et manipulation d'Arrays](#91-création-et-manipulation-darrays)
   - 9.2 [Transformation d'Arrays](#92-transformation-darrays)
   - 9.3 [Fonctions sur les Maps](#93-fonctions-sur-les-maps)
10. [Fonctions sur les Structures et JSON](#10-fonctions-sur-les-structures-et-json)
11. [Fonctions de Hachage et Cryptographie](#11-fonctions-de-hachage-et-cryptographie)
12. [Fonctions Utilitaires](#12-fonctions-utilitaires)
    - 12.1 [Gestion des nulls](#121-gestion-des-nulls)
    - 12.2 [Casting et typage](#122-casting-et-typage)
    - 12.3 [Fonctions d'identification](#123-fonctions-didentification)
13. [Fonctions Aléatoires — rand, randn et échantillonnage](#13-fonctions-aléatoires--rand-randn-et-échantillonnage)
    - 13.1 [rand() et randn() — Les bases](#131--rand-et-randn--les-bases)
    - 13.2 [Échantillonnage reproductible](#132--échantillonnage-reproductible-avec-rand)
    - 13.3 [A/B Testing et attribution de groupes](#133--ab-testing-et-attribution-aléatoire-de-groupes)
    - 13.4 [Génération de données de test](#134--génération-de-données-de-test-avec-rand-et-randn)
    - 13.5 [Ajout de bruit et simulation](#135--ajout-de-bruit-pour-la-simulation-et-laugmentation-de-données)
    - 13.6 [Mélanger les lignes](#136--mélanger-aléatoirement-lordre-des-lignes-shuffle)
    - 13.7 [Tableau récapitulatif](#137--tableau-récapitulatif-des-fonctions-aléatoires)
14. [User Defined Functions — UDFs](#14-user-defined-functions--udfs)
    - 14.1 [UDF classique](#141-udf-classique)
    - 14.2 [Pandas UDF — UDF vectorisée](#142-pandas-udf--udf-vectorisée)
    - 14.3 [UDF avec types complexes](#143-udf-avec-types-complexes)
15. [Combinaisons Avancées et Patterns Réels](#15-combinaisons-avancées-et-patterns-réels)
16. [Récapitulatif — Tableau de Référence](#16-récapitulatif--tableau-de-référence)

---

## 1. Import et Conventions

### L'import standard

```python
from pyspark.sql import functions as F
```

> 💡 **Convention adoptée dans ce guide :** Nous allons utiliser l'alias `F` pour `pyspark.sql.functions`. C'est la convention la plus répandue dans l'industrie. Elle évite les collisions de noms (ex: `min`, `max`, `round` existent aussi en Python natif) et rend le code **lisible** : on sait immédiatement qu'une fonction vient de Spark.

```python
# Avec l'alias F
df.withColumn("nom_clean", F.trim(F.col("nom")))

# Versus l'import direct (peut créer des conflits)
from pyspark.sql.functions import trim, col
df.withColumn("nom_clean", trim(col("nom")))
```

### Mise en place du dataset de travail

Nous allons utiliser un dataset de transactions e-commerce tout au long de ce guide.

```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *

spark = SparkSession.builder.appName("FunctionsGuide").getOrCreate()

data = [
    (1, "Alice",  "Paris",    "Electronics", 1299.99, 2, "2024-01-15 09:30:00", [4, 5, 5],   {"livraison": "express", "retour": "30j"}),
    (2, "Bob",    "Lyon",     "Books",          24.99, 1, "2024-01-16 14:00:00", [3, 4],      {"livraison": "standard"}),
    (3, "Alice",  "Paris",    "Clothing",       89.50, 3, "2024-02-01 11:15:00", [5, 5, 4, 5],{"livraison": "express"}),
    (4, "Claire", "Bordeaux", "Electronics",   549.00, 1, "2024-02-14 16:45:00", [2, 3],      {"livraison": "standard", "retour": "15j"}),
    (5, "Bob",    "Lyon",     "Books",          18.50, 4, "2024-03-01 08:00:00", None,         {}),
    (6, "David",  "Paris",    "Clothing",      210.00, 2, "2024-03-15 19:30:00", [4],         {"livraison": "express"}),
    (7, "Alice",  "Paris",    "Electronics",   799.00, 1, "2024-03-20 10:00:00", [5, 5],      {"livraison": "express", "retour": "30j"}),
    (8, "Claire", "Bordeaux", "Books",          32.00, 5, "2024-04-01 13:00:00", [3, 3, 4],   None),
]

schema = StructType([
    StructField("id",          IntegerType()),
    StructField("client",      StringType()),
    StructField("ville",       StringType()),
    StructField("categorie",   StringType()),
    StructField("prix",        DoubleType()),
    StructField("quantite",    IntegerType()),
    StructField("date_achat",  StringType()),
    StructField("notes",       ArrayType(IntegerType())),
    StructField("options",     MapType(StringType(), StringType())),
])

df = spark.createDataFrame(data, schema)
df.show(truncate=False)
```

---

## 2. Fonctions de Colonnes — Manipulation de Base

### 2.1 col, lit, expr

Ce sont les **trois primitives fondamentales**. Tout commence avec elles.

#### `col()` — Référencer une colonne

```python
# Référencer une colonne par son nom
df.select(F.col("client")).show()
```

```python
# Équivalent avec la notation df["colonne"]
df.select(df["client"]).show()
```

```python
# col() est indispensable pour accéder à une colonne après un join ambigu
df.filter(F.col("prix") > 100)
```

#### `lit()` — Créer une valeur littérale (constante)

```python
# Ajouter une colonne constante
df.withColumn("source", F.lit("ecommerce")).show(3)
```

```python
# lit() est obligatoire dans les comparaisons avec des dates
df.filter(F.col("date_achat") > F.lit("2024-02-01"))
```

```python
# Créer une colonne numérique constante
df.withColumn("tva", F.lit(0.20)).show(3)
```

#### `expr()` — Écrire une expression SQL en chaîne

`expr()` est très puissant : il permet d'écrire des expressions **en syntaxe SQL** directement dans du code Python. Idéal pour les transformations complexes ou les cas où la syntaxe SQL est plus lisible.

```python
# Expression arithmétique en SQL
df.withColumn("total", F.expr("prix * quantite")).show(3)
```

```python
# Logique conditionnelle en SQL
df.withColumn("segment",
    F.expr("CASE WHEN prix > 500 THEN 'premium' ELSE 'standard' END")
).show(3)
```

```python
# Accès à des fonctions SQL non exposées directement
df.withColumn("prix_arrondi", F.expr("round(prix, 0)")).show(3)
```

---

### 2.2 when / otherwise — La logique conditionnelle

`when()` est l'équivalent du `IF / CASE WHEN` SQL. C'est l'une des fonctions les plus utilisées.

#### Forme de base — Une condition

```python
df.withColumn(
    "segment",
    F.when(F.col("prix") > 500, "Premium")
     .otherwise("Standard")
).show()
```

#### Chaîner plusieurs conditions

```python
df.withColumn(
    "segment",
    F.when(F.col("prix") > 1000, "Luxe")
     .when(F.col("prix") > 500,  "Premium")
     .when(F.col("prix") > 100,  "Intermédiaire")
     .otherwise("Entrée de gamme")
).show()
```

#### Conditions combinées avec `&` et `|`

```python
# ET logique
df.withColumn(
    "vip_paris",
    F.when(
        (F.col("ville") == "Paris") & (F.col("prix") > 500),
        True
    ).otherwise(False)
).show()
```

```python
# OU logique
df.withColumn(
    "grande_ville",
    F.when(
        (F.col("ville") == "Paris") | (F.col("ville") == "Lyon"),
        "Métropole"
    ).otherwise("Autre")
).show()
```

#### `when` sans `otherwise` — retourne null si aucune condition

```python
# Sans otherwise : null si aucune condition ne matche
df.withColumn(
    "alerte",
    F.when(F.col("prix") > 1000, "Prix très élevé")
    # pas de otherwise → null pour les autres lignes
).show()
```

---

### 2.3 coalesce et nullif

#### `coalesce()` — Premier non-null d'une liste

```python
# Retourne la première valeur non-nulle parmi les arguments
df.withColumn(
    "option_livraison",
    F.coalesce(
        F.col("options")["livraison"],   # 1er choix
        F.lit("standard")                # fallback si null
    )
).show(3)
```

```python
# Utile pour fusionner plusieurs colonnes sources
df.withColumn(
    "valeur_finale",
    F.coalesce(F.col("col_a"), F.col("col_b"), F.col("col_c"), F.lit(0))
)
```

#### `nullif()` — Retourne null si deux valeurs sont égales

```python
# Retourne null si la valeur est égale au second argument
df.withColumn(
    "categorie_clean",
    F.nullif(F.col("categorie"), F.lit("Unknown"))
    # si categorie == "Unknown" → null, sinon → valeur originale
).show(3)
```

#### `ifnull()` et `nvl()` — Alias de coalesce à deux arguments

```python
# Équivalent à coalesce avec exactement 2 arguments
df.withColumn("notes_clean", F.ifnull(F.col("notes"), F.lit("[]")))
```

---

## 3. Fonctions Mathématiques et Numériques

### 3.1 Arithmétique de base

Les opérateurs `+`, `-`, `*`, `/` fonctionnent directement sur les colonnes. Les fonctions suivantes complètent l'arsenal.

```python
# Valeur absolue
df.withColumn("ecart_prix", F.abs(F.col("prix") - F.lit(300))).show(3)
```

```python
# Modulo
df.withColumn("pair_impair", F.col("quantite") % 2).show(3)
```

```python
# Puissance
df.withColumn("prix_carre", F.pow(F.col("prix"), F.lit(2))).show(3)
```

```python
# Racine carrée
df.withColumn("racine_prix", F.sqrt(F.col("prix"))).show(3)
```

```python
# Signe : retourne -1, 0, ou 1
df.withColumn("signe", F.signum(F.col("prix") - F.lit(500))).show(3)
```

---

### 3.2 Arrondis et troncatures

```python
# Arrondi classique (à N décimales)
df.withColumn("prix_arrondi", F.round(F.col("prix"), 0)).show(3)
```

```python
# Arrondi à N décimales
df.withColumn("prix_2dec", F.round(F.col("prix"), 2)).show(3)
```

```python
# Plancher (floor) — toujours vers le bas
df.withColumn("prix_floor", F.floor(F.col("prix"))).show(3)
# 1299.99 → 1299
```

```python
# Plafond (ceil) — toujours vers le haut
df.withColumn("prix_ceil", F.ceil(F.col("prix"))).show(3)
# 1299.01 → 1300
```

```python
# Troncature (bround = banker's rounding — arrondi statistiquement non biaisé)
df.withColumn("prix_bround", F.bround(F.col("prix"), 1)).show(3)
```

---

### 3.3 Fonctions mathématiques avancées

```python
# Logarithme naturel
df.withColumn("log_prix", F.log(F.col("prix"))).show(3)

# Logarithme en base 10
df.withColumn("log10_prix", F.log10(F.col("prix"))).show(3)

# Logarithme en base N
df.withColumn("log2_prix", F.log(2.0, F.col("prix"))).show(3)
```

```python
# Exponentielle (e^x)
df.withColumn("exp_val", F.exp(F.col("prix"))).show(3)
```

```python
# Fonctions trigonométriques (angle en radians)
df.withColumn("sin_val", F.sin(F.col("prix"))).show(3)
df.withColumn("cos_val", F.cos(F.col("prix"))).show(3)
df.withColumn("tan_val", F.tan(F.col("prix"))).show(3)
```

```python
# Conversion degrés ↔ radians
df.withColumn("rad", F.radians(F.lit(180.0))).show(1)   # π
df.withColumn("deg", F.degrees(F.lit(3.14159))).show(1) # ~180
```

```python
# Hypot : hypoténuse de deux côtés (√(a² + b²))
df.withColumn("hyp", F.hypot(F.col("prix"), F.col("quantite").cast("double"))).show(3)
```

---

## 4. Fonctions de Chaînes de Caractères

### 4.1 Nettoyage et casse

```python
# Supprimer les espaces (début et fin)
df.withColumn("client_clean", F.trim(F.col("client"))).show(3)

# Uniquement à gauche / à droite
df.withColumn("client_l", F.ltrim(F.col("client"))).show(3)
df.withColumn("client_r", F.rtrim(F.col("client"))).show(3)
```

```python
# Conversion de casse
df.withColumn("client_lower", F.lower(F.col("client"))).show(3)
df.withColumn("client_upper", F.upper(F.col("client"))).show(3)
df.withColumn("client_title", F.initcap(F.col("client"))).show(3)
# initcap : "alice dupont" → "Alice Dupont"
```

---

### 4.2 Découpe et extraction

#### Longueur d'une chaîne

```python
# Nombre de caractères
df.withColumn("len_client", F.length(F.col("client"))).show(3)

# Nombre de bytes (utile pour les encodages multi-octets)
df.withColumn("octet_client", F.octet_length(F.col("client"))).show(3)
```

#### Extraction par position

```python
# Extraire une sous-chaîne : substring(colonne, position_départ, longueur)
# ATTENTION : la position commence à 1 (pas 0 comme en Python)
df.withColumn("initiale", F.substring(F.col("client"), 1, 1)).show(3)
# "Alice" → "A"
```

```python
# Extraire depuis la droite
df.withColumn("trois_derniers", F.substring(F.col("categorie"), -3, 3)).show(3)
```

```python
# Tout après un délimiteur : split + element_at
# Extraire le domaine d'un email
df_email = df.withColumn("email", F.concat(F.lower(F.col("client")), F.lit("@mail.com")))

df_email.withColumn(
    "domaine",
    F.element_at(F.split(F.col("email"), "@"), 2)
).show(3)
```

#### Split — Découper une chaîne en tableau

```python
# Découper en tableau selon un délimiteur
df.withColumn(
    "mots_categorie",
    F.split(F.col("categorie"), " ")
).show(3)
```

```python
# Récupérer le Nème élément après split
df.withColumn(
    "premier_mot",
    F.split(F.col("categorie"), " ")[0]   # index 0-based
).show(3)
```

```python
# Limiter le nombre de splits
df.withColumn(
    "parts",
    F.split(F.col("categorie"), " ", 2)   # max 2 parties
).show(3)
```

#### Localiser une sous-chaîne

```python
# Position d'une sous-chaîne (1-based, 0 si non trouvé)
df.withColumn(
    "pos_e",
    F.locate("e", F.col("client"))
).show(3)
# "Alice" → 3 (position du 'e')
```

```python
# Position à partir d'une position de départ
df.withColumn(
    "pos_e_from_2",
    F.locate("e", F.col("client"), pos=2)
).show(3)
```

---

### 4.3 Recherche et remplacement

#### `regexp_replace()` — Remplacement par regex

```python
# Supprimer les chiffres d'une chaîne
df.withColumn(
    "sans_chiffres",
    F.regexp_replace(F.col("client"), "[0-9]", "")
).show(3)
```

```python
# Normaliser les espaces multiples
df.withColumn(
    "espaces_clean",
    F.regexp_replace(F.col("client"), "\\s+", " ")
).show(3)
```

#### `regexp_extract()` — Extraction par regex

```python
# Extraire les chiffres d'une chaîne mixte
df_mixed = df.withColumn("info", F.lit("Ref: 12345-ABC"))

df_mixed.withColumn(
    "reference",
    F.regexp_extract(F.col("info"), "(\\d+)", 1)
    # groupe 1 = les chiffres
).show(3)
```

```python
# Extraire plusieurs groupes avec regexp_extract_all (Spark 3.1+)
df_mixed.withColumn(
    "tous_chiffres",
    F.regexp_extract_all(F.col("info"), F.lit("(\\d+)"), 1)
).show(3)
```

#### `translate()` — Remplacement caractère par caractère

```python
# Remplacer des caractères un à un (comme tr en bash)
df.withColumn(
    "sans_accents",
    F.translate(F.col("client"), "éèêàâùû", "eeeaauu")
).show(3)
```

#### `replace()` — Remplacement exact de sous-chaîne (Spark 3.5+)

```python
df.withColumn(
    "cat_renamed",
    F.replace(F.col("categorie"), F.lit("Electronics"), F.lit("High-Tech"))
).show(3)
```

---

### 4.4 Padding, formatage et encodage

#### Padding — Compléter une chaîne

```python
# Compléter à gauche avec un caractère
df.withColumn(
    "id_padded",
    F.lpad(F.col("id").cast("string"), 6, "0")
).show(3)
# 1 → "000001"
```

```python
# Compléter à droite avec un caractère
df.withColumn(
    "categorie_padded",
    F.rpad(F.col("categorie"), 15, ".")
).show(3)
# "Books" → "Books.........."
```

#### Répétition et concaténation

```python
# Répéter une chaîne N fois
df.withColumn("separateur", F.repeat(F.lit("-"), 10)).show(3)
# "----------"
```

```python
# Concaténer des colonnes (les nulls propagent null)
df.withColumn(
    "identifiant",
    F.concat(F.col("client"), F.lit("_"), F.col("ville"))
).show(3)
```

```python
# Concaténer avec séparateur (les nulls sont ignorés)
df.withColumn(
    "identifiant",
    F.concat_ws(" | ", F.col("client"), F.col("ville"), F.col("categorie"))
).show(3)
```

#### Formatage numérique en chaîne

```python
# Formater un nombre en chaîne avec pattern Java
df.withColumn(
    "prix_formate",
    F.format_number(F.col("prix"), 2)
).show(3)
# 1299.99 → "1,299.99"
```

```python
# Format printf-style
df.withColumn(
    "message",
    F.format_string("Client %s a dépensé %.2f€", F.col("client"), F.col("prix"))
).show(3)
```

#### Encodage

```python
# Base64
df.withColumn("encoded", F.base64(F.col("client").cast("binary"))).show(3)
df.withColumn("decoded", F.unbase64(F.col("encoded")).cast("string")).show(3)
```

```python
# URL encode / decode
df.withColumn("url_encoded", F.url_encode(F.col("client"))).show(3)
df.withColumn("url_decoded", F.url_decode(F.col("url_encoded"))).show(3)
```

---

## 5. Fonctions de Dates et Timestamps

### 5.1 Création et conversion

#### Obtenir la date et l'heure actuelles

```python
# Date du jour (sans heure)
df.withColumn("aujourd_hui", F.current_date()).show(3)

# Timestamp courant (avec heure)
df.withColumn("maintenant", F.current_timestamp()).show(3)
```

#### Convertir une chaîne en Date / Timestamp

```python
# Créer la colonne de date à partir de la chaîne
df_dated = df.withColumn(
    "date_ts",
    F.to_timestamp(F.col("date_achat"), "yyyy-MM-dd HH:mm:ss")
)
```

```python
# Extraire uniquement la date (sans heure)
df_dated = df_dated.withColumn(
    "date_only",
    F.to_date(F.col("date_ts"))
)
```

```python
# Convertir une date en chaîne formatée
df_dated.withColumn(
    "date_affichage",
    F.date_format(F.col("date_ts"), "dd/MM/yyyy à HH'h'mm")
).show(3)
# "15/01/2024 à 09h30"
```

#### Conversion depuis un timestamp Unix (epoch)

```python
# Secondes depuis epoch → timestamp
df.withColumn(
    "ts_from_unix",
    F.from_unixtime(F.lit(1705312200))
).show(1)

# Timestamp → secondes depuis epoch
df_dated.withColumn(
    "unix_epoch",
    F.unix_timestamp(F.col("date_ts"))
).show(3)
```

---

### 5.2 Extraction de composantes

Une fois la date convertie, on peut en extraire chaque composante.

```python
df_dated.withColumn("annee",        F.year(F.col("date_ts"))).show(3)
df_dated.withColumn("mois",         F.month(F.col("date_ts"))).show(3)
df_dated.withColumn("jour",         F.dayofmonth(F.col("date_ts"))).show(3)
df_dated.withColumn("heure",        F.hour(F.col("date_ts"))).show(3)
df_dated.withColumn("minute",       F.minute(F.col("date_ts"))).show(3)
df_dated.withColumn("seconde",      F.second(F.col("date_ts"))).show(3)
```

```python
# Composantes utiles pour l'analyse temporelle
df_dated.withColumn("trimestre",    F.quarter(F.col("date_ts"))).show(3)
df_dated.withColumn("semaine",      F.weekofyear(F.col("date_ts"))).show(3)
df_dated.withColumn("jour_annee",   F.dayofyear(F.col("date_ts"))).show(3)
df_dated.withColumn("jour_semaine", F.dayofweek(F.col("date_ts"))).show(3)
# dayofweek : 1=dimanche, 2=lundi, ..., 7=samedi (convention Spark)
```

---

### 5.3 Arithmétique de dates

```python
# Différence en jours entre deux dates
df_dated.withColumn(
    "jours_depuis_achat",
    F.datediff(F.current_date(), F.col("date_only"))
).show(3)
```

```python
# Différence en mois (valeur décimale)
df_dated.withColumn(
    "mois_depuis_achat",
    F.months_between(F.current_date(), F.col("date_only"))
).show(3)
```

```python
# Ajouter des jours
df_dated.withColumn(
    "livraison",
    F.date_add(F.col("date_only"), 5)    # +5 jours
).show(3)
```

```python
# Soustraire des jours
df_dated.withColumn(
    "date_moins_une_semaine",
    F.date_sub(F.col("date_only"), 7)   # -7 jours
).show(3)
```

```python
# Ajouter des mois
df_dated.withColumn(
    "renouvellement",
    F.add_months(F.col("date_only"), 12)   # +12 mois
).show(3)
```

---

### 5.4 Fonctions avancées de temps

```python
# Premier jour du mois
df_dated.withColumn(
    "debut_mois",
    F.trunc(F.col("date_only"), "MM")
).show(3)
```

```python
# Premier jour de l'année
df_dated.withColumn(
    "debut_annee",
    F.trunc(F.col("date_only"), "year")
).show(3)
```

```python
# Dernier jour du mois
df_dated.withColumn(
    "fin_mois",
    F.last_day(F.col("date_only"))
).show(3)
```

```python
# Prochain jour de la semaine (1=dimanche, 2=lundi, ...)
df_dated.withColumn(
    "prochain_lundi",
    F.next_day(F.col("date_only"), "Monday")
).show(3)
```

```python
# Conversion de fuseaux horaires
df_dated.withColumn(
    "heure_new_york",
    F.convert_timezone(F.lit("Europe/Paris"), F.lit("America/New_York"), F.col("date_ts"))
).show(3)
```

---

## 6. Fonctions d'Agrégation

Les fonctions d'agrégation sont utilisées dans un contexte `groupBy().agg()` ou avec des Window Functions.

### 6.1 Agrégations classiques

```python
from pyspark.sql import functions as F

# Comptage
df.groupBy("categorie").agg(F.count("*").alias("nb_transactions")).show()
df.groupBy("categorie").agg(F.count("notes").alias("nb_avec_notes")).show()  # exclut les nulls
df.groupBy("categorie").agg(F.countDistinct("client").alias("nb_clients")).show()
```

```python
# Somme et moyenne
df.groupBy("categorie").agg(
    F.sum("prix").alias("total_ventes"),
    F.avg("prix").alias("prix_moyen"),
    F.mean("prix").alias("prix_mean")   # alias de avg
).show()
```

```python
# Min, Max
df.groupBy("categorie").agg(
    F.min("prix").alias("prix_min"),
    F.max("prix").alias("prix_max"),
    F.max("date_achat").alias("derniere_vente")
).show()
```

```python
# Somme pondérée manuelle
df.groupBy("categorie").agg(
    F.sum(F.col("prix") * F.col("quantite")).alias("chiffre_affaires")
).show()
```

---

### 6.2 Agrégations statistiques

```python
# Écart-type et variance
df.groupBy("categorie").agg(
    F.stddev("prix").alias("ecart_type"),          # écart-type d'échantillon
    F.stddev_pop("prix").alias("ecart_type_pop"),  # écart-type de population
    F.variance("prix").alias("variance"),
    F.var_pop("prix").alias("variance_pop")
).show()
```

```python
# Médiane et percentiles
df.groupBy("categorie").agg(
    F.percentile_approx("prix", 0.5).alias("mediane"),
    F.percentile_approx("prix", [0.25, 0.5, 0.75]).alias("quartiles")
).show(truncate=False)
```

```python
# Coefficient de corrélation entre deux colonnes
df.agg(
    F.corr("prix", "quantite").alias("correlation_prix_quantite")
).show()
```

```python
# Covariance
df.agg(
    F.covar_samp("prix", "quantite").alias("covariance_echantillon"),
    F.covar_pop("prix", "quantite").alias("covariance_population")
).show()
```

```python
# Skewness et Kurtosis (mesures de forme de la distribution)
df.agg(
    F.skewness("prix").alias("asymetrie"),
    F.kurtosis("prix").alias("kurtosis")
).show()
```

---

### 6.3 Agrégations de collections

Ces fonctions **collectent les valeurs** d'un groupe en une liste — très utiles pour créer des features ML ou des résumés.

```python
# Collecter toutes les valeurs en une liste (avec doublons)
df.groupBy("client").agg(
    F.collect_list("categorie").alias("categories_achetees")
).show(truncate=False)
```

```
+------+------------------------------------+
|client|categories_achetees                 |
+------+------------------------------------+
|Alice |[Electronics, Clothing, Electronics]|  ← doublons présents
|Bob   |[Books, Books]                      |
+------+------------------------------------+
```

```python
# Collecter les valeurs uniques en une liste (sans doublons)
df.groupBy("client").agg(
    F.collect_set("categorie").alias("categories_uniques")
).show(truncate=False)
```

```
+------+------------------------+
|client|categories_uniques      |
+------+------------------------+
|Alice |[Electronics, Clothing] |  ← doublons supprimés
|Bob   |[Books]                 |
+------+------------------------+
```

```python
# Concaténer en une chaîne
df.groupBy("client").agg(
    F.concat_ws(", ", F.collect_list("categorie")).alias("historique")
).show(truncate=False)
```

```python
# Premier et dernier élément du groupe (ordre dépendant des partitions)
df.groupBy("client").agg(
    F.first("prix", ignorenulls=True).alias("premier_prix"),
    F.last("prix",  ignorenulls=True).alias("dernier_prix")
).show()
```

---

## 7. Fonctions de Tri et de Rang

Ces fonctions servent à contrôler l'**ordre** dans les sélections et les agrégations.

```python
# Tri croissant (défaut)
df.orderBy(F.col("prix")).show(3)

# Tri décroissant
df.orderBy(F.col("prix").desc()).show(3)

# Tri sur plusieurs colonnes
df.orderBy(
    F.col("categorie").asc(),
    F.col("prix").desc()
).show()
```

```python
# Placer les nulls en premier ou en dernier
df.orderBy(F.col("prix").desc_nulls_last()).show()
df.orderBy(F.col("prix").asc_nulls_first()).show()
```

```python
# Dans une agrégation : trier la liste collectée
df.groupBy("client").agg(
    F.sort_array(F.collect_list("prix")).alias("prix_tries")
).show(truncate=False)
```

---

## 8. Fonctions de Fenêtrage — Window Functions

> 🧠 **Concept clé :** Les Window Functions calculent une valeur pour chaque ligne **en tenant compte d'un ensemble de lignes voisines** (la "fenêtre"), sans réduire le nombre de lignes. C'est la différence fondamentale avec `groupBy()` qui agrège et réduit.

### 8.1 Concept et structure d'une Window

```python
from pyspark.sql.window import Window

# Une fenêtre se définit en 3 parties :
# 1. partitionBy : divise les données en groupes (comme groupBy)
# 2. orderBy     : trie les lignes dans chaque partition
# 3. rowsBetween / rangeBetween : délimite la fenêtre glissante

# Fenêtre la plus simple : juste une partition
w = Window.partitionBy("categorie")

# Fenêtre avec tri
w = Window.partitionBy("categorie").orderBy("prix")

# Fenêtre avec plage de lignes
w = Window.partitionBy("categorie") \
          .orderBy("prix") \
          .rowsBetween(-2, 2)   # de 2 lignes avant à 2 lignes après
```

---

### 8.2 Fonctions de ranking

Ces fonctions **numérotent ou classent** les lignes dans chaque partition.

#### `row_number()` — Numéro de ligne unique et continu

```python
w_rank = Window.partitionBy("categorie").orderBy(F.col("prix").desc())

df.withColumn("rang", F.row_number().over(w_rank)).show()
```

```
+-----------+------+-------+----+
|  categorie|client|   prix|rang|
+-----------+------+-------+----+
|      Books| Alice| 32.00 |   1|
|      Books|   Bob| 24.99 |   2|
|      Books|   Bob| 18.50 |   3|
|Electronics| Alice|1299.99|   1|
|Electronics| Alice| 799.00|   2|
|Electronics|Claire| 549.00|   3|
+-----------+------+-------+----+
```

#### `rank()` — Rang avec ex aequo et sauts

```python
# Deux valeurs égales reçoivent le même rang, le suivant est sauté
df.withColumn("rang", F.rank().over(w_rank)).show()
# Ex : 1, 1, 3 (le rang 2 est sauté)
```

#### `dense_rank()` — Rang avec ex aequo sans sauts

```python
# Deux valeurs égales reçoivent le même rang, le suivant est immédiat
df.withColumn("rang", F.dense_rank().over(w_rank)).show()
# Ex : 1, 1, 2 (pas de saut)
```

#### `percent_rank()` et `ntile()` — Rang relatif et quantiles

```python
# Rang relatif entre 0 et 1
df.withColumn("pct_rang", F.percent_rank().over(w_rank)).show()

# Diviser en N groupes (quartiles, déciles, etc.)
df.withColumn("quartile", F.ntile(4).over(w_rank)).show()
# 1 = premier quartile, 4 = quatrième quartile
```

---

### 8.3 Fonctions analytiques

#### `cume_dist()` — Distribution cumulative

```python
# Fraction des lignes avec une valeur ≤ à la valeur courante
w_dist = Window.partitionBy("categorie").orderBy("prix")

df.withColumn("cume_dist", F.cume_dist().over(w_dist)).show()
```

---

### 8.4 Fonctions de décalage temporel

Ces fonctions permettent d'**accéder aux valeurs de lignes voisines** — indispensables pour les séries temporelles.

#### `lag()` — Valeur de la ligne précédente

```python
w_time = Window.partitionBy("client").orderBy("date_achat")

# Valeur de la ligne d'avant (1 ligne de décalage)
df.withColumn(
    "prix_precedent",
    F.lag("prix", 1).over(w_time)
).show()
```

```python
# Calculer la variation par rapport à la commande précédente
df.withColumn(
    "variation_prix",
    F.col("prix") - F.lag("prix", 1).over(w_time)
).show()
```

```python
# Avec une valeur par défaut si pas de ligne précédente
df.withColumn(
    "prix_precedent",
    F.lag("prix", 1, 0.0).over(w_time)  # 0.0 si première ligne
).show()
```

#### `lead()` — Valeur de la ligne suivante

```python
# Valeur de la prochaine ligne
df.withColumn(
    "prochain_prix",
    F.lead("prix", 1).over(w_time)
).show()
```

```python
# Voir 2 lignes en avance
df.withColumn(
    "prix_dans_2",
    F.lead("prix", 2).over(w_time)
).show()
```

---

### 8.5 Agrégations glissantes

Les agrégations glissantes calculent une valeur sur une **plage de lignes** autour de chaque ligne.

#### `rowsBetween()` — Fenêtre en nombre de lignes

```python
# Moyenne mobile sur 3 lignes (1 avant, courante, 1 après)
w_moving = Window.partitionBy("client") \
                 .orderBy("date_achat") \
                 .rowsBetween(-1, 1)

df.withColumn(
    "prix_moy_mobile",
    F.avg("prix").over(w_moving)
).show()
```

```python
# Somme cumulative depuis le début
w_cumul = Window.partitionBy("client") \
                .orderBy("date_achat") \
                .rowsBetween(Window.unboundedPreceding, 0)

df.withColumn(
    "total_cumul",
    F.sum("prix").over(w_cumul)
).show()
```

```python
# Max glissant sur les 3 dernières lignes
w_max = Window.partitionBy("client") \
              .orderBy("date_achat") \
              .rowsBetween(-2, 0)

df.withColumn("max_3_derniers", F.max("prix").over(w_max)).show()
```

#### `rangeBetween()` — Fenêtre par valeur (pas par position)

```python
# Sur les lignes dont le prix est dans un intervalle de ±100 par rapport au prix courant
w_range = Window.partitionBy("categorie") \
                .orderBy("prix") \
                .rangeBetween(-100, 100)

df.withColumn(
    "moy_prix_voisins",
    F.avg("prix").over(w_range)
).show()
```

#### Accéder à la première et dernière valeur de la partition

```python
w_partition = Window.partitionBy("client").orderBy("date_achat")

df.withColumn(
    "premiere_commande_prix",
    F.first("prix").over(Window.partitionBy("client"))
).withColumn(
    "derniere_commande_prix",
    F.last("prix").over(
        w_partition.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
    )
).show()
```

---

## 9. Fonctions sur les Collections — Arrays et Maps

### 9.1 Création et manipulation d'Arrays

#### Créer un Array

```python
# Créer un array depuis des colonnes
df.withColumn(
    "infos",
    F.array(F.col("client"), F.col("ville"), F.col("categorie"))
).show(3, truncate=False)
```

```python
# Créer un array de valeurs littérales
df.withColumn("niveaux", F.array(F.lit(1), F.lit(2), F.lit(3))).show(3)
```

#### Accéder aux éléments

```python
# Accès par index (0-based)
df.withColumn("premiere_note", F.col("notes")[0]).show(3)

# element_at (1-based, accepte index négatifs)
df.withColumn("premiere_note", F.element_at(F.col("notes"), 1)).show(3)
df.withColumn("derniere_note", F.element_at(F.col("notes"), -1)).show(3)
```

#### Informations sur l'Array

```python
# Taille du tableau
df.withColumn("nb_notes", F.size(F.col("notes"))).show(3)

# Vérifier si une valeur est dans le tableau
df.withColumn("a_note_5", F.array_contains(F.col("notes"), 5)).show(3)

# Position d'un élément (1-based, 0 si absent)
df.withColumn("pos_note_5", F.array_position(F.col("notes"), 5)).show(3)
```

#### Opérations ensemblistes sur Arrays

```python
# Union de deux arrays
df.withColumn(
    "union_arr",
    F.array_union(F.col("notes"), F.array(F.lit(1), F.lit(2)))
).show(3, truncate=False)
```

```python
# Intersection
df.withColumn(
    "intersection_arr",
    F.array_intersect(F.col("notes"), F.array(F.lit(4), F.lit(5)))
).show(3, truncate=False)
```

```python
# Différence (éléments dans arr1 mais pas dans arr2)
df.withColumn(
    "difference_arr",
    F.array_except(F.col("notes"), F.array(F.lit(5)))
).show(3, truncate=False)
```

#### Supprimer et dédoublonner

```python
# Supprimer une valeur du tableau
df.withColumn(
    "sans_5",
    F.array_remove(F.col("notes"), 5)
).show(3, truncate=False)
```

```python
# Supprimer les nulls
df.withColumn(
    "notes_sans_null",
    F.array_compact(F.col("notes"))   # Spark 3.4+
).show(3, truncate=False)
```

```python
# Dédoublonner le tableau
df.withColumn(
    "notes_uniques",
    F.array_distinct(F.col("notes"))
).show(3, truncate=False)
```

#### Trier un Array

```python
# Tri croissant
df.withColumn("notes_triees", F.sort_array(F.col("notes"))).show(3)

# Tri décroissant
df.withColumn("notes_triees_desc", F.sort_array(F.col("notes"), asc=False)).show(3)
```

---

### 9.2 Transformation d'Arrays

#### `explode()` — Aplatir un tableau : une ligne par élément

```python
# explode : ignore les arrays vides et les nulls
df.select("client", F.explode(F.col("notes")).alias("note")).show()
```

```
+------+----+
|client|note|
+------+----+
| Alice|   4|
| Alice|   5|
| Alice|   5|
|   Bob|   3|
|   Bob|   4|
+------+----+
```

```python
# explode_outer : garde les lignes avec array vide ou null (note = null)
df.select("client", F.explode_outer(F.col("notes")).alias("note")).show()
```

```python
# posexplode : retourne aussi l'index de chaque élément
df.select(
    "client",
    F.posexplode(F.col("notes")).alias("index", "note")
).show()
```

#### `flatten()` — Aplatir un tableau de tableaux

```python
# [[1,2], [3,4]] → [1,2,3,4]
df_nested_arr = spark.createDataFrame(
    [([[1, 2], [3, 4]],), ([[5], [6, 7, 8]],)],
    ["nested"]
)
df_nested_arr.withColumn("flat", F.flatten(F.col("nested"))).show(truncate=False)
```

#### `transform()` — Appliquer une fonction à chaque élément (Spark 3.1+)

```python
# Doubler chaque note
df.withColumn(
    "notes_x2",
    F.transform(F.col("notes"), lambda x: x * 2)
).show(3, truncate=False)
```

```python
# Appliquer un calcul plus complexe
df.withColumn(
    "notes_normalisees",
    F.transform(F.col("notes"), lambda x: (x - F.lit(1)) / F.lit(4))
).show(3, truncate=False)
```

#### `filter()` sur Array — Filtrer les éléments

```python
# Garder uniquement les notes ≥ 4
df.withColumn(
    "bonnes_notes",
    F.filter(F.col("notes"), lambda x: x >= 4)
).show(3, truncate=False)
```

#### `aggregate()` — Réduire un tableau à une valeur

```python
# Calculer la somme des notes
df.withColumn(
    "somme_notes",
    F.aggregate(
        F.col("notes"),
        F.lit(0),              # valeur initiale de l'accumulateur
        lambda acc, x: acc + x # fonction de réduction
    )
).show(3)
```

```python
# Calculer la moyenne manuellement
df.withColumn(
    "moy_notes",
    F.aggregate(
        F.col("notes"),
        F.lit(0.0),
        lambda acc, x: acc + x,
        lambda acc: acc / F.size(F.col("notes"))  # finalisation
    )
).show(3)
```

#### `zip_with()` — Combiner deux tableaux

```python
arr_df = spark.createDataFrame(
    [([1, 2, 3], [10, 20, 30]),],
    ["a", "b"]
)

# Additionner élément par élément
arr_df.withColumn(
    "somme",
    F.zip_with(F.col("a"), F.col("b"), lambda x, y: x + y)
).show(truncate=False)
# [11, 22, 33]
```

#### `arrays_zip()` — Créer un tableau de structs

```python
arr_df.withColumn(
    "zipped",
    F.arrays_zip(F.col("a"), F.col("b"))
).show(truncate=False)
# [{a:1,b:10}, {a:2,b:20}, {a:3,b:30}]
```

---

### 9.3 Fonctions sur les Maps

#### Créer une Map

```python
# Créer depuis des clés et valeurs alternées
df.withColumn(
    "ma_map",
    F.create_map(
        F.lit("client"),    F.col("client"),
        F.lit("categorie"), F.col("categorie")
    )
).show(3, truncate=False)
```

```python
# Créer depuis des arrays de clés et valeurs
keys = F.array(F.lit("k1"), F.lit("k2"))
vals = F.array(F.lit("v1"), F.lit("v2"))

df.withColumn("ma_map", F.map_from_arrays(keys, vals)).show(3)
```

#### Accéder aux éléments

```python
# Accès par clé
df.withColumn("livraison", F.col("options")["livraison"]).show(3)

# element_at pour les maps
df.withColumn(
    "livraison",
    F.element_at(F.col("options"), "livraison")
).show(3)

# map_keys et map_values
df.withColumn("cles",    F.map_keys(F.col("options"))).show(3)
df.withColumn("valeurs", F.map_values(F.col("options"))).show(3)
```

#### Taille et vérification

```python
# Nombre d'entrées dans la map
df.withColumn("nb_options", F.map_size(F.col("options"))).show(3)   # Spark 3.5+

# Vérifier si une clé existe
df.withColumn(
    "a_retour",
    F.map_contains_key(F.col("options"), "retour")   # Spark 3.3+
).show(3)
```

#### Transformer et filtrer une Map

```python
# Appliquer une transformation sur les valeurs
df.withColumn(
    "options_upper",
    F.transform_values(F.col("options"), lambda k, v: F.upper(v))
).show(3, truncate=False)
```

```python
# Filtrer les entrées d'une map
df.withColumn(
    "options_filtrees",
    F.map_filter(F.col("options"), lambda k, v: k == "livraison")
).show(3, truncate=False)
```

```python
# Fusionner deux maps
df.withColumn(
    "options_enrichies",
    F.map_concat(F.col("options"), F.create_map(F.lit("pays"), F.lit("France")))
).show(3, truncate=False)
```

#### Exploser une Map

```python
# explode sur une map : une ligne par paire (clé, valeur)
df.select(
    "client",
    F.explode(F.col("options")).alias("cle", "valeur")
).show()
```

```
+------+-----------+--------+
|client|        cle|  valeur|
+------+-----------+--------+
| Alice|  livraison| express|
| Alice|     retour|     30j|
|   Bob|  livraison|standard|
+------+-----------+--------+
```

---

## 10. Fonctions sur les Structures et JSON

### `struct()` — Créer un StructType

```python
# Grouper plusieurs colonnes en une structure
df.withColumn(
    "adresse",
    F.struct(
        F.col("ville").alias("ville"),
        F.lit("France").alias("pays")
    )
).select("client", "adresse").show(3, truncate=False)
```

### `to_json()` et `from_json()` — Sérialisation JSON

```python
# Convertir une colonne struct en chaîne JSON
df_with_struct = df.withColumn(
    "adresse",
    F.struct(F.col("ville"), F.lit("France").alias("pays"))
)

df_with_struct.withColumn(
    "adresse_json",
    F.to_json(F.col("adresse"))
).select("client", "adresse_json").show(3, truncate=False)
# {"ville":"Paris","pays":"France"}
```

```python
# Parser une chaîne JSON en struct
from pyspark.sql.types import StructType, StructField, StringType

json_schema = StructType([
    StructField("ville", StringType()),
    StructField("pays",  StringType()),
])

df_json = df.withColumn("json_str", F.lit('{"ville":"Paris","pays":"France"}'))

df_json.withColumn(
    "adresse_parsed",
    F.from_json(F.col("json_str"), json_schema)
).select("client", "adresse_parsed.ville", "adresse_parsed.pays").show(3)
```

### `get_json_object()` — Extraire sans schéma

```python
# Accès direct à un champ via JSONPath
df.withColumn("json_col", F.lit('{"client":"Alice","score":95}')) \
  .withColumn("score", F.get_json_object(F.col("json_col"), "$.score")) \
  .show(3)
```

### `json_tuple()` — Extraire plusieurs champs à la fois

```python
df.withColumn("json_col", F.lit('{"a":"val_a","b":"val_b"}')) \
  .select(F.json_tuple(F.col("json_col"), "a", "b").alias("a", "b")) \
  .show(3)
```

### `schema_of_json()` — Inférer le schéma d'un JSON

```python
# Inférer automatiquement le schéma d'un exemple JSON
schema_str = df.select(
    F.schema_of_json(F.lit('{"ville":"Paris","code":75001}'))
).first()[0]
print(schema_str)
# STRUCT<code: BIGINT, ville: STRING>
```

---

## 11. Fonctions de Hachage et Cryptographie

### Hachage standard

```python
# MD5 (128 bits) — rapide mais pas cryptographiquement sûr
df.withColumn("hash_md5",    F.md5(F.col("client").cast("binary"))).show(3)

# SHA-1 (160 bits)
df.withColumn("hash_sha1",   F.sha1(F.col("client").cast("binary"))).show(3)

# SHA-2 (256 ou 512 bits) — sûr cryptographiquement
df.withColumn("hash_sha256", F.sha2(F.col("client").cast("binary"), 256)).show(3)
df.withColumn("hash_sha512", F.sha2(F.col("client").cast("binary"), 512)).show(3)
```

### Hachage non cryptographique (pour partitionnement / bucket)

```python
# hash() : entier 32 bits (MurmurHash3) — rapide, pour partitionnement
df.withColumn("hash_int", F.hash(F.col("client"), F.col("ville"))).show(3)

# xxhash64() : entier 64 bits — encore plus rapide
df.withColumn("hash_64", F.xxhash64(F.col("client"), F.col("categorie"))).show(3)
```

> 💡 **Cas d'usage :** `hash()` et `xxhash64()` sont utilisés pour créer des **bucket joins** performants ou pour distribuer uniformément des données entre partitions. `sha2()` est utilisé pour **pseudonymiser** des données personnelles (RGPD).

---

## 12. Fonctions Utilitaires

### 12.1 Gestion des nulls

```python
# Vérifier si une valeur est nulle
df.withColumn("prix_null", F.isnull(F.col("prix"))).show(3)    # alias de isNull()

# Vérifier si un float est NaN (différent de null !)
df.withColumn("est_nan", F.isnan(F.col("prix"))).show(3)

# Remplacer les NaN par null (pour les unifier)
df.withColumn("prix_clean", F.nanvl(F.col("prix"), F.lit(None))).show(3)
```

### 12.2 Casting et typage

```python
# cast() via la fonction (équivalent à col.cast())
df.withColumn("prix_int", F.col("prix").cast("integer")).show(3)

# Vérifier le type au runtime
from pyspark.sql.types import DoubleType
print(df.schema["prix"].dataType == DoubleType())
```

### 12.3 Fonctions d'identification

```python
# Identifiant de partition (utile pour le debug de distribution)
df.withColumn("partition_id", F.spark_partition_id()).show(3)

# Identifiant unique monotone (attention : pas forcément consécutif)
df.withColumn("uid", F.monotonically_increasing_id()).show()
```

```python
# Numéro de ligne global (utilise une Window sans partition)
from pyspark.sql.window import Window

w_global = Window.orderBy(F.col("id"))
df.withColumn("row_num", F.row_number().over(w_global)).show()
```

```python
# Générer un UUID aléatoire
df.withColumn("uuid", F.uuid()).show(3)  # Spark 4.0+

# Alternative compatible Spark 3.x
df.withColumn("uuid", F.expr("uuid()")).show(3)
```

---

## 13. Fonctions Aléatoires — rand, randn et échantillonnage

> 🎲 **Contexte :** `rand()` et `randn()` génèrent des valeurs aléatoires **par ligne**, de façon **distribuée** — chaque executor produit ses propres valeurs. Elles sont indispensables pour l'échantillonnage reproductible, l'A/B testing, la simulation de données, et les splits train/test sans passer par des UDFs.

### 13.1 — rand() et randn() — Les bases

#### `rand()` — Distribution uniforme entre 0 et 1

```python
# Valeur aléatoire entre 0.0 et 1.0 pour chaque ligne
df.withColumn("aleatoire", F.rand()).show(3)
```

```python
# Avec un seed pour la reproductibilité
# Même seed → mêmes valeurs à chaque exécution
df.withColumn("aleatoire", F.rand(seed=42)).show(3)
```

> ⚠️ **Attention au seed en environnement distribué :** Le seed garantit la reproductibilité **si le nombre de partitions et leur contenu ne changent pas**. Un `repartition()` entre deux exécutions peut produire des résultats différents même avec le même seed.

#### `randn()` — Distribution normale (Gaussienne)

```python
# Valeur aléatoire selon une loi normale centrée réduite
# moyenne = 0, écart-type = 1
df.withColumn("bruit_gaussien", F.randn(seed=0)).show(3)
```

```python
# Simuler une loi normale avec moyenne μ et écart-type σ
# Formule : μ + σ * randn()
mu    = 50.0
sigma = 10.0

df.withColumn(
    "score_simule",
    F.round(F.lit(mu) + F.lit(sigma) * F.randn(seed=7), 2)
).show(3)
```

---

### 13.2 — Échantillonnage reproductible avec rand()

> 💡 **Cas d'usage majeur :** Créer un split **train / test / validation** reproductible sans `randomSplit()` — utile quand on veut garder le contrôle total sur la logique de découpe.

#### Split train / test basique

```python
# Ajouter un score aléatoire à chaque ligne
df_with_rand = df.withColumn("_rand", F.rand(seed=42))

# Découper : 80% train, 20% test
df_train = df_with_rand.filter(F.col("_rand") <= 0.8).drop("_rand")
df_test  = df_with_rand.filter(F.col("_rand")  > 0.8).drop("_rand")

print("Train:", df_train.count())
print("Test :", df_test.count())
```

#### Split train / validation / test à trois parties

```python
df_with_rand = df.withColumn("_rand", F.rand(seed=42))

df_train = df_with_rand.filter(F.col("_rand") <= 0.70).drop("_rand")
df_val   = df_with_rand.filter(F.col("_rand").between(0.70, 0.85)).drop("_rand")
df_test  = df_with_rand.filter(F.col("_rand")  > 0.85).drop("_rand")
```

> 💡 **Pourquoi cette méthode plutôt que `randomSplit()` ?**  
> `randomSplit()` est plus simple mais recalcule le split à chaque action sur le RDD sous-jacent (deux actions = deux splits différents si le DataFrame n'est pas caché). La méthode `rand()` + `filter()` est **déterministe une fois le `_rand` matérialisé** — surtout si vous faites un `cache()` avant de filtrer.

---

### 13.3 — A/B Testing et attribution aléatoire de groupes

L'attribution aléatoire de groupes est l'un des usages les plus fréquents en Data Engineering produit.

#### Attribution en deux groupes (50/50)

```python
df_ab = df.withColumn(
    "groupe_ab",
    F.when(F.rand(seed=99) < 0.5, "A").otherwise("B")
)

df_ab.groupBy("groupe_ab").count().show()
```

#### Attribution en plusieurs groupes avec des proportions différentes

```python
# 60% groupe Control, 25% groupe Test_1, 15% groupe Test_2
df_multi = df.withColumn("_r", F.rand(seed=123)).withColumn(
    "groupe",
    F.when(F.col("_r") < 0.60, "Control")
     .when(F.col("_r") < 0.85, "Test_1")   # 0.60 + 0.25
     .otherwise("Test_2")                   # les 15% restants
).drop("_r")

df_multi.groupBy("groupe").count().show()
```

```
+-------+-----+
| groupe|count|
+-------+-----+
|Control|    5|
| Test_1|    2|
| Test_2|    1|
+-------+-----+
```

---

### 13.4 — Génération de données de test avec rand() et randn()

Cas fréquent : générer un grand dataset synthétique pour tester un pipeline ou benchmarker des performances.

#### Générer un dataset de N lignes

```python
from pyspark.sql.functions import spark_partition_id

# Créer un DataFrame de N lignes vides (range est très efficace)
N = 1_000_000
df_synth = spark.range(N).toDF("id")
```

```python
# Enrichir avec des features simulées
df_synth = df_synth \
    .withColumn("age",
        (F.rand(seed=1) * 50 + 18).cast("integer")
        # uniforme entre 18 et 68
    ) \
    .withColumn("salaire",
        F.round(F.lit(3000) + F.lit(1500) * F.randn(seed=2), 2)
        # gaussien centré sur 3000€, écart-type 1500€
    ) \
    .withColumn("score_credit",
        F.round(F.rand(seed=3) * 100, 1)
        # uniforme entre 0 et 100
    ) \
    .withColumn("categorie",
        F.when(F.rand(seed=4) < 0.4, "A")
         .when(F.rand(seed=4) < 0.7, "B")
         .otherwise("C")
        # catégorie avec probabilités 40%, 30%, 30%
    ) \
    .withColumn("label",
        # label binaire corrélé avec le score (simulation réaliste)
        F.when(F.col("score_credit") > 60, F.when(F.rand(seed=5) < 0.85, 1).otherwise(0))
         .otherwise(F.when(F.rand(seed=5) < 0.20, 1).otherwise(0))
    )

df_synth.show(5)
print(f"Dataset synthétique : {df_synth.count():,} lignes")
```

---

### 13.5 — Ajout de bruit pour la simulation et l'augmentation de données

Utile pour tester la robustesse d'un modèle ou simuler des mesures avec bruit de capteur.

```python
# Ajouter un bruit gaussien sur une colonne numérique existante
bruit_relatif = 0.05   # 5% de bruit

df_noisy = df.withColumn(
    "prix_avec_bruit",
    F.round(
        F.col("prix") * (F.lit(1) + F.lit(bruit_relatif) * F.randn(seed=10)),
        2
    )
)

df_noisy.select("prix", "prix_avec_bruit").show(5)
```

```
+-------+----------------+
|   prix|prix_avec_bruit |
+-------+----------------+
|1299.99|         1287.43|
|  24.99|           25.61|
|  89.50|           88.12|
|  549.0|          561.77|
+-------+----------------+
```

```python
# Simuler des valeurs manquantes aléatoirement (pour tester l'imputation)
taux_missing = 0.15   # 15% de nulls

df_with_nulls = df.withColumn(
    "prix_incomplet",
    F.when(F.rand(seed=77) < taux_missing, F.lit(None))
     .otherwise(F.col("prix"))
)
```

---

### 13.6 — Mélanger aléatoirement l'ordre des lignes (shuffle)

```python
# Mélanger l'ordre d'un DataFrame (utile avant entraînement ML)
df_shuffled = df.orderBy(F.rand(seed=42))
df_shuffled.show()
```

> ⚠️ **Coût en production :** `orderBy(rand())` déclenche un **sort global** sur tout le cluster — c'est une opération coûteuse (shuffle complet). Sur de très gros volumes, préférez `repartition(n, rand())` qui distribue aléatoirement sans tri global.

```python
# Alternative moins coûteuse : redistribuer aléatoirement entre partitions
df_redistributed = df.repartition(10, F.rand(seed=42))
```

---

### 13.7 — Tableau récapitulatif des fonctions aléatoires

| Fonction | Distribution | Plage | Cas d'usage |
|----------|-------------|-------|-------------|
| `rand(seed)` | Uniforme | [0.0, 1.0) | Split, A/B test, sampling, flags |
| `randn(seed)` | Normale (μ=0, σ=1) | ]-∞, +∞[ | Bruit, simulation, features |
| `rand() * (b-a) + a` | Uniforme | [a, b) | Générer des âges, scores, etc. |
| `μ + σ * randn()` | Normale (μ, σ) | ]-∞, +∞[ | Simuler des salaires, mesures |
| `orderBy(rand())` | — | — | Mélanger les lignes |
| `sample(frac, seed)` | — | — | Sous-échantillonner le DataFrame |

---

## 14. User Defined Functions — UDFs

> ⚠️ **Rappel :** Les UDFs sont la solution de **dernier recours** quand aucune fonction native ne fait le travail. Elles sortent de la JVM, sérialisent les données en Python, traitent, et resérialisent. C'est lent. Explorez toujours `pyspark.sql.functions` avant de créer une UDF.

### 14.1 UDF classique

#### Forme la plus simple

```python
from pyspark.sql.functions import udf
from pyspark.sql.types import StringType

# Définir la fonction Python
def categoriser_prix(prix):
    if prix is None:
        return None
    if prix > 1000:
        return "Luxe"
    elif prix > 200:
        return "Premium"
    else:
        return "Abordable"

# Enregistrer comme UDF
categoriser_udf = udf(categoriser_prix, StringType())

# Utiliser
df.withColumn("segment", categoriser_udf(F.col("prix"))).show(3)
```

#### Avec décorateur

```python
from pyspark.sql.types import IntegerType

@udf(returnType=IntegerType())
def calculer_score(prix, quantite):
    if prix is None or quantite is None:
        return None
    return int(prix * quantite / 100)

df.withColumn("score", calculer_score(F.col("prix"), F.col("quantite"))).show(3)
```

#### UDF avec type de retour complexe

```python
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

schema_retour = StructType([
    StructField("segment",   StringType()),
    StructField("marge",     DoubleType()),
])

@udf(returnType=schema_retour)
def analyser_transaction(prix, quantite):
    total = prix * quantite if prix and quantite else 0
    return {
        "segment": "premium" if total > 500 else "standard",
        "marge"  : total * 0.15
    }

df.withColumn("analyse", analyser_transaction(F.col("prix"), F.col("quantite"))) \
  .select("client", "analyse.segment", "analyse.marge") \
  .show(3)
```

---

### 14.2 Pandas UDF — UDF vectorisée

Les Pandas UDFs (aussi appelées **Arrow UDFs**) sont **beaucoup plus rapides** que les UDFs classiques : elles utilisent Apache Arrow pour transférer des données en blocs (pas ligne par ligne) entre la JVM et Python.

#### Pandas UDF de type Series → Series

```python
from pyspark.sql.functions import pandas_udf
import pandas as pd

# La fonction reçoit une pd.Series et retourne une pd.Series
@pandas_udf(StringType())
def nettoyer_texte(serie: pd.Series) -> pd.Series:
    return serie.str.strip().str.title().str.replace(r"\s+", " ", regex=True)

df.withColumn("client_clean", nettoyer_texte(F.col("client"))).show(3)
```

#### Pandas UDF sur plusieurs colonnes

```python
from pyspark.sql.types import DoubleType

@pandas_udf(DoubleType())
def calculer_remise(prix: pd.Series, quantite: pd.Series) -> pd.Series:
    remise = pd.Series(0.0, index=prix.index)
    remise[quantite >= 3] = 0.10   # 10% de remise dès 3 unités
    remise[quantite >= 5] = 0.15   # 15% dès 5 unités
    return prix * (1 - remise)

df.withColumn(
    "prix_apres_remise",
    calculer_remise(F.col("prix"), F.col("quantite"))
).show(3)
```

#### Pandas UDF de type GroupedData (Iterator)

```python
from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
import pandas as pd
from typing import Iterator

# Schéma du résultat
output_schema = StructType([
    StructField("categorie", StringType()),
    StructField("prix_norm", DoubleType()),
])

# Normaliser les prix au sein de chaque groupe
@pandas_udf(output_schema)
def normaliser_par_groupe(key, df: pd.DataFrame) -> pd.DataFrame:
    min_p = df["prix"].min()
    max_p = df["prix"].max()
    df["prix_norm"] = (df["prix"] - min_p) / (max_p - min_p + 1e-9)
    return df[["categorie", "prix_norm"]]

df.groupby("categorie").applyInPandas(normaliser_par_groupe, schema=output_schema).show()
```

---

### 14.3 UDF avec types complexes

```python
from pyspark.sql.types import ArrayType, IntegerType

@udf(returnType=ArrayType(IntegerType()))
def top_n_notes(notes, n):
    if notes is None:
        return None
    return sorted(notes, reverse=True)[:n]

df.withColumn("top2_notes", top_n_notes(F.col("notes"), F.lit(2))).show(3, truncate=False)
```

---

## 15. Combinaisons Avancées et Patterns Réels

### Pattern 1 — Calcul du chiffre d'affaires avec rang et tendance

```python
w_client = Window.partitionBy("client").orderBy("date_achat")
w_all    = Window.partitionBy(F.lit(1)).orderBy("date_achat")

df_analyse = df \
    .withColumn("total",         F.col("prix") * F.col("quantite")) \
    .withColumn("rang_client",   F.row_number().over(w_client)) \
    .withColumn("total_cumul",   F.sum("total").over(
        w_client.rowsBetween(Window.unboundedPreceding, 0)
    )) \
    .withColumn("commande_prec", F.lag("total", 1).over(w_client)) \
    .withColumn("evolution",     F.col("total") - F.col("commande_prec")) \
    .withColumn("tendance",
        F.when(F.col("evolution") > 0, "↑ hausse")
         .when(F.col("evolution") < 0, "↓ baisse")
         .otherwise("→ stable")
    )

df_analyse.select("client", "date_achat", "total", "total_cumul", "tendance").show()
```

### Pattern 2 — Segmentation RFM (Récence, Fréquence, Montant)

```python
from pyspark.sql.functions import datediff, current_date, count, sum, max

df_dated = df.withColumn(
    "date_ts",
    F.to_date(F.col("date_achat"), "yyyy-MM-dd HH:mm:ss")
)

rfm = df_dated.groupBy("client").agg(
    datediff(current_date(), F.max("date_ts")).alias("recence"),
    F.count("*").alias("frequence"),
    F.sum(F.col("prix") * F.col("quantite")).alias("montant")
)

# Scorer chaque dimension sur 3 niveaux
w_rfm = Window.orderBy("recence")

rfm_scored = rfm \
    .withColumn("score_r",
        F.when(F.col("recence") <= 30,  3)
         .when(F.col("recence") <= 90,  2)
         .otherwise(1)
    ) \
    .withColumn("score_f",
        F.when(F.col("frequence") >= 5, 3)
         .when(F.col("frequence") >= 3, 2)
         .otherwise(1)
    ) \
    .withColumn("score_m",
        F.when(F.col("montant") >= 1000, 3)
         .when(F.col("montant") >= 300,  2)
         .otherwise(1)
    ) \
    .withColumn("rfm_total",
        F.col("score_r") + F.col("score_f") + F.col("score_m")
    ) \
    .withColumn("segment",
        F.when(F.col("rfm_total") >= 8, "Champions")
         .when(F.col("rfm_total") >= 6, "Loyaux")
         .when(F.col("rfm_total") >= 4, "À risque")
         .otherwise("Inactifs")
    )

rfm_scored.show()
```

### Pattern 3 — Pivot dynamique avec agg et collect

```python
# Résumé par client : une colonne par catégorie achetée
pivot_df = df.groupBy("client") \
    .pivot("categorie", ["Books", "Clothing", "Electronics"]) \
    .agg(F.sum(F.col("prix") * F.col("quantite")))

pivot_df.show()
```

### Pattern 4 — Nettoyage et enrichissement en une passe

```python
df_final = df \
    .withColumn("client",    F.initcap(F.trim(F.col("client")))) \
    .withColumn("ville",     F.initcap(F.lower(F.col("ville")))) \
    .withColumn("prix_ttc",  F.round(F.col("prix") * F.lit(1.20), 2)) \
    .withColumn("note_moy",
        F.when(F.col("notes").isNull(), F.lit(None))
         .otherwise(F.aggregate(
             F.col("notes"),
             F.lit(0.0),
             lambda acc, x: acc + x.cast("double"),
             lambda acc: acc / F.size(F.col("notes"))
         ))
    ) \
    .withColumn("livraison",
        F.coalesce(
            F.element_at(F.col("options"), "livraison"),
            F.lit("standard")
        )
    ) \
    .withColumn("date_ts", F.to_date(F.col("date_achat"), "yyyy-MM-dd HH:mm:ss")) \
    .withColumn("mois_achat", F.date_format(F.col("date_ts"), "yyyy-MM")) \
    .drop("date_achat", "options")

df_final.show(truncate=False)
```

---

## 16. Récapitulatif — Tableau de Référence

### Fonctions essentielles par catégorie

| Catégorie | Fonction | Usage |
|-----------|----------|-------|
| **Référence** | `col()` | Référencer une colonne |
| | `lit()` | Valeur constante |
| | `expr()` | Expression SQL en string |
| **Conditionnel** | `when().otherwise()` | IF/CASE WHEN |
| | `coalesce()` | Premier non-null |
| | `nullif()` | Retourne null si égal |
| **Math** | `abs()`, `round()`, `floor()`, `ceil()` | Arithmétique |
| | `sqrt()`, `pow()`, `log()`, `exp()` | Avancé |
| | `rand()`, `randn()` | Aléatoire |
| **Strings** | `trim()`, `lower()`, `upper()`, `initcap()` | Nettoyage |
| | `split()`, `substring()`, `length()` | Découpe |
| | `regexp_replace()`, `regexp_extract()` | Regex |
| | `concat_ws()`, `format_string()` | Formatage |
| | `lpad()`, `rpad()` | Padding |
| **Dates** | `to_date()`, `to_timestamp()` | Parsing |
| | `date_format()` | Formatage |
| | `year()`, `month()`, `dayofmonth()`, `hour()` | Extraction |
| | `datediff()`, `date_add()`, `add_months()` | Arithmétique |
| | `current_date()`, `current_timestamp()` | Now |
| **Agrégation** | `count()`, `sum()`, `avg()`, `min()`, `max()` | Classique |
| | `stddev()`, `variance()`, `corr()` | Statistique |
| | `percentile_approx()` | Percentiles |
| | `collect_list()`, `collect_set()` | Collections |
| **Window** | `row_number()`, `rank()`, `dense_rank()` | Ranking |
| | `lag()`, `lead()` | Décalage |
| | `sum().over()`, `avg().over()` | Glissant |
| **Arrays** | `array()`, `size()`, `element_at()` | Base |
| | `array_contains()`, `array_distinct()` | Recherche |
| | `explode()`, `flatten()` | Aplatissement |
| | `transform()`, `filter()`, `aggregate()` | Transformation |
| | `sort_array()`, `array_union()` | Opérations |
| **Maps** | `create_map()`, `map_keys()`, `map_values()` | Base |
| | `explode()` sur map | Aplatissement |
| | `transform_values()`, `map_filter()` | Transformation |
| **JSON** | `from_json()`, `to_json()` | Sérialisation |
| | `get_json_object()` | Accès JSONPath |
| **Hash** | `sha2()`, `md5()` | Cryptographique |
| | `hash()`, `xxhash64()` | Partitionnement |
| **Utilitaires** | `monotonically_increasing_id()` | ID unique |
| | `spark_partition_id()` | Debug |
| | `isnan()`, `isnull()` | Vérification null |

### Règles à mémoriser

| Règle | Détail |
|-------|--------|
| `F.col()` toujours | Évite les collisions avec Python natif |
| Fonctions natives > UDF | x10 à x100 plus rapide |
| Pandas UDF > UDF classique | Transfère en blocs via Arrow |
| `coalesce()` pour les nulls | Plus lisible qu'un `when().isNull()` |
| `expr()` pour les CAS complexes | SQL est parfois plus lisible que Python |
| Tester `transform()` et `filter()` | Évitent des `explode()` + `groupBy()` |
| `concat_ws()` ignore les nulls | Contrairement à `concat()` |
| `collect_list()` avec attention | Peut exploser en mémoire sur le driver |
| Window + `rowsBetween()` | Toujours plus efficace qu'un self-join |

---

> 🏁 **Conclusion**  
> `pyspark.sql.functions` est une boîte à outils qui s'enrichit à chaque version de Spark.  
> La maîtrise de ce module, c'est la capacité à **composer** ces fonctions entre elles — `when()` + `coalesce()` + `regexp_extract()` + une Window Function — pour exprimer des transformations sophistiquées **sans quitter le moteur Spark**.  
> Plus vous évitez les UDFs, plus votre code sera rapide et scalable.  
> Le meilleur réflexe : avant d'écrire une UDF, chercher dans ce guide si une combinaison de fonctions natives ne résout pas déjà votre problème.
