
## 11. Fonctions de Fenêtrage (Window Functions)

> Les fonctions de fenêtrage sont parmi les plus puissantes de Spark SQL. Elles permettent des calculs sur un **groupe de lignes** sans réduire le nombre de lignes (contrairement à `groupBy`).

### 11.1 Architecture d'une Window

```python
from pyspark.sql import Window

# ══════════════════════════════════════════════════════════════════
# ANATOMIE D'UNE WINDOW SPECIFICATION
# ══════════════════════════════════════════════════════════════════

window = Window \
    .partitionBy("department") \          # PARTITION BY — groupement
    .orderBy(F.desc("salary")) \          # ORDER BY — tri dans la partition
    .rowsBetween(Window.unboundedPreceding, Window.currentRow)
#                 ↑ Cadre (frame) — définit les lignes incluses dans le calcul

# ── Les valeurs spéciales de cadre ───────────────────────────────────────────
Window.unboundedPreceding  # Début absolu de la partition (-∞)
Window.unboundedFollowing  # Fin absolue de la partition  (+∞)
Window.currentRow          # Ligne courante (0)
# Entiers : -2 = 2 lignes avant, +3 = 3 lignes après

# ── Deux types de cadres ─────────────────────────────────────────────────────
# ROWS  — Basé sur le nombre physique de lignes
# RANGE — Basé sur la valeur de la colonne ORDER BY (logique)

# Exemples de cadres
Window.rowsBetween(Window.unboundedPreceding, Window.currentRow)   # Début → courant
Window.rowsBetween(-2, 2)                                          # 2 avant, 2 après
Window.rowsBetween(Window.currentRow, Window.unboundedFollowing)   # Courant → fin
Window.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing) # Toute la partition

Window.rangeBetween(Window.unboundedPreceding, Window.currentRow)  # Range
```

### 11.2 Fonctions de Ranking

```python
employees = spark.createDataFrame([
    (1, "Alice",  "Engineering", 95000),
    (2, "Bob",    "Marketing",   78000),
    (3, "Carol",  "Engineering", 110000),
    (4, "Dave",   "Marketing",   85000),
    (5, "Eve",    "Engineering", 92000),
    (6, "Frank",  "Engineering", 92000),  # Même salaire qu'Eve
    (7, "Grace",  "HR",          70000),
], ["id", "name", "department", "salary"])

window_dept = Window.partitionBy("department").orderBy(F.desc("salary"))

ranked = employees.withColumn("row_number",  F.row_number().over(window_dept)) \
                  .withColumn("rank",         F.rank().over(window_dept)) \
                  .withColumn("dense_rank",   F.dense_rank().over(window_dept)) \
                  .withColumn("percent_rank", F.percent_rank().over(window_dept)) \
                  .withColumn("ntile_4",      F.ntile(4).over(window_dept))

ranked.select("department", "name", "salary",
              "row_number", "rank", "dense_rank", "percent_rank", "ntile_4") \
      .orderBy("department", "salary", F.desc("salary")).show()

# ┌─────────────┬───────┬────────┬────────────┬──────┬────────────┬─────────────┬────────┐
# │ department  │ name  │ salary │ row_number │ rank │ dense_rank │percent_rank │ ntile_4│
# ├─────────────┼───────┼────────┼────────────┼──────┼────────────┼─────────────┼────────┤
# │Engineering  │Carol  │110000  │     1      │  1   │     1      │    0.000    │   1    │
# │Engineering  │Alice  │ 95000  │     2      │  2   │     2      │    0.333    │   2    │
# │Engineering  │Eve    │ 92000  │     3      │  3   │     3      │    0.666    │   3    │
# │Engineering  │Frank  │ 92000  │     4      │  3   │     3      │    0.666    │   4    │
#  ↑ row_number : unique, pas de gap
#  ↑ rank       : ex-aequo → même rang, PUIS gap (3,3,5 ...)
#  ↑ dense_rank : ex-aequo → même rang, PAS de gap (3,3,4 ...)

# ── Top 2 par département ─────────────────────────────────────────────────────
top2_per_dept = employees \
    .withColumn("rn", F.row_number().over(window_dept)) \
    .filter(F.col("rn") <= 2) \
    .drop("rn")
top2_per_dept.show()
```

### 11.3 Fonctions d'Agrégation en fenêtre

```python
# Fenêtres sans ORDER BY → toute la partition
window_partition = Window.partitionBy("department")

# Fenêtres avec ORDER BY + cadre cumulatif
window_cumul = Window.partitionBy("department") \
                     .orderBy("id") \
                     .rowsBetween(Window.unboundedPreceding, Window.currentRow)

# Fenêtres glissantes (rolling)
window_rolling_3 = Window.partitionBy("department") \
                         .orderBy("id") \
                         .rowsBetween(-2, 0)  # 3 dernières lignes incluse courante

agg_window = employees \
    .withColumn("dept_total",      F.sum("salary").over(window_partition)) \
    .withColumn("dept_avg",        F.avg("salary").over(window_partition)) \
    .withColumn("dept_max",        F.max("salary").over(window_partition)) \
    .withColumn("dept_min",        F.min("salary").over(window_partition)) \
    .withColumn("dept_count",      F.count("*").over(window_partition)) \
    .withColumn("cumulative_sum",  F.sum("salary").over(window_cumul)) \
    .withColumn("running_avg",     F.avg("salary").over(window_cumul)) \
    .withColumn("rolling_avg_3",   F.avg("salary").over(window_rolling_3)) \
    .withColumn("pct_of_dept",     F.round(F.col("salary") / F.sum("salary").over(window_partition) * 100, 2))

agg_window.select("department", "name", "salary",
                  "dept_avg", "cumulative_sum",
                  "rolling_avg_3", "pct_of_dept") \
          .orderBy("department", "id").show()
```

### 11.4 `lag()` & `lead()` — Accès aux lignes adjacentes

```python
# Données de séries temporelles
time_series = spark.createDataFrame([
    ("2024-01-01", "FR", 1500),
    ("2024-01-02", "FR", 1620),
    ("2024-01-03", "FR", 1480),
    ("2024-01-04", "FR", 1750),
    ("2024-01-05", "FR", 1690),
    ("2024-01-01", "US", 5000),
    ("2024-01-02", "US", 5200),
    ("2024-01-03", "US", 4900),
    ("2024-01-04", "US", 5100),
], ["date", "country", "revenue"])

window_ts = Window.partitionBy("country").orderBy("date")

ts_analysis = time_series \
    .withColumn("prev_revenue",   F.lag("revenue", 1).over(window_ts)) \
    .withColumn("prev2_revenue",  F.lag("revenue", 2).over(window_ts)) \
    .withColumn("next_revenue",   F.lead("revenue", 1).over(window_ts)) \
    .withColumn("lag_default",    F.lag("revenue", 1, 0).over(window_ts)) \
    .withColumn("daily_change",   F.col("revenue") - F.lag("revenue", 1).over(window_ts)) \
    .withColumn("pct_change",
        F.round(
            (F.col("revenue") - F.lag("revenue", 1).over(window_ts)) /
            F.lag("revenue", 1).over(window_ts) * 100, 2
        )
    ) \
    .withColumn("is_higher_than_prev",
        F.col("revenue") > F.lag("revenue", 1).over(window_ts)
    )

ts_analysis.orderBy("country", "date").show()

# ── Cas avancé : Identifier les lacunes dans une série ────────────────────────
ts_analysis.withColumn("has_gap",
    (F.col("daily_change").isNull()) |
    (F.abs(F.col("daily_change")) > 500)  # Saut trop grand = anomalie
).show()
```

### 11.5 `first()`, `last()` & `nth_value()` en fenêtre

```python
window_dept_ord = Window.partitionBy("department").orderBy("salary")

employees \
    .withColumn("lowest_in_dept",  F.first("name").over(window_dept_ord)) \
    .withColumn("highest_in_dept", F.last("name").over(
        window_dept_ord.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
    )) \
    .withColumn("second_in_dept",
        F.nth_value("name", 2, ignoreNulls=True).over(
            window_dept_ord.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
        )
    ) \
    .select("department", "name", "salary",
            "lowest_in_dept", "highest_in_dept", "second_in_dept") \
    .orderBy("department", "salary") \
    .show()
```

---

## 12. Opérations sur les Chaînes de Caractères

```python
strings_df = spark.createDataFrame([
    (1, "  Hello, World!  ", "john.doe@example.com",   "2024-01-15"),
    (2, "PySpark is GREAT", "jane.smith@company.org",  "2024-03-22"),
    (3, "  big  data  ",   "admin@localhost",           "2024-07-04"),
], ["id", "text", "email", "date_str"])

# ══════════════════════════════════════════════════════════════════
# NETTOYAGE & FORMATAGE
# ══════════════════════════════════════════════════════════════════

cleaned = strings_df \
    .withColumn("trimmed",     F.trim(F.col("text"))) \
    .withColumn("ltrimmed",    F.ltrim(F.col("text"))) \
    .withColumn("rtrimmed",    F.rtrim(F.col("text"))) \
    .withColumn("lower",       F.lower(F.col("text"))) \
    .withColumn("upper",       F.upper(F.col("text"))) \
    .withColumn("initcap",     F.initcap(F.col("text")))  # Première lettre maj

cleaned.select("text", "trimmed", "lower", "initcap").show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# EXTRACTION & RECHERCHE
# ══════════════════════════════════════════════════════════════════

strings_df \
    .withColumn("length",      F.length(F.col("text"))) \
    .withColumn("starts_hello", F.col("text").startswith("  Hello")) \
    .withColumn("contains_world", F.col("text").contains("World")) \
    .withColumn("position",    F.instr(F.col("text"), "World")) \
    .withColumn("substring",   F.substring(F.col("text"), 3, 5)) \
    .withColumn("substr_neg",  F.substring(F.col("text"), -6, 6)) \
    .withColumn("left_5",      F.col("text").substr(1, 5)) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# REMPLACEMENT & MANIPULATION
# ══════════════════════════════════════════════════════════════════

strings_df \
    .withColumn("replaced",    F.regexp_replace(F.col("text"), r"\s+", " ")) \
    .withColumn("no_punct",    F.regexp_replace(F.col("text"), r"[^\w\s]", "")) \
    .withColumn("masked_email",
        F.regexp_replace(F.col("email"), r"(?<=.{2}).(?=.*@)", "*")
    ) \
    .withColumn("padded_left", F.lpad(F.col("id").cast("string"), 5, "0")) \
    .withColumn("padded_right",F.rpad(F.col("id").cast("string"), 5, "_")) \
    .withColumn("repeated",    F.repeat(F.lit("ab"), 3)) \
    .withColumn("reversed",    F.reverse(F.col("text"))) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# CONCATÉNATION
# ══════════════════════════════════════════════════════════════════

df_concat = spark.createDataFrame([
    ("Alice", "Smith", None),
    ("Bob",   None,    "Doe"),
], ["first_name", "last_name", "alt_name"])

df_concat \
    .withColumn("concat",    F.concat(F.col("first_name"), F.lit(" "), F.col("last_name"))) \
    .withColumn("concat_ws", F.concat_ws(" ", F.col("first_name"), F.col("last_name"), F.col("alt_name"))) \
    .show()
# concat    : Alice Smith, Bob null  ← null propage
# concat_ws : Alice Smith, Bob Doe  ← ignore les nulls !

# ══════════════════════════════════════════════════════════════════
# REGEX — EXTRACTION
# ══════════════════════════════════════════════════════════════════

strings_df \
    .withColumn("domain",
        F.regexp_extract(F.col("email"), r"@(.+)$", 1)
    ) \
    .withColumn("tld",
        F.regexp_extract(F.col("email"), r"\.(\w+)$", 1)
    ) \
    .withColumn("all_words",
        F.regexp_extract_all(F.col("text"), r"[A-Za-z]+", 0)  # Spark 3.1+
    ) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# SPLIT & FONCTIONS AVANCÉES
# ══════════════════════════════════════════════════════════════════

csv_data = spark.createDataFrame([
    (1, "python,spark,scala,java"),
    (2, "hadoop,kafka,flink"),
    (3, "sql"),
], ["id", "skills_csv"])

csv_data \
    .withColumn("skills_array", F.split(F.col("skills_csv"), ",")) \
    .withColumn("nb_skills",    F.size(F.split(F.col("skills_csv"), ","))) \
    .withColumn("first_skill",  F.split(F.col("skills_csv"), ",").getItem(0)) \
    .withColumn("skills_clean", F.concat_ws(" | ", F.split(F.col("skills_csv"), ","))) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# ENCODAGE & HACHAGE
# ══════════════════════════════════════════════════════════════════

strings_df \
    .withColumn("base64_enc",  F.base64(F.col("text").cast("binary"))) \
    .withColumn("unbase64",    F.unbase64(F.base64(F.col("text").cast("binary"))).cast("string")) \
    .withColumn("crc32",       F.crc32(F.col("text"))) \
    .withColumn("soundex",     F.soundex(F.col("text"))) \
    .withColumn("levenshtein",
        F.levenshtein(F.col("text"), F.lit("Hello World"))  # Distance d'édition
    ) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# URL / JSON DANS DES STRINGS
# ══════════════════════════════════════════════════════════════════

json_strings = spark.createDataFrame([
    (1, '{"user": "alice", "score": 95, "active": true}'),
    (2, '{"user": "bob",   "score": 78, "active": false}'),
    (3, '{"user": "carol", "score": null}'),
], ["id", "json_str"])

json_strings \
    .withColumn("user",   F.get_json_object(F.col("json_str"), "$.user")) \
    .withColumn("score",  F.get_json_object(F.col("json_str"), "$.score").cast("integer")) \
    .withColumn("active", F.get_json_object(F.col("json_str"), "$.active").cast("boolean")) \
    .show()

# json_tuple pour extraire plusieurs champs en une passe
json_strings \
    .select("id",
        F.json_tuple(F.col("json_str"), "user", "score", "active")
        .alias("user", "score", "active")
    ).show()

# from_json pour parser vers un type Struct
json_schema = T.StructType([
    T.StructField("user",   T.StringType(),  True),
    T.StructField("score",  T.IntegerType(), True),
    T.StructField("active", T.BooleanType(), True),
])

json_strings \
    .withColumn("parsed", F.from_json(F.col("json_str"), json_schema)) \
    .select("id",
            F.col("parsed.user").alias("user"),
            F.col("parsed.score").alias("score")) \
    .show()

# to_json pour sérialiser un Struct en JSON string
df_struct = spark.createDataFrame([
    (1, {"name": "Alice", "age": 30}),
], ["id", "info"])

df_struct.withColumn("info_json", F.to_json(F.col("info"))).show(truncate=False)
```

---

## 13. Opérations sur les Dates & Timestamps

```python
from pyspark.sql import functions as F

dates_df = spark.createDataFrame([
    (1, "2024-01-15",          "2024-01-15 14:30:45"),
    (2, "2023-12-31",          "2023-12-31 23:59:59"),
    (3, "2024-07-04",          "2024-07-04 08:00:00"),
    (4, "2024-02-29",          "2024-02-29 12:00:00"),  # Année bissextile
], ["id", "date_str", "ts_str"])

# ══════════════════════════════════════════════════════════════════
# PARSING — STRING → DATE / TIMESTAMP
# ══════════════════════════════════════════════════════════════════

parsed = dates_df \
    .withColumn("date",      F.to_date(F.col("date_str"), "yyyy-MM-dd")) \
    .withColumn("timestamp", F.to_timestamp(F.col("ts_str"), "yyyy-MM-dd HH:mm:ss")) \
    .withColumn("date_auto", F.to_date(F.col("date_str"))) \
    .withColumn("ts_unix",   F.unix_timestamp(F.col("ts_str"), "yyyy-MM-dd HH:mm:ss")) \
    .withColumn("from_unix", F.from_unixtime(F.unix_timestamp(F.col("ts_str"))))

parsed.printSchema()
parsed.show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# EXTRACTION DE COMPOSANTS
# ══════════════════════════════════════════════════════════════════

df_dates = parsed.select("id", "date", "timestamp")

components = df_dates \
    .withColumn("year",        F.year(F.col("date"))) \
    .withColumn("quarter",     F.quarter(F.col("date"))) \
    .withColumn("month",       F.month(F.col("date"))) \
    .withColumn("day",         F.dayofmonth(F.col("date"))) \
    .withColumn("dayofweek",   F.dayofweek(F.col("date")))  \  # 1=Sun, 7=Sat
    .withColumn("dayofyear",   F.dayofyear(F.col("date"))) \
    .withColumn("weekofyear",  F.weekofyear(F.col("date"))) \
    .withColumn("hour",        F.hour(F.col("timestamp"))) \
    .withColumn("minute",      F.minute(F.col("timestamp"))) \
    .withColumn("second",      F.second(F.col("timestamp")))

components.select("id", "year", "quarter", "month", "day",
                  "dayofweek", "weekofyear", "hour", "minute").show()

# ══════════════════════════════════════════════════════════════════
# FORMATAGE — DATE / TIMESTAMP → STRING
# ══════════════════════════════════════════════════════════════════

df_dates \
    .withColumn("fmt_date",   F.date_format(F.col("date"),      "dd/MM/yyyy")) \
    .withColumn("fmt_ts",     F.date_format(F.col("timestamp"), "dd/MM/yyyy HH:mm:ss")) \
    .withColumn("fmt_month",  F.date_format(F.col("date"),      "MMMM yyyy")) \
    .withColumn("fmt_iso",    F.date_format(F.col("timestamp"), "yyyy-MM-dd'T'HH:mm:ss")) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# ARITHMÉTIQUE SUR LES DATES
# ══════════════════════════════════════════════════════════════════

df_dates \
    .withColumn("date_plus_7",    F.date_add(F.col("date"), 7)) \
    .withColumn("date_minus_30",  F.date_sub(F.col("date"), 30)) \
    .withColumn("next_month",     F.add_months(F.col("date"), 1)) \
    .withColumn("prev_quarter",   F.add_months(F.col("date"), -3)) \
    .withColumn("start_of_month", F.trunc(F.col("date"), "month")) \
    .withColumn("start_of_year",  F.trunc(F.col("date"), "year")) \
    .withColumn("start_of_week",  F.date_trunc("week", F.col("timestamp"))) \
    .withColumn("last_day",       F.last_day(F.col("date"))) \
    .withColumn("next_day_mon",   F.next_day(F.col("date"), "Monday")) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# CALCULS D'INTERVALLES
# ══════════════════════════════════════════════════════════════════

intervals = spark.createDataFrame([
    (1, "2024-01-01", "2024-12-31"),
    (2, "2023-06-15", "2024-03-10"),
    (3, "2022-01-01", "2024-01-01"),
], ["id", "start_date", "end_date"])

intervals \
    .withColumn("start", F.to_date("start_date")) \
    .withColumn("end",   F.to_date("end_date")) \
    .withColumn("days_diff",    F.datediff(F.col("end"),   F.col("start"))) \
    .withColumn("months_diff",  F.months_between(F.col("end"), F.col("start"))) \
    .withColumn("months_round", F.round(F.months_between(F.col("end"), F.col("start")), 1)) \
    .withColumn("years_approx", F.round(F.months_between(F.col("end"), F.col("start")) / 12, 2)) \
    .show()

# ══════════════════════════════════════════════════════════════════
# FUSEAUX HORAIRES (TIMEZONES)
# ══════════════════════════════════════════════════════════════════

ts_df = spark.createDataFrame([
    (1, "2024-01-15 14:30:00"),
    (2, "2024-07-04 08:00:00"),
], ["id", "ts_str"])

ts_df \
    .withColumn("ts_utc",   F.to_timestamp("ts_str").cast("timestamp")) \
    .withColumn("ts_paris", F.convert_timezone(F.lit("UTC"),          F.lit("Europe/Paris"),  F.to_timestamp("ts_str"))) \
    .withColumn("ts_ny",    F.convert_timezone(F.lit("UTC"),          F.lit("America/New_York"), F.to_timestamp("ts_str"))) \
    .withColumn("ts_tokyo", F.convert_timezone(F.lit("UTC"),          F.lit("Asia/Tokyo"),    F.to_timestamp("ts_str"))) \
    .show(truncate=False)

# Méthode pour Spark < 3.4
ts_df \
    .withColumn("ts", F.to_timestamp("ts_str")) \
    .withColumn("ts_paris_old", F.from_utc_timestamp(F.col("ts"), "Europe/Paris")) \
    .withColumn("ts_utc_old",   F.to_utc_timestamp(F.col("ts"), "Europe/Paris")) \
    .show(truncate=False)

# ══════════════════════════════════════════════════════════════════
# DATES ACTUELLES
# ══════════════════════════════════════════════════════════════════

spark.createDataFrame([(1,)], ["id"]).select(
    F.current_date().alias("today"),
    F.current_timestamp().alias("now"),
    F.now().alias("now_alias"),          # Alias de current_timestamp
    F.unix_timestamp().alias("epoch_seconds"),
).show()
```

---

## 14. Gestion des Valeurs Nulles

```python
# Données avec nulls
df_null = spark.createDataFrame([
    (1, "Alice",  90000.0, "Engineering"),
    (2, "Bob",    None,    "Marketing"),
    (3, None,     80000.0, "Engineering"),
    (4, "Dave",   None,    None),
    (5, "Eve",    95000.0, None),
    (6, None,     None,    None),
], ["id", "name", "salary", "department"])

# ══════════════════════════════════════════════════════════════════
# DÉTECTION DES NULLS
# ══════════════════════════════════════════════════════════════════

# isNull / isNotNull
df_null.filter(F.col("salary").isNull()).show()
df_null.filter(F.col("salary").isNotNull()).show()

# Compter les nulls par colonne
df_null.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(f"{c}_nulls")
    for c in df_null.columns
]).show()

# ══════════════════════════════════════════════════════════════════
# SUPPRESSION DES NULLS — dropna()
# ══════════════════════════════════════════════════════════════════

# Supprimer les lignes ayant AU MOINS UN null dans n'importe quelle colonne
df_null.dropna().show()                          # how="any" (défaut)
df_null.dropna(how="any").show()

# Supprimer seulement si TOUTES les colonnes sont nulles
df_null.dropna(how="all").show()

# Supprimer si null dans certaines colonnes spécifiques
df_null.dropna(subset=["name", "salary"]).show()  # null dans name OU salary

# Seuil : supprimer si moins de N valeurs non-nulles
df_null.dropna(thresh=3).show()  # Garder si >= 3 colonnes non-nulles

# ══════════════════════════════════════════════════════════════════
# REMPLACEMENT DES NULLS — fillna() / na.fill()
# ══════════════════════════════════════════════════════════════════

# Remplir tous les nulls avec une valeur par type
df_null.fillna(0).show()           # Remplace tous les nulls numériques par 0
df_null.fillna("Unknown").show()   # Remplace tous les nulls string par "Unknown"

# Remplir par colonne avec des valeurs différentes
df_null.fillna({
    "name":       "Anonymous",
    "salary":     0.0,
    "department": "Unassigned"
}).show()

# Via na.fill() — équivalent
df_null.na.fill({"salary": 0.0, "department": "Unassigned"}).show()

# Imputation avancée : remplir par la moyenne du groupe
from pyspark.sql import Window

# Moyenne par département pour imputer les salaires manquants
window_dept = Window.partitionBy("department")
avg_salary_by_dept = df_null.filter(F.col("salary").isNotNull()) \
                             .withColumn("dept_avg", F.avg("salary").over(window_dept))

df_imputed = df_null.join(
    avg_salary_by_dept.select("department", "dept_avg").distinct(),
    on="department", how="left"
).withColumn("salary_imputed",
    F.coalesce(F.col("salary"), F.col("dept_avg"), F.lit(75000.0))
)

# ══════════════════════════════════════════════════════════════════
# REMPLACEMENT DE VALEURS — replace() / na.replace()
# ══════════════════════════════════════════════════════════════════

df_null.replace("Engineering", "Tech")                         # String
df_null.replace({"Engineering": "Tech", "Marketing": "Mktg"}) # Dictionnaire
df_null.na.replace(["Engineering"], ["Tech"], subset=["department"])

# ══════════════════════════════════════════════════════════════════
# coalesce() — Premier non-null parmi plusieurs colonnes
# ══════════════════════════════════════════════════════════════════

df_multi_source = spark.createDataFrame([
    (1, None,     80000.0, 75000.0),  # salary_a null
    (2, 90000.0,  None,    85000.0),  # salary_b null
    (3, None,     None,    70000.0),  # a et b nulls
    (4, None,     None,    None),     # tout null
], ["id", "salary_a", "salary_b", "salary_c"])

df_multi_source.withColumn("final_salary",
    F.coalesce(F.col("salary_a"), F.col("salary_b"), F.col("salary_c"), F.lit(0.0))
).show()
# 1 → 80000.0 (salary_b)
# 2 → 90000.0 (salary_a)
# 3 → 70000.0 (salary_c)
# 4 → 0.0     (lit)

# ══════════════════════════════════════════════════════════════════
# GESTION DES NULLS DANS LES JOINTURES
# ══════════════════════════════════════════════════════════════════

# Les nulls ne se joignent PAS dans une jointure inner par défaut
# NULL != NULL en SQL

# eqNullSafe() pour une jointure null-safe
df1 = spark.createDataFrame([(None, "A"), ("x", "B")], ["key", "val"])
df2 = spark.createDataFrame([(None, "X"), ("x", "Y")], ["key", "val"])

# Standard join → null ne se rejoint pas
df1.join(df2, df1["key"] == df2["key"]).show()  # Seulement ("x","B","x","Y")

# eqNullSafe → null == null est true
df1.join(df2, df1["key"].eqNullSafe(df2["key"])).show()  # Inclut (null, "A", null, "X")
```

---

## 15. Types Complexes — Array, Map, Struct

### 15.1 ArrayType

```python
array_df = spark.createDataFrame([
    (1, ["python", "spark", "scala"],   [95, 88, 72]),
    (2, ["java", "hadoop", "kafka"],    [78, 65, 90]),
    (3, ["sql", "python"],              [92, 87]),
    (4, [],                             []),
    (5, None,                           None),
], ["id", "skills", "scores"])

# ── Inspection ────────────────────────────────────────────────────────────────
array_df \
    .withColumn("nb_skills",    F.size(F.col("skills"))) \
    .withColumn("has_python",   F.array_contains(F.col("skills"), "python")) \
    .withColumn("first_skill",  F.element_at(F.col("skills"), 1)) \
    .withColumn("last_skill",   F.element_at(F.col("skills"), -1)) \
    .withColumn("second_skill", F.col("skills").getItem(1)) \
    .show(truncate=False)

# ── Transformation ────────────────────────────────────────────────────────────
array_df \
    .withColumn("skills_upper",  F.transform(F.col("skills"), lambda x: F.upper(x))) \
    .withColumn("scores_x2",     F.transform(F.col("scores"), lambda x: x * 2)) \
    .withColumn("skills_filter", F.filter(F.col("skills"), lambda x: x != "python")) \
    .withColumn("scores_gt80",   F.filter(F.col("scores"), lambda x: x > 80)) \
    .withColumn("any_gt90",      F.exists(F.col("scores"), lambda x: x > 90)) \
    .withColumn("all_gt70",      F.forall(F.col("scores"), lambda x: x > 70)) \
    .withColumn("aggregate_sum",
        F.aggregate(F.col("scores"), F.lit(0), lambda acc, x: acc + x)
    ) \
    .show(truncate=False)

# ── Manipulation ──────────────────────────────────────────────────────────────
array_df \
    .withColumn("with_sql",     F.array_append(F.col("skills"), F.lit("sql"))) \  # Spark 3.4+
    .withColumn("with_hive",    F.array_prepend(F.lit("hive"), F.col("skills"))) \ # Spark 3.4+
    .withColumn("sliced",       F.slice(F.col("skills"), 1, 2)) \       # [0:2]
    .withColumn("sorted",       F.array_sort(F.col("scores"))) \         # Tri croissant
    .withColumn("distinct",     F.array_distinct(F.col("skills"))) \     # Déduplication
    .withColumn("reversed",     F.reverse(F.col("skills"))) \            # Inverser
    .withColumn("flattened",    F.flatten(F.array(F.col("skills"), F.lit(["extra"])))) \
    .show(truncate=False)

# ── Combinaison de deux arrays ─────────────────────────────────────────────────
skills_combined = spark.createDataFrame([
    (1, ["python", "spark"], ["java", "hadoop"]),
    (2, ["sql", "python"],   ["python", "scala"]),
], ["id", "skills1", "skills2"])

skills_combined \
    .withColumn("union",        F.array_union(F.col("skills1"), F.col("skills2"))) \
    .withColumn("intersect",    F.array_intersect(F.col("skills1"), F.col("skills2"))) \
    .withColumn("except",       F.array_except(F.col("skills1"), F.col("skills2"))) \
    .withColumn("concat",       F.array_join(
                                    F.concat(F.col("skills1"), F.col("skills2")),
                                    ", "
                                )) \
    .withColumn("zip",          F.arrays_zip(F.col("skills1"), F.col("skills2"))) \
    .withColumn("overlap",      F.arrays_overlap(F.col("skills1"), F.col("skills2"))) \
    .withColumn("position",     F.array_position(F.col("skills1"), "python")) \
    .show(truncate=False)

# ── explode() — Une ligne par élément ─────────────────────────────────────────
array_df.select("id", F.explode(F.col("skills")).alias("skill")).show()
# id=1 → 3 lignes : ("python"), ("spark"), ("scala")
# ⚠️ Les lignes avec array null ou vide DISPARAISSENT avec explode()

# explode_outer() — Conserve les lignes vides/nulles
array_df.select("id", F.explode_outer(F.col("skills")).alias("skill")).show()
# id=4 → 1 ligne avec skill=null
# id=5 → 1 ligne avec skill=null

# posexplode() — Avec index de position
array_df.select("id",
    F.posexplode(F.col("skills")).alias("pos", "skill")
).show()
# (1, 0, "python"), (1, 1, "spark"), (1, 2, "scala"), ...

# ── zip_with() — Combiner deux arrays élément par élément ─────────────────────
skills_combined.withColumn("skill_score_pairs",
    F.zip_with(F.col("skills1"), F.col("skills2"),
               lambda s1, s2: F.concat_ws(":", s1, s2))
).show(truncate=False)

# ── Créer un array depuis des colonnes ────────────────────────────────────────
df_wide = spark.createDataFrame([
    (1, 85, 90, 78, 92),
    (2, 70, 65, 88, 75),
], ["id", "math", "science", "english", "history"])

df_wide \
    .withColumn("scores_array", F.array("math", "science", "english", "history")) \
    .withColumn("avg_score",    F.aggregate(
                                    F.array("math", "science", "english", "history"),
                                    F.lit(0.0),
                                    lambda acc, x: acc + x.cast("double"),
                                    lambda acc: acc / 4
                                )) \
    .show()
```

### 15.2 MapType

```python
map_df = spark.createDataFrame([
    (1, {"city": "Paris", "country": "FR", "zip": "75001"}),
    (2, {"city": "Berlin", "country": "DE"}),
    (3, None),
], ["id", "address"])

# ── Accès aux valeurs ─────────────────────────────────────────────────────────
map_df \
    .withColumn("city",          F.col("address")["city"]) \
    .withColumn("city2",         F.col("address").getItem("city")) \
    .withColumn("city3",         F.element_at(F.col("address"), "city")) \
    .withColumn("keys",          F.map_keys(F.col("address"))) \
    .withColumn("values",        F.map_values(F.col("address"))) \
    .withColumn("entries",       F.map_entries(F.col("address"))) \
    .withColumn("nb_keys",       F.size(F.col("address"))) \
    .withColumn("has_zip",       F.map_contains_key(F.col("address"), "zip")) \
    .show(truncate=False)

# ── Transformation ────────────────────────────────────────────────────────────
map_df \
    .withColumn("upper_values",  F.transform_values(F.col("address"), lambda k, v: F.upper(v))) \
    .withColumn("filtered",      F.map_filter(F.col("address"), lambda k, v: k != "zip")) \
    .show(truncate=False)

# ── Créer une Map depuis des colonnes ─────────────────────────────────────────
df_cols = spark.createDataFrame([
    (1, "Paris", "FR", "75001"),
    (2, "Berlin", "DE", None),
], ["id", "city", "country", "zip"])

df_cols.withColumn("address",
    F.create_map(
        F.lit("city"),    F.col("city"),
        F.lit("country"), F.col("country"),
        F.lit("zip"),     F.col("zip")
    )
).show(truncate=False)

# ── Exploser une Map ──────────────────────────────────────────────────────────
map_df.select("id",
    F.explode(F.col("address")).alias("key", "value")
).show()
# id=1 → 3 lignes : (city, Paris), (country, FR), (zip, 75001)

# ── Fusion de Maps ────────────────────────────────────────────────────────────
maps2 = spark.createDataFrame([
    (1, {"lang": "FR"}, {"currency": "EUR", "city": "Lyon"}),
    (2, {"lang": "DE"}, {"currency": "EUR"}),
], ["id", "map1", "map2"])

maps2.withColumn("merged", F.map_concat(F.col("map1"), F.col("map2"))).show(truncate=False)
```

### 15.3 StructType

```python
struct_df = spark.createDataFrame([
    (1, {"first": "Alice", "last": "Smith"},  {"street": "123 Main", "city": "Paris"}),
    (2, {"first": "Bob",   "last": "Jones"},  {"street": "456 Oak",  "city": "Lyon"}),
], ["id", "name", "address"])

# ── Accès aux champs imbriqués ────────────────────────────────────────────────
struct_df \
    .withColumn("first_name",  F.col("name.first")) \
    .withColumn("city",        F.col("address.city")) \
    .withColumn("city2",       F.col("address")["city"]) \
    .withColumn("full_name",   F.concat(F.col("name.first"), F.lit(" "), F.col("name.last"))) \
    .show()

# ── Sélection de champs imbriqués ─────────────────────────────────────────────
struct_df.select("id", "name.first", "name.last", "address.city").show()
# → Aplatit automatiquement les champs struct en colonnes

# ── Modifier un champ dans un Struct ─────────────────────────────────────────
struct_df.withColumn("name",
    F.struct(
        F.upper(F.col("name.first")).alias("first"),
        F.col("name.last").alias("last")
    )
).show()

# ── Aplatir (flatten) un Struct en colonnes ───────────────────────────────────
# Méthode manuelle
flattened = struct_df.select(
    "id",
    "name.*",         # Décompresse le struct → colonnes first, last
    "address.*",      # Décompresse le struct → colonnes street, city
)
flattened.show()
# +---+-----+-----+--------+-----+
# | id|first| last|  street| city|

# Méthode générique (récursive)
def flatten_df(df, prefix=""):
    """Aplatit récursivement tous les champs Struct d'un DataFrame."""
    fields = []
    for field in df.schema.fields:
        if isinstance(field.dataType, T.StructType):
            for subfield in field.dataType.fields:
                fields.append(F.col(f"{field.name}.{subfield.name}")
                               .alias(f"{field.name}_{subfield.name}"))
        else:
            fields.append(F.col(field.name))
    return df.select(fields)

flatten_df(struct_df).show()
```

---

## 16. Opérations Ensemblistes

```python
df_a = spark.createDataFrame([
    (1, "Alice", "Engineering"),
    (2, "Bob",   "Marketing"),
    (3, "Carol", "Engineering"),
    (4, "Dave",  "HR"),
], ["id", "name", "dept"])

df_b = spark.createDataFrame([
    (3, "Carol",  "Engineering"),
    (4, "Dave",   "Finance"),    # Même id, dept différent
    (5, "Eve",    "Marketing"),
    (6, "Frank",  "HR"),
], ["id", "name", "dept"])

# ── union() — Toutes les lignes des deux DFs (avec doublons = UNION ALL) ───────
union_all = df_a.union(df_b)
print(f"union : {union_all.count()}")  # 8 lignes

# ⚠️ union() s'appuie sur la POSITION des colonnes, pas les noms
# Utiliser unionByName pour la sécurité
union_by_name = df_a.unionByName(df_b)

# Avec colonnes manquantes (Spark 3.1+)
df_extra = df_b.withColumn("email", F.lit("x@x.com"))
df_a.unionByName(df_extra, allowMissingColumns=True).show()
# → Colonnes manquantes = null dans le DataFrame qui ne les a pas

# ── unionAll() — Identique à union() (déprécié, utiliser union()) ─────────────
df_a.unionAll(df_b)  # Deprecated en Spark 2.0

# ── distinct() après union = équivalent de UNION ─────────────────────────────
union_distinct = df_a.union(df_b).distinct()
print(f"union distinct : {union_distinct.count()}")  # Moins de 8

# ── intersect() — Lignes communes (INTERSECT DISTINCT) ────────────────────────
common = df_a.intersect(df_b)
common.show()  # Seulement (3, Carol, Engineering) — identique dans les deux

# ── intersectAll() — Intersect avec doublons (Spark 2.4+) ─────────────────────
df_a.intersectAll(df_b).show()

# ── exceptAll() / subtract() — Lignes dans A mais pas dans B ─────────────────
diff = df_a.exceptAll(df_b)  # (1,Alice,Engineering), (2,Bob,Marketing), (4,Dave,HR)
diff.show()
# Dave (id=4) est conservé car dept diffère (HR vs Finance)

# subtract() — équivalent à exceptAll pour RDDs, disponible sur DataFrame aussi
df_a.subtract(df_b).show()
```

---

## 17. Tri, Déduplication & Rang

```python
df = spark.createDataFrame([
    (1, "Alice",  "Engineering", 95000),
    (2, "Bob",    "Marketing",   78000),
    (3, "Carol",  "Engineering", 110000),
    (4, "Dave",   "Marketing",   85000),
    (5, "Eve",    "Engineering", 92000),
    (6, "Frank",  "Marketing",   78000),  # Même salaire que Bob
], ["id", "name", "department", "salary"])

# ══════════════════════════════════════════════════════════════════
# TRI — orderBy() / sort()
# ══════════════════════════════════════════════════════════════════

# Tri simple
df.orderBy("salary").show()                          # Ascendant (défaut)
df.orderBy(F.desc("salary")).show()                  # Descendant
df.orderBy(F.col("salary").desc()).show()             # Identique
df.sort("salary").show()                             # sort() = orderBy()

# Tri multi-colonnes
df.orderBy("department", F.desc("salary")).show()
df.orderBy(F.asc("department"), F.desc("salary")).show()

# Tri avec nulls
df_with_null = df.withColumn("bonus", F.when(F.col("salary") > 90000, F.col("salary") * 0.1))

df_with_null.orderBy(F.col("bonus").asc_nulls_last()).show()    # Nulls en dernier
df_with_null.orderBy(F.col("bonus").asc_nulls_first()).show()   # Nulls en premier
df_with_null.orderBy(F.col("bonus").desc_nulls_last()).show()

# Tri dans une partition (sortWithinPartitions) — ne garantit pas l'ordre global
df.sortWithinPartitions("salary").show()

# ══════════════════════════════════════════════════════════════════
# DÉDUPLICATION — distinct() / dropDuplicates()
# ══════════════════════════════════════════════════════════════════

dupes = spark.createDataFrame([
    (1, "Alice",  "Engineering", 95000),
    (1, "Alice",  "Engineering", 95000),  # Doublon exact
    (2, "Bob",    "Marketing",   78000),
    (2, "Bob",    "Marketing",   90000),  # Même id, salaire différent
], ["id", "name", "department", "salary"])

# Supprimer tous les doublons stricts (toutes colonnes identiques)
dupes.distinct().show()                     # 3 lignes (les 2 Alice collapsées)

# Supprimer les doublons sur des colonnes spécifiques
dupes.dropDuplicates(["id", "name"]).show() # Garder la première occurrence par (id, name)
dupes.dropDuplicates(["id"]).show()         # Garder la première occurrence par id

# Déduplication en gardant un enregistrement spécifique (ex: le plus récent)
# Pattern : Window + row_number + filter
events = spark.createDataFrame([
    (1, "2024-01-01", "login"),
    (1, "2024-01-02", "purchase"),  # Plus récent pour user 1
    (2, "2024-01-01", "signup"),
    (2, "2024-01-03", "logout"),    # Plus récent pour user 2
    (1, "2024-01-03", "logout"),    # Encore plus récent pour user 1
], ["user_id", "date", "event"])

window_user_date = Window.partitionBy("user_id").orderBy(F.desc("date"))

latest_per_user = events \
    .withColumn("rn", F.row_number().over(window_user_date)) \
    .filter(F.col("rn") == 1) \
    .drop("rn")

latest_per_user.show()
# user_id=1 → (2024-01-03, logout)
# user_id=2 → (2024-01-03, logout)

# ══════════════════════════════════════════════════════════════════
# LIMITATION — limit()
# ══════════════════════════════════════════════════════════════════

df.limit(3).show()        # Retourner exactement 3 lignes
df.orderBy(F.desc("salary")).limit(2).show()  # Top 2 salaires

# ══════════════════════════════════════════════════════════════════
# ÉCHANTILLONNAGE — sample()
# ══════════════════════════════════════════════════════════════════

# fraction : probabilité d'inclusion (approximatif)
df.sample(fraction=0.5, seed=42).show()
df.sample(withReplacement=False, fraction=0.5, seed=42)
df.sample(withReplacement=True,  fraction=1.0, seed=42)   # Bootstrap

# Stratified sampling : proportion par groupe
fractions = {"Engineering": 0.5, "Marketing": 1.0, "HR": 1.0}
df.sampleBy("department", fractions=fractions, seed=42).show()
```

---

## 18. UDFs — Fonctions Définies par l'Utilisateur

### 18.1 UDFs Python classiques

```python
# ── UDF basique ───────────────────────────────────────────────────────────────
from pyspark.sql.functions import udf

def classify_salary(salary):
    """Classifie un salaire en catégorie."""
    if salary is None:
        return "Unknown"
    if salary > 100000:
        return "Executive"
    elif salary > 80000:
        return "Senior"
    elif salary > 60000:
        return "Mid"
    else:
        return "Junior"

# Enregistrer l'UDF avec le type de retour
classify_salary_udf = udf(classify_salary, T.StringType())

df.withColumn("level", classify_salary_udf(F.col("salary"))).show()

# ── Syntaxe décorateur (plus propre) ──────────────────────────────────────────
@udf(returnType=T.StringType())
def format_name(first, last):
    if first is None or last is None:
        return None
    return f"{first.title()} {last.upper()}"

# ── UDF avec types complexes ──────────────────────────────────────────────────
@udf(returnType=T.ArrayType(T.StringType()))
def extract_words(text):
    if text is None:
        return []
    return [w.lower() for w in text.split() if len(w) > 3]

@udf(returnType=T.StructType([
    T.StructField("words",  T.IntegerType(), True),
    T.StructField("chars",  T.IntegerType(), True),
    T.StructField("unique", T.IntegerType(), True),
]))
def text_stats(text):
    if text is None:
        return None
    words = text.split()
    return (len(words), len(text), len(set(words)))

df_text = spark.createDataFrame([(1, "hello world hello"), (2, "spark is great")],
                                 ["id", "text"])
df_text.withColumn("stats", text_stats(F.col("text"))) \
       .select("id", "stats.words", "stats.chars", "stats.unique") \
       .show()

# ── Enregistrer pour SQL ──────────────────────────────────────────────────────
spark.udf.register("classify_salary_sql", classify_salary, T.StringType())
spark.sql("SELECT id, name, salary, classify_salary_sql(salary) AS level FROM employees").show()

# ── ⚠️ Limitations des UDFs Python ───────────────────────────────────────────
# • Sérialisation/désérialisation Python ↔ JVM (overhead)
# • Pas d'optimisation Catalyst
# • Pas de code vectorisé
# → Toujours préférer les fonctions natives F.* si possible !
```

### 18.2 Pandas UDFs (Vectorisées) — Beaucoup plus performantes

```python
from pyspark.sql.functions import pandas_udf
import pandas as pd

# ── Pandas UDF Scalar — une valeur par ligne ──────────────────────────────────
@pandas_udf(returnType=T.StringType())
def classify_salary_pandas(salary_series: pd.Series) -> pd.Series:
    """Traite un batch entier via pandas — beaucoup plus rapide qu'une UDF classique."""
    def classify(s):
        if pd.isna(s):
            return "Unknown"
        if s > 100000:   return "Executive"
        elif s > 80000:  return "Senior"
        elif s > 60000:  return "Mid"
        else:            return "Junior"
    return salary_series.apply(classify)

df.withColumn("level", classify_salary_pandas(F.col("salary"))).show()

# ── Pandas UDF Scalar multi-colonnes ──────────────────────────────────────────
@pandas_udf(T.DoubleType())
def compute_emi(principal: pd.Series,
                rate: pd.Series,
                tenure: pd.Series) -> pd.Series:
    """Calcul de mensualité de prêt (EMI)."""
    r = rate / 12 / 100
    n = tenure
    emi = principal * r * (1 + r)**n / ((1 + r)**n - 1)
    return emi.round(2)

loans = spark.createDataFrame([
    (1, 200000.0, 5.5, 240),
    (2, 500000.0, 4.0, 360),
], ["id", "principal", "annual_rate_pct", "months"])

loans.withColumn("monthly_payment",
    compute_emi(F.col("principal"), F.col("annual_rate_pct"), F.col("months"))
).show()

# ── Pandas UDF grouped_agg — Agrégation ───────────────────────────────────────
@pandas_udf(T.DoubleType())
def weighted_avg(values: pd.Series, weights: pd.Series) -> float:
    """Moyenne pondérée — opération pandas impossible avec F.*"""
    return (values * weights).sum() / weights.sum()

df_scores = spark.createDataFrame([
    ("group_A", 90.0, 3.0),
    ("group_A", 75.0, 1.0),
    ("group_B", 80.0, 2.0),
    ("group_B", 95.0, 4.0),
], ["group", "score", "weight"])

df_scores.groupBy("group").agg(
    weighted_avg(F.col("score"), F.col("weight")).alias("weighted_avg_score")
).show()

# ── applyInPandas() — Transformation par groupe avec pandas complet ───────────
from pyspark.sql.types import StructType

# Normaliser les scores par groupe (z-score)
schema_out = T.StructType([
    T.StructField("group", T.StringType(), True),
    T.StructField("score", T.DoubleType(), True),
    T.StructField("z_score", T.DoubleType(), True),
])

def normalize_group(pdf: pd.DataFrame) -> pd.DataFrame:
    """Appliqué sur chaque groupe séparément en tant que pandas DataFrame."""
    pdf["z_score"] = (pdf["score"] - pdf["score"].mean()) / pdf["score"].std()
    return pdf[["group", "score", "z_score"]]

df_scores.groupBy("group").applyInPandas(normalize_group, schema=schema_out).show()

# ── mapInPandas() — Transformation partition par partition ────────────────────
def process_partition(iterator):
    """Chaque partition devient un batch de DataFrames pandas."""
    for pdf in iterator:
        pdf["score_normalized"] = (pdf["score"] - pdf["score"].min()) / \
                                  (pdf["score"].max() - pdf["score"].min())
        yield pdf

schema_proc = df_scores.schema.add("score_normalized", T.DoubleType(), True)
df_scores.mapInPandas(process_partition, schema=schema_proc).show()
```

---

## 19. SQL sur DataFrames

```python
# ══════════════════════════════════════════════════════════════════
# VUES TEMPORAIRES
# ══════════════════════════════════════════════════════════════════

# Vue temporaire locale à la session
df.createOrReplaceTempView("employees")

# Vue globale (accessible depuis d'autres sessions SparkSession)
df.createOrReplaceGlobalTempView("employees_global")

# Vérifier les vues existantes
spark.catalog.listTables().show()

# ── SQL standard ──────────────────────────────────────────────────────────────
result = spark.sql("""
    SELECT
        department,
        COUNT(*)                              AS headcount,
        ROUND(AVG(salary), 2)                 AS avg_salary,
        MAX(salary)                           AS max_salary,
        MIN(salary)                           AS min_salary,
        PERCENTILE_APPROX(salary, 0.5)        AS median_salary
    FROM employees
    GROUP BY department
    ORDER BY avg_salary DESC
""")
result.show()

# ── SQL avec CTE ──────────────────────────────────────────────────────────────
spark.sql("""
    WITH dept_stats AS (
        SELECT
            department,
            AVG(salary) AS dept_avg,
            MAX(salary) AS dept_max
        FROM employees
        GROUP BY department
    ),
    ranked AS (
        SELECT
            e.*,
            ds.dept_avg,
            ds.dept_max,
            ROUND(e.salary / ds.dept_avg * 100, 2) AS pct_of_avg,
            RANK() OVER (PARTITION BY e.department ORDER BY e.salary DESC) AS rank_in_dept
        FROM employees e
        JOIN dept_stats ds ON e.department = ds.department
    )
    SELECT *
    FROM ranked
    WHERE rank_in_dept <= 2
    ORDER BY department, rank_in_dept
""").show()

# ── SQL avec Window Functions ────────────────────────────────────────────────
spark.sql("""
    SELECT
        id, name, department, salary,
        AVG(salary) OVER (PARTITION BY department)    AS dept_avg,
        RANK()      OVER (PARTITION BY department ORDER BY salary DESC) AS dept_rank,
        SUM(salary) OVER (PARTITION BY department
                          ORDER BY id
                          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative
    FROM employees
    ORDER BY department, dept_rank
""").show()

# ── Requêtes SQL dynamiques ───────────────────────────────────────────────────
target_dept = "Engineering"
min_salary  = 80000

query = f"""
    SELECT name, salary
    FROM employees
    WHERE department = '{target_dept}'
      AND salary > {min_salary}
    ORDER BY salary DESC
"""
spark.sql(query).show()

# ── DDL SQL ───────────────────────────────────────────────────────────────────
spark.sql("SHOW DATABASES").show()
spark.sql("USE default")
spark.sql("SHOW TABLES").show()
spark.sql("DESCRIBE TABLE employees").show()    # Via TempView

# ── spark.catalog API ─────────────────────────────────────────────────────────
spark.catalog.tableExists("employees")         # True
spark.catalog.dropTempView("employees")        # Supprimer la vue
spark.catalog.clearCache()                     # Vider le cache

# ── Interopérabilité DF ↔ SQL ─────────────────────────────────────────────────
# DataFrame → SQL
df.createOrReplaceTempView("my_data")
result = spark.sql("SELECT * FROM my_data WHERE salary > 80000")

# SQL → DataFrame (travailler dessus)
result.filter(F.col("department") == "Engineering").show()
```

---

## 20. Lecture & Écriture (I/O)

### 20.1 Écriture de DataFrames

```python
result_df = df.withColumn("level",
    F.when(F.col("salary") > 90000, "Senior").otherwise("Junior")
)

# ══════════════════════════════════════════════════════════════════
# MODES D'ÉCRITURE
# ══════════════════════════════════════════════════════════════════
# "overwrite"  → Écrase les données existantes
# "append"     → Ajoute aux données existantes
# "ignore"     → Ne fait rien si le chemin existe déjà
# "error"      → Erreur si le chemin existe (défaut)
# "errorIfExists" → Identique à "error"

# ── CSV ───────────────────────────────────────────────────────────────────────
result_df.write \
    .mode("overwrite") \
    .option("header", "true") \
    .option("sep", ";") \
    .option("encoding", "UTF-8") \
    .option("quote", '"') \
    .option("escape", '"') \
    .option("nullValue", "NULL") \
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss") \
    .csv("hdfs:///output/employees_csv/")

# ── Parquet (recommandé en production) ───────────────────────────────────────
result_df.write \
    .mode("overwrite") \
    .option("compression", "snappy") \
    .parquet("hdfs:///output/employees_parquet/")

# Autres compressions : "gzip", "lz4", "zstd", "brotli", "none"
spark.conf.set("spark.sql.parquet.compression.codec", "snappy")

# ── ORC ───────────────────────────────────────────────────────────────────────
result_df.write \
    .mode("overwrite") \
    .option("compression", "zlib") \
    .orc("hdfs:///output/employees_orc/")

# ── JSON ──────────────────────────────────────────────────────────────────────
result_df.write \
    .mode("overwrite") \
    .option("compression", "gzip") \
    .json("hdfs:///output/employees_json/")

# ── JDBC ──────────────────────────────────────────────────────────────────────
result_df.write \
    .mode("append") \
    .format("jdbc") \
    .option("url",    "jdbc:postgresql://db:5432/analytics") \
    .option("dbtable", "public.employee_stats") \
    .option("user",   "spark") \
    .option("password", "secret") \
    .option("batchsize", "10000") \
    .option("isolationLevel", "READ_COMMITTED") \
    .save()

# ── Delta Lake ────────────────────────────────────────────────────────────────
result_df.write \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .format("delta") \
    .save("hdfs:///output/employees_delta/")

# Écriture sur table Delta avec merge (upsert)
# Nécessite DeltaTable.forPath(spark, ...)
```

### 20.2 Partitionnement à l'écriture

```python
# ── partitionBy() — Partitionner les fichiers par valeurs de colonnes ──────────
result_df.write \
    .mode("overwrite") \
    .partitionBy("department") \
    .parquet("hdfs:///output/by_dept/")
# Crée la structure :
# by_dept/
#   department=Engineering/  part-00000.parquet
#   department=Marketing/    part-00000.parquet
#   department=HR/           part-00000.parquet

# Partitionnement multi-niveaux (Hive-style)
df_with_dates = result_df.withColumn("year",  F.year(F.to_date("hire_date"))) \
                         .withColumn("month", F.month(F.to_date("hire_date")))

df_with_dates.write \
    .mode("overwrite") \
    .partitionBy("department", "year", "month") \
    .parquet("hdfs:///output/partitioned/")
# Crée : department=Engineering/year=2021/month=3/part-00000.parquet

# ── Contrôler le nombre de fichiers de sortie ─────────────────────────────────
# Option 1 : coalesce / repartition avant l'écriture
result_df.coalesce(1).write.mode("overwrite").parquet("hdfs:///output/single_file/")
result_df.repartition(5).write.mode("overwrite").parquet("hdfs:///output/5_files/")

# Option 2 : maxRecordsPerFile
result_df.write \
    .mode("overwrite") \
    .option("maxRecordsPerFile", "1000000") \
    .parquet("hdfs:///output/capped/")

# ── bucketBy() — Pour des jointures optimisées futures ────────────────────────
result_df.write \
    .mode("overwrite") \
    .bucketBy(8, "id") \
    .sortBy("id") \
    .saveAsTable("employees_bucketed")
# Nécessite un Hive Metastore (pas disponible pour les chemins directs)
```

### 20.3 Lecture avec optimisations

```python
# ── Predicate pushdown — Filtrer au niveau de la lecture ─────────────────────
# Spark pousse automatiquement les filtres vers la lecture Parquet/ORC
df_filtered = spark.read.parquet("hdfs:///data/events/") \
    .filter(F.col("department") == "Engineering")  # Pushdown vers la lecture

# ── Partition pruning — Lire seulement les partitions nécessaires ─────────────
# Avec des données partitionnées par (year, month) :
df_pruned = spark.read.parquet("hdfs:///data/events/") \
    .filter((F.col("year") == 2024) & (F.col("month") == 1))
# Spark ne lira que hdfs:///data/events/year=2024/month=1/

# ── Column pruning — Lire seulement les colonnes nécessaires ─────────────────
# Parquet est colonnaire → ne lit que les colonnes demandées
df_cols = spark.read.parquet("hdfs:///data/employees/") \
    .select("id", "name", "salary")  # Seules ces 3 colonnes sont lues

# ── Gestion des schémas en évolution ─────────────────────────────────────────
# mergeSchema : Tolérer des Parquets avec schémas légèrement différents
df_merged_schema = spark.read \
    .option("mergeSchema", "true") \
    .parquet("hdfs:///data/evolving_schema/")

# ── Lire plusieurs formats ensemble ───────────────────────────────────────────
# Via les tables du Catalog
spark.sql("CREATE TABLE IF NOT EXISTS logs USING parquet LOCATION 'hdfs:///data/logs/'")
spark.table("logs").show()

# ── Contrôle des corrupted files ──────────────────────────────────────────────
df_safe = spark.read \
    .option("badRecordsPath", "/tmp/bad_records/") \
    .csv("hdfs:///data/potentially_corrupt/")
```

---

## 21. Partitionnement & Bucketing

```python
# ══════════════════════════════════════════════════════════════════
# GESTION DES PARTITIONS EN MÉMOIRE
# ══════════════════════════════════════════════════════════════════

# Voir le nb de partitions
print(df.rdd.getNumPartitions())   # Partitions en mémoire

# Contrôle du shuffle partitions (spark.sql.shuffle.partitions)
spark.conf.set("spark.sql.shuffle.partitions", "200")  # Défaut = 200
spark.conf.set("spark.sql.shuffle.partitions", "8")    # Pour dev local

# Repartitionner (avec shuffle)
df_20 = df.repartition(20)
df_by_dept = df.repartition("department")              # Hash sur colonne
df_by_dept_sal = df.repartition(10, "department", "salary")

# coalesce() — Réduire sans shuffle
df_small = df_20.coalesce(4)

# ── Adaptive Query Execution (Spark 3.x) ─────────────────────────────────────
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
spark.conf.set("spark.sql.adaptive.coalescePartitions.minPartitionNum", "1")
spark.conf.set("spark.sql.adaptive.coalescePartitions.initialPartitionNum", "200")
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
spark.conf.set("spark.sql.adaptive.skewJoin.skewedPartitionFactor", "5")
spark.conf.set("spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes", "256MB")

# ── Visualiser la distribution des partitions ─────────────────────────────────
from pyspark.sql.functions import spark_partition_id

df.withColumn("partition_id", spark_partition_id()) \
  .groupBy("partition_id") \
  .count() \
  .orderBy("partition_id") \
  .show()

# ══════════════════════════════════════════════════════════════════
# PERSISTANCE / CACHING
# ══════════════════════════════════════════════════════════════════

from pyspark import StorageLevel

# cache() = MEMORY_AND_DISK (depuis Spark 3.x, était MEMORY_ONLY en Spark 2.x)
df.cache()
df.persist()                                       # Identique à cache()
df.persist(StorageLevel.MEMORY_ONLY)               # RAM uniquement
df.persist(StorageLevel.MEMORY_AND_DISK)           # ← RECOMMANDÉ
df.persist(StorageLevel.DISK_ONLY)                 # Disque uniquement
df.persist(StorageLevel.MEMORY_ONLY_SER)           # Sérialisé (moins de RAM)

# Libérer le cache
df.unpersist()
df.unpersist(blocking=True)   # Attendre la libération effective

# Vérifier si un DataFrame est en cache
print(df.is_cached)           # True / False
print(df.storageLevel)        # StorageLevel(...)

# ── Pattern de caching stratégique ───────────────────────────────────────────
# Cacher APRÈS les transformations coûteuses, AVANT les actions multiples
cleaned_df = (
    spark.read.parquet("hdfs:///data/raw/")
    .filter(F.col("event_date") >= "2024-01-01")
    .dropDuplicates(["user_id", "session_id"])
    .withColumn("enriched_field", F.when(F.col("type") == "A", "Alpha").otherwise("Beta"))
).persist(StorageLevel.MEMORY_AND_DISK)   # ← Cacher ici

# Réutiliser sans recalcul
count1   = cleaned_df.filter(F.col("enriched_field") == "Alpha").count()
count2   = cleaned_df.filter(F.col("enriched_field") == "Beta").count()
agg_result = cleaned_df.groupBy("country").agg(F.count("*")).collect()

cleaned_df.unpersist()  # Nettoyer
```

---

## 22. Optimisation & Catalyst Explain

### 22.1 Lire et comprendre le plan

```python
df.filter(F.col("salary") > 80000) \
  .groupBy("department") \
  .agg(F.avg("salary")) \
  .orderBy(F.desc("avg(salary)"))

# Voir les différents plans
df_complex = df.join(departments, "dept_id").filter(F.col("salary") > 80000)

df_complex.explain()               # Physical Plan seulement
df_complex.explain(True)           # Parsed + Analyzed + Optimized + Physical
df_complex.explain("formatted")    # Format structuré (Spark 3.x)
df_complex.explain("extended")     # Identique à explain(True)
df_complex.explain("cost")         # Avec statistiques de coût
df_complex.explain("codegen")      # Code Tungsten généré

# Lire le plan :
# == Physical Plan ==
# *(3) Sort [avg(salary) DESC NULLS LAST], true, 0
# +- Exchange rangepartitioning(avg(salary) DESC NULLS LAST, 200), ENSURE_REQUIREMENTS
#    +- *(2) HashAggregate(keys=[department], functions=[avg(salary)])
#       +- Exchange hashpartitioning(department, 200), ENSURE_REQUIREMENTS
#          +- *(1) Filter (isnotnull(salary) AND (salary > 80000.0))
#             +- *(1) Scan ...
#
# *(n) → Whole Stage Code Generation (Tungsten) → bonne chose !
# Exchange → Shuffle réseau → coûteux, minimiser
```

### 22.2 Optimisations applicatives

```python
# ── 1. Predicate Pushdown — Filtrer tôt ──────────────────────────────────────
# ❌ Filtrage tardif (mauvais)
df.join(departments, "dept_id") \
  .filter(F.col("salary") > 80000) \
  .explain("formatted")

# ✅ Catalyst applique automatiquement le pushdown, mais parfois on peut l'aider
df.filter(F.col("salary") > 80000) \
  .join(departments, "dept_id") \
  .explain("formatted")

# ── 2. Column Pruning — Ne sélectionner que le nécessaire ────────────────────
# ❌ Lire toutes les colonnes puis filtrer
df_all = spark.read.parquet("hdfs:///data/wide_table/")  # 200 colonnes
result = df_all.select("id", "name", "salary")           # Trop tard (Parquet OK mais...)

# ✅ Parquet prune automatiquement, mais être explicite aide pour d'autres formats
df_pruned = spark.read.parquet("hdfs:///data/wide_table/").select("id", "name", "salary")

# ── 3. Broadcast Join — Éviter le shuffle du petit DataFrame ─────────────────
# Seuil auto
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "100MB")

# Force manuelle
from pyspark.sql.functions import broadcast
result = df.join(broadcast(small_lookup_df), "key_col")

# ── 4. Coalesce vs Repartition ────────────────────────────────────────────────
# Repartition → shuffle complet (augmenter ou réduire)
# Coalesce    → fusionne des partitions locales (réduire SEULEMENT)

df_big.coalesce(10).write.parquet("...")      # ✅ Réduire sans shuffle
df_big.repartition(200).groupBy("key")...    # ✅ Augmenter avant shuffle

# ── 5. Skew Join — Gérer les données déséquilibrées ──────────────────────────
# AQE le détecte auto (Spark 3.x), mais hint manuel si nécessaire
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")

# Manual skew hint
result = df1.hint("skew", "join_key").join(df2, "join_key")

# ── 6. Optimiser groupBy → agg avant join ─────────────────────────────────────
# ❌ Join puis groupBy (beaucoup de données dans le join)
result_bad = events.join(users, "user_id") \
    .groupBy("country").agg(F.count("*"))

# ✅ groupBy tôt (réduire les données AVANT le join)
events_agg = events.groupBy("user_id").agg(F.count("*").alias("event_count"))
result_good = events_agg.join(users.select("user_id", "country"), "user_id") \
    .groupBy("country").agg(F.sum("event_count"))

# ── 7. Hint d'optimisation ────────────────────────────────────────────────────
df.hint("broadcast")                   # Forcer broadcast
df.hint("merge")                       # Forcer SortMergeJoin
df.hint("shuffle_hash")                # Forcer ShuffleHashJoin
df.hint("shuffle_replicate_nl")        # NestedLoopJoin (cartésien distribué)
df.hint("rebalance")                   # Rééquilibrer les partitions (AQE)
df.hint("coalesce", 5)                 # Coalesce via hint
df.hint("repartition", 10)             # Repartition via hint
df.hint("repartition", 10, "dept")    # Repartition par colonne via hint

# ── 8. Statistiques de tables (CBO — Cost-Based Optimizer) ────────────────────
# Nécessite les tables Hive/Metastore
spark.sql("ANALYZE TABLE employees COMPUTE STATISTICS")
spark.sql("ANALYZE TABLE employees COMPUTE STATISTICS FOR COLUMNS id, salary, department")
spark.conf.set("spark.sql.cbo.enabled", "true")
spark.conf.set("spark.sql.statistics.histogram.enabled", "true")
```

---

## 23. Anti-Patterns & Pièges Classiques

### ❌ Anti-Pattern 1 : Appel à `count()` pour vérifier si vide

```python
# ❌ count() déclenche un full scan
if df.count() == 0:
    pass  # Lent !

# ✅ take() s'arrête dès le premier élément
if len(df.take(1)) == 0:
    pass  # Beaucoup plus rapide !

# ✅ isEmpty() (Spark 3.3+)
if df.isEmpty():
    pass
```

### ❌ Anti-Pattern 2 : Chaîner trop de `withColumn()`

```python
# ❌ Chaque withColumn() crée un nouveau nœud dans le plan (plan explosion)
df2 = df.withColumn("c1", F.col("salary") * 1.1) \
        .withColumn("c2", F.col("salary") * 1.2) \
        .withColumn("c3", F.col("salary") * 1.3) \
        .withColumn("c4", F.col("salary") * 1.4) \
        # ... 50 withColumn de plus → plan TRÈS profond = lent

# ✅ Utiliser select() pour tout faire en une passe (Catalyst optimise mieux)
df2 = df.select(
    "*",
    (F.col("salary") * 1.1).alias("c1"),
    (F.col("salary") * 1.2).alias("c2"),
    (F.col("salary") * 1.3).alias("c3"),
    (F.col("salary") * 1.4).alias("c4"),
)

# ✅ Ou withColumns() (Spark 3.3+) — 1 seul nœud de plan
df2 = df.withColumns({
    "c1": F.col("salary") * 1.1,
    "c2": F.col("salary") * 1.2,
    "c3": F.col("salary") * 1.3,
})
```

### ❌ Anti-Pattern 3 : UDF Python au lieu de fonctions natives

```python
# ❌ UDF Python — désoptimisé (pas de Catalyst, pas de Tungsten)
@udf(T.IntegerType())
def get_year(date_str):
    from datetime import datetime
    return datetime.strptime(date_str, "%Y-%m-%d").year if date_str else None

df.withColumn("year", get_year(F.col("date_str")))

# ✅ Fonction native — Catalyst optimise, Tungsten vectorise
df.withColumn("year", F.year(F.to_date(F.col("date_str"))))
```

### ❌ Anti-Pattern 4 : `collect()` + traitement Python en boucle

```python
# ❌ Ramener tout en Python et traiter localement = perd tout le parallélisme
all_rows = df.collect()
for row in all_rows:
    if row["salary"] > 80000:
        # Traitement... inutile, aurait pu être un filter().map()
        pass

# ✅ Garder le traitement sur le cluster
df.filter(F.col("salary") > 80000).show()
```

### ❌ Anti-Pattern 5 : Jointure sans gérer l'ambiguïté des colonnes

```python
# ❌ Jointure avec colonnes homonymes → AnalysisException ou résultats imprévisibles
df1 = spark.createDataFrame([(1, "A")], ["id", "value"])
df2 = spark.createDataFrame([(1, "B")], ["id", "value"])

joined = df1.join(df2, df1["id"] == df2["id"])
# joined["value"] → AMBIGU → AnalysisException !

# ✅ Toujours aliaser les DataFrames ou renommer avant jointure
d1 = df1.alias("d1")
d2 = df2.alias("d2")

joined_clean = d1.join(d2, "id").select(
    F.col("d1.id"),
    F.col("d1.value").alias("value_from_d1"),
    F.col("d2.value").alias("value_from_d2"),
)
```

### ❌ Anti-Pattern 6 : Écrire des fichiers sans contrôler le nombre

```python
# ❌ Écriture de 500 petits fichiers → "small file problem" = lenteur en lecture
df.groupBy("user_id").agg(F.count("*")).write.parquet("hdfs:///output/")
# → 500 fichiers de 5KB

# ✅ Contrôler le nombre de fichiers de sortie
df.groupBy("user_id").agg(F.count("*")) \
  .coalesce(10) \                          # Ou repartition selon le volume
  .write.mode("overwrite") \
  .parquet("hdfs:///output/")
```

### ❌ Anti-Pattern 7 : `groupByKey()` (RDD) → préférer DataFrame groupBy

```python
# ❌ Passer en RDD pour un groupBy → perd les optimisations DataFrame
df.rdd.groupBy(lambda row: row["department"]).mapValues(list)

# ✅ Rester en DataFrame
df.groupBy("department").agg(F.collect_list("name"))
```

### ❌ Anti-Pattern 8 : Négliger les nulls dans les agrégations

```python
# ⚠️ Les fonctions d'agrégation ignorent les nulls par défaut
# avg(salary) ignore les nulls → résultat différent de (sum/count_total)

df_n = spark.createDataFrame([(1, 100.0), (2, None), (3, 200.0)], ["id", "salary"])

df_n.agg(
    F.avg("salary").alias("avg_ignore_nulls"),            # → 150.0  (2 valeurs)
    (F.sum("salary") / F.count("*")).alias("avg_with_null"),  # → 100.0 (3 valeurs)
    F.count("salary").alias("count_non_null"),            # → 2
    F.count("*").alias("count_all"),                      # → 3
).show()
```

---

## 24. Récapitulatif — Toutes les Fonctions par Catégorie

```
══════════════════════════════════════════════════════════════════════════════
CRÉATION
══════════════════════════════════════════════════════════════════════════════
spark.createDataFrame(data, schema)
spark.read.csv/json/parquet/orc/avro/jdbc(...)
spark.read.format(...).load(...)
spark.table("table_name")
spark.sql("SELECT ...")
df.rdd → DataFrame.fromRDD(...)

══════════════════════════════════════════════════════════════════════════════
SÉLECTION & PROJECTION
══════════════════════════════════════════════════════════════════════════════
df.select(*cols)
df.selectExpr(*exprs)
df.drop(*cols)
df.withColumn(name, expr)
df.withColumns({name: expr, ...})         [Spark 3.3+]
df.withColumnRenamed(old, new)

══════════════════════════════════════════════════════════════════════════════
FILTRAGE
══════════════════════════════════════════════════════════════════════════════
df.filter(condition) = df.where(condition)
col.isin(list)   col.between(a,b)   col.like(p)   col.rlike(regex)
col.isNull()     col.isNotNull()    col.eqNullSafe(val)
F.isnan(col)

══════════════════════════════════════════════════════════════════════════════
TRANSFORMATION DE COLONNES
══════════════════════════════════════════════════════════════════════════════
F.col(name)         F.lit(value)         F.expr(sql_str)
F.when(c,v).when(c,v).otherwise(v)
F.coalesce(*cols)   F.nullif(col, val)
F.cast(type)

══════════════════════════════════════════════════════════════════════════════
AGRÉGATION
══════════════════════════════════════════════════════════════════════════════
df.groupBy(*cols).agg(...)
df.groupBy(*cols).count/sum/avg/min/max()
df.rollup(*cols).agg(...)
df.cube(*cols).agg(...)
F.count/countDistinct/approx_count_distinct
F.sum/avg/mean/min/max/first/last
F.stddev/stddev_pop/variance/var_pop
F.skewness/kurtosis/corr/covar_samp
F.collect_list/collect_set
F.percentile_approx
F.sum_distinct

══════════════════════════════════════════════════════════════════════════════
PIVOT & UNPIVOT
══════════════════════════════════════════════════════════════════════════════
df.groupBy(...).pivot(col, values).agg(...)
df.selectExpr("stack(N, 'k', col, ...) AS (key, val)")
df.unpivot(ids, values, varName, valName) [Spark 3.4+]

══════════════════════════════════════════════════════════════════════════════
JOINTURES
══════════════════════════════════════════════════════════════════════════════
df.join(other, on, how)
how: inner / left / right / full / left_semi / left_anti / cross
F.broadcast(df)
df.hint("broadcast" / "merge" / "shuffle_hash")

══════════════════════════════════════════════════════════════════════════════
WINDOW FUNCTIONS
══════════════════════════════════════════════════════════════════════════════
Window.partitionBy().orderBy().rowsBetween()/rangeBetween()
F.row_number/rank/dense_rank/percent_rank/ntile
F.lag/lead
F.first/last/nth_value
F.sum/avg/min/max/count (over window)

══════════════════════════════════════════════════════════════════════════════
FONCTIONS STRING
══════════════════════════════════════════════════════════════════════════════
F.upper/lower/initcap
F.trim/ltrim/rtrim
F.concat/concat_ws
F.substring/substr
F.split/length/instr
F.regexp_extract/regexp_replace/regexp_extract_all
F.lpad/rpad/repeat/reverse
F.soundex/levenshtein
F.base64/unbase64/crc32
F.get_json_object/json_tuple/from_json/to_json

══════════════════════════════════════════════════════════════════════════════
FONCTIONS DATE & TIMESTAMP
══════════════════════════════════════════════════════════════════════════════
F.to_date/to_timestamp/from_unixtime/unix_timestamp
F.current_date/current_timestamp
F.year/quarter/month/dayofmonth/dayofweek/dayofyear/weekofyear
F.hour/minute/second
F.date_format/date_add/date_sub/add_months/last_day/next_day
F.datediff/months_between
F.trunc/date_trunc
F.from_utc_timestamp/to_utc_timestamp/convert_timezone

══════════════════════════════════════════════════════════════════════════════
FONCTIONS MATHÉMATIQUES
══════════════════════════════════════════════════════════════════════════════
F.round/floor/ceil/abs/sqrt/pow/log/log2/log10/exp
F.sin/cos/tan/asin/acos/atan/atan2
F.rand/randn   F.monotonically_increasing_id
F.greatest/least   F.factorial/shiftLeft/shiftRight

══════════════════════════════════════════════════════════════════════════════
TYPES COMPLEXES
══════════════════════════════════════════════════════════════════════════════
F.array/array_contains/array_distinct/array_sort/array_union/intersect/except
F.explode/explode_outer/posexplode
F.size/slice/flatten/reverse
F.element_at/getItem
F.transform/filter/exists/forall/aggregate/zip_with
F.arrays_zip/arrays_overlap/array_position/array_append/array_prepend
F.struct   F.create_map/map_keys/map_values/map_entries
F.map_filter/transform_values/map_concat/map_contains_key
F.explode (sur Map aussi)

══════════════════════════════════════════════════════════════════════════════
GESTION DES NULLS
══════════════════════════════════════════════════════════════════════════════
df.dropna(how, thresh, subset)
df.fillna(value, subset)
df.replace(to_replace, value, subset)
df.na.drop/fill/replace(...)
F.isnull/isnan/coalesce/nullif

══════════════════════════════════════════════════════════════════════════════
OPÉRATIONS ENSEMBLISTES
══════════════════════════════════════════════════════════════════════════════
df.union(other)           ← UNION ALL
df.unionByName(other)     ← UNION ALL par nom de colonne
df.distinct()             ← DISTINCT
df.intersect(other)       ← INTERSECT
df.intersectAll(other)    ← INTERSECT ALL
df.exceptAll(other)       ← EXCEPT ALL
df.subtract(other)        ← EXCEPT

══════════════════════════════════════════════════════════════════════════════
TRI & DÉDUPLICATION
══════════════════════════════════════════════════════════════════════════════
df.orderBy(*cols)  =  df.sort(*cols)
F.asc/desc/asc_nulls_last/asc_nulls_first/desc_nulls_last
df.distinct()
df.dropDuplicates(subset)
df.limit(n)
df.sample(fraction, seed)
df.sampleBy(col, fractions, seed)

══════════════════════════════════════════════════════════════════════════════
UDFs
══════════════════════════════════════════════════════════════════════════════
@udf(returnType)   udf(func, returnType)
@pandas_udf(returnType)
df.groupBy(...).applyInPandas(func, schema)
df.mapInPandas(func, schema)
spark.udf.register(name, func, returnType)

══════════════════════════════════════════════════════════════════════════════
ACTIONS (déclenchent l'exécution)
══════════════════════════════════════════════════════════════════════════════
df.show(n, truncate, vertical)
df.collect()    df.take(n)    df.first()    df.head(n)
df.count()      df.isEmpty()               [Spark 3.3+]
df.describe()   df.summary()
df.toPandas()
df.write.csv/json/parquet/orc/jdbc/format(...)
df.createOrReplaceTempView(name)
df.createOrReplaceGlobalTempView(name)
df.explain(...)

══════════════════════════════════════════════════════════════════════════════
PERSISTANCE
══════════════════════════════════════════════════════════════════════════════
df.cache()
df.persist(StorageLevel.MEMORY_AND_DISK)
df.unpersist()
df.is_cached     df.storageLevel

══════════════════════════════════════════════════════════════════════════════
MÉTA-INFORMATIONS
══════════════════════════════════════════════════════════════════════════════
df.schema        df.printSchema()
df.dtypes        df.columns
df.rdd.getNumPartitions()
df.explain(mode)
spark.catalog.*
```

---

> **💡 Conseil final Senior Engineer :**  
> Les DataFrames PySpark sont l'outil de prédilection pour 95% des traitements Big Data modernes. Leur force réside dans le **Catalyst Optimizer** qui réécrit automatiquement vos requêtes pour les rendre efficaces. La règle d'or : **restez dans l'API SQL/DataFrame aussi longtemps que possible** — chaque fois que vous passez en RDD ou en UDF Python, vous abandonnez ces optimisations. Maîtrisez les Window Functions et l'optimisation des jointures : ces deux domaines représentent 80% des gains de performance observables dans les pipelines de production.

---

*Documentation générée pour PySpark 3.5.x — 2025*  
*Apache Spark™ est une marque déposée de la Apache Software Foundation.*
