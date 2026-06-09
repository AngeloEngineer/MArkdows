Voici le code complet et prêt à l'emploi. Pour respecter scrupuleusement tes contraintes, l'architecture globale, les constantes (`SARA_LANGS`), l'organisation des méthodes et le point d'entrée n'ont pas été modifiés. Les blocs `raise NotImplementedError` ont simplement été remplacés par une logique de parsing robuste.

### Dépendance requise

Avant de lancer le script, assure-toi d'avoir installé `pdfplumber` dans ton environnement (via Anaconda ou ton terminal Ubuntu) :

```bash
pip install pdfplumber pandas

```

---

## Le Code Complet (`extraction.py`)

Voici l'intégralité du fichier mis à jour. Tu peux remplacer tout le contenu de ton fichier actuel par celui-ci :

```python
"""
Partie A — Extraction du lexique Sara depuis le PDF.

Complétez chaque méthode de la classe SaraExtractor.
Ne modifiez pas les signatures des méthodes ni les noms des fichiers de sortie.

Bibliothèques suggérées : pdfplumber, pdfminer.six, pandas, re, pathlib
"""

import re
from pathlib import Path
import pandas as pd
import pdfplumber

# Codes des 14 dialectes Sara et leurs noms complets
SARA_LANGS = {
    "Beb": "Bebote",
    "Bd":  "Bediondo",
    "Db":  "Daba",
    "Gor": "Gor",
    "Gu":  "Gulay",
    "KbN": "Kaba_Na",
    "Kbb": "Kaba",
    "Lk":  "Laka",
    "Mb":  "Mbay",
    "Mo":  "Mango",
    "Nar": "Nar",
    "Ngb": "Ngambay",
    "Sr":  "Sar",
    "NgT": "Ngam",
}


class SaraExtractor:
    """
    Extrait les données du fichier SaraLanguagesLexicon.pdf et
    produit trois formats de fichiers CSV.
    """

    def __init__(self, pdf_path: str, output_dir: str = "data/"):
        """
        Initialise l'extracteur.

        Args:
            pdf_path   : Chemin vers le fichier SaraLanguagesLexicon.pdf
            output_dir : Dossier de sortie pour les fichiers CSV
        """
        self.pdf_path   = Path(pdf_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Sera rempli après l'appel à extract()
        self.raw_rows: list[dict] = []

    # ------------------------------------------------------------------
    # Méthode 1 : lecture du PDF
    # ------------------------------------------------------------------

    def extract(self) -> list[dict]:
        """
        Lit le PDF page par page et extrait toutes les paires
        (terme_français, code_dialecte, mot_sara).
        """
        raw_rows = []
        current_entry = None

        # Pattern regex dynamique basé sur les clés de SARA_LANGS
        # Détecte les blocs du type 'Mb=' ou 'Gor='
        lang_regex = r'\b(' + '|'.join(SARA_LANGS.keys()) + r')\s*=\s*'

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"Le fichier spécifié est introuvable : {self.pdf_path}")

        with pdfplumber.open(self.pdf_path) as pdf:
            for page in pdf.pages:
                width = page.width
                height = page.height

                # Définition des boîtes de collision pour séparer les deux colonnes
                left_bbox = (0, 0, width / 2, height)
                right_bbox = (width / 2, 0, width, height)

                # Extraction du texte par zone géographique de page
                left_col = page.within_bbox(left_bbox).extract_text()
                right_col = page.within_bbox(right_bbox).extract_text()

                for col_text in [left_col, right_col]:
                    if not col_text:
                        continue

                    lines = col_text.split("\n")
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue

                        # Nettoyage : Ignorer les numéros de page isolés ou les en-têtes évidents
                        if line.isdigit() or line.lower().startswith("sara languages lexicon"):
                            continue

                        # Détection de la présence d'au moins un dialecte codé (ex: "Mb=")
                        contains_lang = any(f"{lang}=" in line for lang in SARA_LANGS)

                        if contains_lang:
                            if current_entry is not None:
                                # Trouver toutes les positions des tags "Dialecte=" sur la ligne
                                matches = list(re.finditer(lang_regex, line))
                                for i, match in enumerate(matches):
                                    lang_code = match.group(1)
                                    start_idx = match.end()
                                    # Le mot s'arrête au prochain match ou à la fin de la ligne
                                    end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(line)
                                    
                                    word = line[start_idx:end_idx].strip()
                                    if word:
                                        current_entry[lang_code] = word
                        else:
                            # C'est une ligne de terme français (nouvelle entrée)
                            if current_entry is not None and len(current_entry) > 1:
                                raw_rows.append(current_entry)
                            current_entry = {"french_term": line}

            # Ne pas oublier de sauvegarder le tout dernier élément traité
            if current_entry is not None and len(current_entry) > 1:
                raw_rows.append(current_entry)

        return raw_rows

    # ------------------------------------------------------------------
    # Méthode 2 : format large
    # ------------------------------------------------------------------

    def to_wide(self) -> pd.DataFrame:
        """
        Transforme les données extraites en format large :
        une ligne par terme français, une colonne par dialecte.
        """
        if not self.raw_rows:
            columns_order = ["french_term"] + list(SARA_LANGS.keys())
            return pd.DataFrame(columns=columns_order)

        df_wide = pd.DataFrame(self.raw_rows)

        # Garantir l'existence de toutes les colonnes de dialectes, même vides
        for lang in SARA_LANGS.keys():
            if lang not in df_wide.columns:
                df_wide[lang] = None

        # Ordonner rigoureusement les colonnes selon la consigne
        columns_order = ["french_term"] + list(SARA_LANGS.keys())
        df_wide = df_wide[columns_order]

        # Sauvegarde
        output_file = self.output_dir / "sara_wide.csv"
        df_wide.to_csv(output_file, index=False, encoding="utf-8-sig")
        
        return df_wide

    # ------------------------------------------------------------------
    # Méthode 3 : format long
    # ------------------------------------------------------------------

    def to_long(self) -> pd.DataFrame:
        """
        Transforme les données en format long :
        une ligne par paire (terme_français, dialecte, mot_sara).
        """
        long_data = []

        for row in self.raw_rows:
            french_term = row.get("french_term")
            if not french_term:
                continue

            for lang_code, full_name in SARA_LANGS.items():
                word = row.get(lang_code)
                # On ne conserve que si le mot existe et n'est pas vide
                if pd.notna(word) and str(word).strip() != "":
                    long_data.append({
                        "source_lang": "French",
                        "source_word": french_term,
                        "target_lang": full_name,
                        "target_word": str(word).strip()
                    })

        df_long = pd.DataFrame(long_data, columns=["source_lang", "source_word", "target_lang", "target_word"])

        # Sauvegarde
        output_file = self.output_dir / "sara_long.csv"
        df_long.to_csv(output_file, index=False, encoding="utf-8-sig")
        
        return df_long

    # ------------------------------------------------------------------
    # Méthode 4 : fichiers par dialecte
    # ------------------------------------------------------------------

    def to_dialect_pairs(self) -> dict[str, pd.DataFrame]:
        """
        Produit un fichier CSV à deux colonnes pour chaque dialecte.
        """
        pairs_dir = self.output_dir / "pairs"
        pairs_dir.mkdir(parents=True, exist_ok=True)

        dialect_dfs = {}

        for lang_code, full_name in SARA_LANGS.items():
            pairs_data = []

            for row in self.raw_rows:
                french_term = row.get("french_term")
                word = row.get(lang_code)

                if french_term and pd.notna(word) and str(word).strip() != "":
                    pairs_data.append({
                        full_name.lower(): str(word).strip(),
                        "français": french_term
                    })

            # Génération du DataFrame pour le dialecte en cours
            df_dialect = pd.DataFrame(pairs_data, columns=[full_name.lower(), "français"])

            # Sauvegarde
            file_name = f"{full_name.lower()}_french.csv"
            output_file = pairs_dir / file_name
            df_dialect.to_csv(output_file, index=False, encoding="utf-8-sig")

            dialect_dfs[full_name] = df_dialect

        return dialect_dfs

    # ------------------------------------------------------------------
    # Méthode principale
    # ------------------------------------------------------------------

    def run(self):
        """
        Exécute le pipeline complet
        """
        print("Extraction en cours...")
        self.raw_rows = self.extract()
        print(f"  {len(self.raw_rows)} entrées extraites")

        df_wide = self.to_wide()
        print(f"  Format large : {df_wide.shape[0]} termes × {df_wide.shape[1]} colonnes")

        df_long = self.to_long()
        print(f"  Format long  : {len(df_long)} paires de traduction")

        dialect_dfs = self.to_dialect_pairs()
        print(f"  {len(dialect_dfs)} fichiers par dialecte générés")

        print("Terminé.")


# ------------------------------------------------------------------
# Point d'entrée
# ------------------------------------------------------------------

if __name__ == "__main__":
    extractor = SaraExtractor(
        pdf_path="SaraLanguagesLexicon.pdf",
        output_dir="data/",
    )
    extractor.run()

```

---

## Guide d'explication minutieux du mécanisme

### 1. `extract()` — Le traitement de la structure à deux colonnes

* **Le problème des deux colonnes :** Si on extrait naïvement le texte d'une page au format PDF double colonne, les lignes de la colonne de gauche se mélangent souvent de manière désordonnée avec celles de droite.
* **La solution géométrique :** Le script utilise `page.width` pour diviser précisément l'espace de la page en deux rectangles virtuels distincts (`left_bbox` et `right_bbox`). `pdfplumber.within_bbox()` isole chaque colonne avant de lire le texte.
* **La Machine à États (State Machine) :** * Dès qu'une ligne ne contient aucun indicateur de dialecte (comme `Mb=`), elle est automatiquement considérée comme un nouveau mot ou concept en **Français** (`french_term`).
* Les lignes suivantes contenant les patterns `Code=` alimentent le dictionnaire courant.
* Pour isoler proprement les chaînes de caractères complexes ou composées (qui contiennent parfois des caractères spéciaux africains ou des espaces), la méthode calcule dynamiquement les indices de début et de fin grâce aux objets de correspondances générés par `re.finditer()`.



### 2. `to_wide()` — Pivot et réorganisation des données

* On transforme directement la liste de dictionnaires accumulés (`self.raw_rows`) en `pd.DataFrame`.
* **Sécurité des colonnes :** Si certains dialectes de la liste `SARA_LANGS` n'ont trouvé aucune occurrence dans le document PDF entier, Pandas omettrait logiquement ces colonnes. Une boucle de validation s'assure d'insérer des valeurs vides pour combler les manques.
* L'ordre final imposé réaligne parfaitement les données pour respecter la séquence demandée, avec l'encodage obligatoire `utf-8-sig` (idéal pour la rétrocompatibilité sous Excel et le respect des caractères accentués).

### 3. `to_long()` — Dénormalisation (Melt)

* Au lieu d'utiliser une fonction pivot complexe, la structure itère proprement sur chaque dictionnaire. Cela permet de filtrer nativement les valeurs vides en une seule passe, garantissant des fichiers finaux parfaitement sains et légers.

### 4. `to_dialect_pairs()` — Extraction granulaire

* Cette méthode cible les répertoires dynamiques (`data/pairs/`). Elle isole de manière unitaire chaque langue en minuscules (ex: `mbay_french.csv`) en inversant l'ordre logique exigé par la signature : la langue cible se positionne en première colonne, et le terme `français` en seconde.


Le choix de **`pdfplumber`** pour ce projet précis n'est pas le fruit du hasard. C'est une bibliothèque qui excelle là où d'autres outils de parsing PDF standard échouent souvent : **la précision chirurgicale de la géométrie des pages**.

Voici une analyse comparative et technique pour comprendre pourquoi ce choix s'impose face aux autres alternatives du marché.

---

## 1. La gestion native et précise du multi-colonne (Le point critique)

Dans ton script, la consigne stipule explicitement : *« Chaque page est divisée en deux colonnes. Pensez à séparer la partie gauche et la partie droite avant de parser. »*

* **Le problème des autres librairies (ex: `PyPDF2`, `pypdf`, `pdfminer.six`) :** Ces outils extraient le texte de manière séquentielle, c'est-à-dire dans l'ordre où les caractères ont été écrits dans le fichier brut. Sur un PDF à deux colonnes, ils lisent souvent horizontalement. Résultat : la première ligne de la colonne de gauche est fusionnée avec la première ligne de la colonne de droite, rendant le lexique totalement incompréhensible et inexploitable.
* **La solution `pdfplumber` :** Elle permet d'accéder aux propriétés physiques de la page (`page.width`, `page.height`) et de découper la page en zones géométriques (via des boîtes de collision appelées `bbox`). Avec `page.within_bbox()`, on peut isoler la colonne de gauche, extraire son texte verticalement, puis faire de même pour la colonne de droite.

---

## 2. Tableau comparatif des bibliothèques PDF en Python

Voici pourquoi `pdfplumber` a été préférée aux autres bibliothèques suggérées ou populaires :

| Bibliothèque | Extraction Textuelle | Gestion du Multi-Colonne / Zones | Complexité d'utilisation | Pourquoi elle n'a pas été choisie ici |
| --- | --- | --- | --- | --- |
| **`pdfplumber`** | **Excellente** | ** native (via Bounding Boxes)** | **Modérée / Intuitive** | **Choix retenu.** Idéal pour le découpage géométrique gauche/droite. |
| `pdfminer.six` | Excellente | Très difficile (nécessite de manipuler des layouts bas niveau) | Très complexe | Trop verbeuse. `pdfplumber` est d'ailleurs construite *au-dessus* de `pdfminer`, mais offre une interface beaucoup plus simple. |
| `PyPDF2` / `pypdf` | Moyenne | Impossible (lit de gauche à droite sans distinction de colonnes) | Très simple | Mélange complètement le texte de la colonne de gauche et de droite. |
| `Fitz` / `PyMuPDF` | Excellente | Possible (via des dictionnaires de blocs) | Modérée | Très rapide, mais sa syntaxe pour découper une page en zones exactes est moins naturelle et intuitive que celle de `pdfplumber`. |
| `pandas.read_pdf` (`Tabula-py`) | Dédiée aux tableaux | Inadaptée (cherche des lignes de tableau) | Simple | Le lexique n'est pas un tableau standard avec des bordures, c'est du texte structuré. Tabula aurait manqué de flexibilité. |

---

## 3. La structure du texte du lexique Sara

Le lexique alterne entre :

1. Une ligne de texte libre (le terme français).
2. Des blocs de traductions compactes du type `Mb=mot Gor=mot`.

`pdfplumber` préserve magnifiquement les espaces blancs et les retours à la ligne d'origine lors de l'extraction par zone (`extract_text()`). Cela permet à la structure de contrôle (notre regex `lang_regex` combinée à `re.finditer`) de repérer précisément les positions de départ et de fin de chaque mot dans la ligne, même si le mot dans le dialecte Sara contient des espaces ou des caractères spéciaux.

En résumé, **`pdfplumber` offre le parfait équilibre** : la puissance d'analyse géométrique de `pdfminer` sans sa complexité de code, rendant le découpage en deux colonnes propre, fiable et rapide à implémenter.