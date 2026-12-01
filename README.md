# Wikipedia PageRank & Personalized PageRank (Nantes) — PySpark DataFrame

> **Cours :** Large Scale Data Management (2026–2027) — Pascal Molli (Nantes Université)  
> **Auteur :** **Mewen GRAIS**  
> **Dépôt GitHub :** https://github.com/Mewew-mew/PageRank_Mewen_Grais

---

## 1. Objectif & formulation mathématique

Ce projet implémente, **exclusivement avec l'API PySpark DataFrame** (aucun appel `.rdd`, aucune bibliothèque toute faite comme GraphFrames), un moteur unique et paramétrable sur le graphe des liens de Wikipedia anglophone (*WikiLinkGraphs*, instantané du **1er mars 2018**) :

- **$N = 13\,685\,336$ pages** (union distincte des pages sources et cibles).
- **$M = 163\,362\,641$ liens dirigés** (graphe simple dédupliqué, sans auto-boucles `src != dst`).
- **$16\,438$ *dangling nodes*** (pages sans aucun lien sortant, $\deg(u) = 0$).

À chaque itération ($d = 0{,}85$, initialisation $r^{(0)} = v$, exactement 20 itérations) :

$$r^{(t+1)}(p) = \bigl(1 - d + d\,D^{(t)}\bigr)\,v(p) + d \sum_{u \to p} \frac{r^{(t)}(u)}{\deg(u)}$$

avec $D^{(t)} = \sum_{u : \deg(u) = 0} r^{(t)}(u)$ la masse des *dangling nodes* redistribuée selon le vecteur de téléportation $v$ :
- **PageRank classique (PR)** : $v(p) = 1/N \approx 7{,}307 \times 10^{-8}$ pour toute page $p \in V$.
- **PageRank personnalisé (PPR) depuis Nantes (`page_id = 67453`)** : $v(67453) = 1$, et $v(p) = 0$ pour $p \neq 67453$.

L'invariant mathématique $\sum_{p \in V} r^{(t)}(p) = 1 \pm 10^{-6}$ est vérifié automatiquement à chaque itération (`sum(r_20) = 1.00000000` sur les runs PR et PPR).

---

## 2. Architecture du projet & validation locale

```text
.
├── README.md                         # Rapport expérimental complet
├── pyproject.toml                    # Dépendances (pyspark 3.5, networkx, scipy, pandas, pytest)
├── src/
│   ├── config.py                     # Constantes du sujet et SparkSession (AQE=false, K=96)
│   ├── data_prep.py                  # Anti-.csv.gz (Parquet partitionné) & sample induit 10 %
│   ├── pagerank.py                   # Moteur unifié PR/PPR co-partitionné + localCheckpoint
│   ├── analysis.py                   # Top 20 PR, Top 20 PPR, diagnostic seuils, Top 20 PPR/PR
│   └── main.py                       # Orchestrateur CLI (`prepare`, `sample`, `run`)
├── tests/
│   └── test_pagerank_networkx.py     # Validation unitaire PR & PPR contre networkx.pagerank
├── scripts/
│   ├── download_data.sh              # Téléchargement Zenodo -> GCS
│   ├── create_cluster.sh             # Création clusters Dataproc 2, 4, 6 workers (matériel identique)
│   └── submit_job.sh                 # Soumission spark-submit avec N exécuteurs YARN dédiés
└── results/
    ├── explain_iteration.txt         # Plan physique réel (Dataproc, K=96, 1 seul Exchange)
    ├── benchmarks.csv                # Temps de préparation et temps par itération (2, 4, 6 nœuds)
    ├── top20_pr.csv                  # Top 20 PageRank classique (2018)
    ├── top20_ppr_nantes.csv          # Top 20 PPR depuis Nantes (2018)
    ├── ppr_threshold_diagnostics.csv # Analyse de sensibilité du seuil PPR
    └── top20_ratio_ppr_pr.csv        # Top 20 du ratio PPR(p) / PR(p) filtré
```

Avant le passage sur cluster, l'exactitude mathématique (PR, PPR, gestion des *dangling nodes* et des sommets sans lien entrant) a été validée localement contre `networkx.pagerank` (`pytest tests/test_pagerank_networkx.py` → `3 passed`, écart $< 10^{-10}$ à 20 itérations et $< 10^{-6}$ à convergence), puis sur un sous-graphe induit de **10 %** centré sur Nantes (`625 504` sommets, `1 917 368` arêtes).

---

## 3. Top 20 du PageRank classique (2018) : quelle est l'entité au centre de Wikipedia ?

*(Source : [`results/top20_pr.csv`](results/top20_pr.csv), 100 % Wikipedia anglophone, 20 itérations.)*

| Rang | `page_id` | Titre Wikipedia | `PR(p)` |
| ---: | ---: | :--- | ---: |
| **1** | **3434750** | **United States** | **0.00141510** |
| 2 | 32927 | World War II | 0.00065467 |
| 3 | 31717 | United Kingdom | 0.00061889 |
| 4 | 11867 | Germany | 0.00055760 |
| 5 | 30680 | The New York Times | 0.00052740 |
| 6 | 10568 | Association football | 0.00052616 |
| 7 | 68253 | List of sovereign states | 0.00052390 |
| 8 | 273285 | Race and ethnicity in the United States Census | 0.00050022 |
| 9 | 14533 | India | 0.00049180 |
| 10 | 5042916 | Canada | 0.00046873 |
| 11 | 645042 | New York City | 0.00044345 |
| 12 | 11039790 | Animal | 0.00041228 |
| 13 | 606848 | Catholic Church | 0.00040909 |
| 14 | 5405 | China | 0.00040650 |
| 15 | 4689264 | Australia | 0.00039716 |
| 16 | 14532 | Italy | 0.00038761 |
| 17 | 17867 | London | 0.00038475 |
| 18 | 15573 | Japan | 0.00038274 |
| 19 | 25391 | Russia | 0.00037987 |
| 20 | 9316 | England | 0.00037978 |

### Analyse
L'entité au centre de Wikipedia anglophone en 2018 est très nettement **`United States`** (`PR = 0,001415`, soit plus du double du second, `World War II` à `0,000655`, et près de $19\,400\times$ le poids uniforme $1/N$). Ce classement s'explique par quatre facteurs structurels du graphe de Wikipedia en anglais :
1. **Biais culturel et géographique de l'édition anglophone** : `United States`, `United Kingdom`, `Canada`, `Australia`, `New York City`, `London` et `England` concentrent les liens des biographies, entreprises, œuvres culturelles et localités.
2. **Nœuds d'ancrage historiques et géopolitiques mondiaux** : `World War II`, `Germany`, `India`, `China`, `Italy`, `Japan`, `Russia` et `Catholic Church` sont cités transversalement à travers des centaines de milliers d'articles historiques.
3. **Effet des *templates*, infoboxes et sources de presse** : `List of sovereign states` (présent dans les infoboxes de pays), `Race and ethnicity in the United States Census` (cité automatiquement par les dizaines de milliers d'articles de villes/comtés américains générés par Rambot), et `The New York Times` (source de référence massivement liée dans les bibliographies).
4. **Taxonomies universelles** : `Animal` (sommet des infoboxes biologiques d'espèces animales) et `Association football` (sport comptant le plus grand nombre de biographies de joueurs/clubs).

---

## 4. Wikipedia vu depuis Nantes (`67453`) : PPR brut vs Ratio `PPR(p) / PR(p)`

### 4.1. Top 20 du PPR brut depuis Nantes (`results/top20_ppr_nantes.csv`)

| Rang | `page_id` | Titre Wikipedia | `PPR(p)` |
| ---: | ---: | :--- | ---: |
| **1** | **67453** | **Nantes** | **0.15220020** |
| 2 | 38523 | Departments of France | 0.00190921 |
| 3 | 410219 | Communes of France | 0.00168362 |
| 4 | 22989 | Paris | 0.00122198 |
| 5 | 32927 | World War II | 0.00105983 |
| 6 | 90579 | Loire-Atlantique | 0.00104683 |
| 7 | 31464821 | Loire | 0.00103959 |
| 8 | 3434750 | United States | 0.00103788 |
| 9 | 38748 | Brittany | 0.00084177 |
| 10 | 198748 | Pays de la Loire | 0.00083623 |
| 11 | 11867 | Germany | 0.00082515 |
| 12 | 31717 | United Kingdom | 0.00080738 |
| 13 | 196444 | Communes of the Loire-Atlantique department | 0.00076482 |
| 14 | 74493 | Prefectures in France | 0.00071948 |
| 15 | 14532 | Italy | 0.00068877 |
| 16 | 40888948 | Marseille | 0.00067966 |
| 17 | 17730 | Latin | 0.00066486 |
| 18 | 1570341 | Nantes Metropolis | 0.00064438 |
| 19 | 11188 | French Revolution | 0.00063782 |
| 20 | 26667 | Spain | 0.00059947 |

### 4.2. Choix et justification rigoureuse du seuil minimal de PPR (`results/ppr_threshold_diagnostics.csv`)

Sans filtrage préalable sur $\text{PPR}(p)$, une page quasi-orpheline située à 2 ou 3 sauts de Nantes possède un $\text{PR}(p)$ proche du plancher $(1 - d)/N \approx 1{,}10 \times 10^{-8}$, ce qui fait exploser mécaniquement le quotient $\text{PPR}(p) / \text{PR}(p)$ par effet de dénominateur minuscule alors que sa probabilité de visite depuis Nantes est insignifiante.

Pour choisir ce seuil sans arbitraire, nous avons mesuré la couverture en nombre de pages et en masse de probabilité PPR sur une grille de seuils :

| Seuil candidat | Valeur `ppr_threshold` | Pages retenues | % du graphe | Masse PPR couverte | Ratio max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1/N (uniforme)` | `7.31e-08` | 876 404 | 6.404 % | 93.71 % | 14 064.49 |
| `5/N` | `3.65e-07` | 248 892 | 1.819 % | 83.88 % | 14 064.49 |
| **`10/N` (retenu)** | **`7.31e-07`** | **137 656** | **1.006 %** | **78.19 %** | **14 064.49** |
| `1e-5` | `1.00e-05` | 8 523 | 0.062 % | 50.55 % | 14 064.49 |
| `1e-4` | `1.00e-04` | 722 | 0.005 % | 34.11 % | 14 064.49 |

![Justification du seuil minimal PPR](results/figures/ppr_threshold_selection.png)

**Justification du seuil retenu (`10 / N ≈ 7.31 × 10⁻⁷`) :**
- Exiger $\text{PPR}(p) \ge 10/N$ impose qu'une page soit **au moins 10 fois plus probable depuis Nantes que dans une marche uniforme**.
- Ce seuil élimine **99 % du graphe** (tout le bruit de longue traîne à 3+ sauts) pour ne retenir que le **top 1,01 %** des pages (`137 656` pages), tout en conservant **78,2 % de la masse totale de probabilité PPR** (contre seulement 34 % à `1e-4` qui deviendrait trop restrictif).
- De plus, tout voisin sortant direct de l'article `Nantes` reçoit dès le premier saut au moins $d \cdot \text{PPR}(\text{Nantes}) / \deg(\text{Nantes}) \approx 2{,}21 \times 10^{-4} \gg 7{,}31 \times 10^{-7}$, ce qui garantit de ne jamais exclure un article directement lié à Nantes.

### 4.3. Top 20 du ratio `PPR(p) / PR(p)` (`results/top20_ratio_ppr_pr.csv`)

| Rang | `page_id` | Titre Wikipedia | `PPR(p)` | `PR(p)` | `PPR / PR` |
| ---: | ---: | :--- | ---: | ---: | ---: |
| **1** | **67453** | **Nantes** | **0.15220020** | **1.08e-05** | **14 064.49** |
| 2 | 2426951 | Brittany (region) | 0.00022115 | 2.67e-08 | 8 274.89 |
| 3 | 15757179 | Château des Ducs de Bretagne | 0.00022115 | 2.67e-08 | 8 274.89 |
| 4 | 34872912 | Ile de Nantes | 0.00022115 | 2.67e-08 | 8 274.89 |
| 5 | 18002187 | West France | 0.00022115 | 2.82e-08 | 7 850.63 |
| 6 | 3126238 | Passage Pommeraye | 0.00022347 | 2.86e-08 | 7 819.99 |
| 7 | 41532084 | Coupes de France | 0.00022115 | 2.85e-08 | 7 750.52 |
| 8 | 27729729 | Palais de la Bourse (Nantes) | 0.00023580 | 3.14e-08 | 7 512.24 |
| 9 | 54412906 | Cantons of Nantes | 0.00022166 | 2.96e-08 | 7 497.11 |
| 10 | 24309540 | Paul-Louis Rossi | 0.00022134 | 3.03e-08 | 7 316.94 |
| 11 | 42457253 | Fouace | 0.00022121 | 3.11e-08 | 7 117.57 |
| 12 | 32688942 | Île de Nantes | 0.00041090 | 6.12e-08 | 6 710.38 |
| 13 | 24437379 | Tour Bretagne | 0.00022787 | 3.57e-08 | 6 384.13 |
| 14 | 47475651 | Johanna Rolland | 0.00024023 | 3.86e-08 | 6 229.67 |
| 15 | 37841509 | Order of the Ladies of the Cord | 0.00022253 | 3.66e-08 | 6 074.86 |
| 16 | 11586986 | Estuaire (biennale) | 0.00022348 | 3.68e-08 | 6 069.94 |
| 17 | 3379422 | A Little Tour in France | 0.00022130 | 3.70e-08 | 5 985.19 |
| 18 | 45138510 | Timeline of Nantes | 0.00022143 | 3.86e-08 | 5 737.72 |
| 19 | 40827317 | École de design Nantes Atlantique | 0.00023195 | 4.42e-08 | 5 250.57 |
| 20 | 15810211 | Piriac-sur-Mer | 0.00022653 | 4.32e-08 | 5 241.52 |

![Top 15 PageRank classique vs Ratio PPR/PR Nantes](results/figures/top20_pr_and_ratio.png)

### 4.4. Commentaire comparatif : PPR brut vs `PPR(p) / PR(p)`
La comparaison entre les deux tableaux illustre parfaitement la propriété fondamentale du PageRank personnalisé :
- **Dans le PPR brut (4.1)** : après `Nantes` (`0,1522`, porté par la téléportation $1 - d = 0{,}15$), le surfeur qui s'éloigne à 2 ou 3 sauts tombe rapidement dans les grands attracteurs mondiaux et nationaux (`Paris` #4, `World War II` #5, `United States` #8, `Germany` #11, `United Kingdom` #12, `Italy` #15, `Spain` #20), mélangés aux structures administratives françaises (`Departments of France`, `Communes of France`, `Loire-Atlantique`, `Loire`, `Brittany`, `Pays de la Loire`, `Nantes Metropolis`). Ces hubs globaux apparaissent non pas parce qu'ils sont propres à Nantes, mais parce que **presque toutes les pages y mènent**.
- **Dans le ratio `PPR / PR` (4.3)** : diviser par $\text{PR}(p)$ mesure la **sur-représentation relative** d'une page depuis Nantes par rapport au reste de Wikipedia. Tous les hubs génériques (`United States`, `World War II`, `Paris`…) disparaissent immédiatement (leur ratio est proche de $1$). N'émergent alors **que des entités intrinsèquement nantaises** :
  - **Patrimoine & urbanisme nantais** : `Château des Ducs de Bretagne`, `Île de Nantes` (et sa variante orthographique sans accent), `Passage Pommeraye`, `Palais de la Bourse (Nantes)`, `Tour Bretagne`, `Cantons of Nantes`, `Timeline of Nantes`.
  - **Vie politique, culturelle, gastronomique et académique locale** : `Johanna Rolland` (maire de Nantes), `Paul-Louis Rossi` (poète né à Nantes), `Fouace` (spécialité boulangère nantaise), `Estuaire (biennale)` (parcours d'art contemporain Nantes–Saint-Nazaire), `École de design Nantes Atlantique`, `Order of the Ladies of the Cord` (ordre chevaleresque fondé par Anne de Bretagne), `Piriac-sur-Mer` (commune de Loire-Atlantique).
  - *Remarque mathématique* : on observe pour plusieurs voisins directs de `Nantes` un palier `PPR ≈ 0.00022115`, qui correspond exactement à l'apport direct du premier saut $d \cdot \text{PPR}(\text{Nantes}) / \deg(\text{Nantes}) = 0{,}85 \times 0{,}152200 / 585 \approx 2{,}2115 \times 10^{-4}$ !

---

## 5. Benchmarks : 2, 4 et 6 nœuds (Google Cloud Dataproc)

### Protocole & matériel (strictement identique par nœud)
- **Plateforme** : Google Cloud Dataproc `2.2-debian12` (Apache Spark 3.5, Python 3.11) + Google Cloud Storage (`gs://`, région `europe-west1`).
- **Matériel identique par nœud** : `n2-highmem-2` (2 vCPU, 16 Go RAM, disque `pd-balanced` 40 Go), respectant le quota GCP du compte étudiant (`16 vCPU` max, inférieur à la limite sujet de 32 vCPU) :
  - **2 workers** (+ 1 master) = 6 vCPU (4 vCPU exécuteurs, 2 exécuteurs YARN)
  - **4 workers** (+ 1 master) = 10 vCPU (8 vCPU exécuteurs, 4 exécuteurs YARN)
  - **6 workers** (+ 1 master) = 14 vCPU (12 vCPU exécuteurs, 6 exécuteurs YARN)
- **Configuration Spark fixe** : `spark.sql.shuffle.partitions = 96` (multiple commun de 4, 8 et 12 cœurs), `spark.sql.adaptive.enabled = false`, `spark.sql.autoBroadcastJoinThreshold = -1`, `spark.dynamicAllocation.enabled = false`, `spark.executor.instances = N`.

### Phase 0 — Stratégie anti-`.csv.gz` (exécutée 1 seule fois)
Un fichier `.csv.gz` est non découpable (*non-splittable*) et lu sur **un seul cœur** par Spark. Nous lisons donc `enwiki.wikilink_graph.2018-03-01.csv.gz` (2,28 GiB) **une seule fois** avec schéma explicite (`WIKILINK_RAW_SCHEMA`, sans `inferSchema=True`), éliminons doublons et auto-boucles, puis sauvegardons `edges.parquet` et `titles.parquet` en Parquet Snappy partitionné en 96 fichiers :
- **Temps de conversion unique `.csv.gz` → Parquet (2018)** : **`1 222,46 s`** (~20 min 22 s).
- Toutes les expériences suivantes lisent directement ce Parquet en parallèle sur tous les exécuteurs.

### Tableau des temps d'exécution (`results/benchmarks.csv`, 100 % dataset 2018)

| Workers (`n2-highmem-2`) | vCPU exécuteurs | Préparation graphe (`prep_graph_s`) | PR total (20 iter.) | PR moy. / iter. | Speedup PR | PPR total (20 iter.) | PPR moy. / iter. | Speedup PPR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2** | 4 | 300.83 s | 1 842.43 s | 92.12 s | **1.00×** | 1 831.52 s | 91.58 s | **1.00×** |
| **4** | 8 | 176.46 s (1.70×) | 969.24 s | 48.46 s | **1.90×** | 827.97 s | 41.40 s | **2.21×** |
| **6** | 12 | 146.26 s (2.06×) | 740.52 s | 37.03 s | **2.49×** | 644.22 s | 32.21 s | **2.84×** |

![Scalabilité et Speedup sur Google Cloud Dataproc (2, 4, 6 workers)](results/figures/scalability_benchmarks.png)

### Analyse de la scalabilité
1. **Excellente scalabilité des itérations grâce au co-partitionnement (1 seul `Exchange`)** :
   - En doublant les ressources de **2 → 4 workers** (×2 cœurs), le temps moyen par itération passe de `92,12 s` à `48,46 s` en PR (**speedup 1,90×**, soit **95 % d'efficacité parallèle**) et de `91,58 s` à `41,40 s` en PPR (**2,21×**, légèrement super-linéaire grâce au doublement de la RAM agrégée de 32 Go à 64 Go qui réduit fortement la pression mémoire / GC sur le cache de `links` et `localCheckpoint`).
   - En triplant les ressources de **2 → 6 workers** (×3 cœurs), le temps par itération tombe à `37,03 s` en PR (**speedup 2,49×**, **83 % d'efficacité**) et `32,21 s` en PPR (**speedup 2,84×**, **95 % d'efficacité**). L'inflexion légère entre 4 et 6 workers sur PR s'explique par la fraction incompressible du coût réseau de l'unique `Exchange` du `groupBy` (`all-to-all` entre 6 exécuteurs) et l'ordonnancement de 96 tâches par itération.
2. **Préparation graphe vs itérations** :
   - La préparation en mémoire (`load Parquet + calcul deg(u) + co-partitionnement K=96`) passe de `300,83 s` (2w) à `176,46 s` (4w, 1,70×) puis `146,26 s` (6w, 2,06×) : elle scale légèrement moins vite que les itérations car elle inclut la lecture réseau depuis GCS et les 2 shuffles initiaux de construction du cache.
3. **PPR légèrement plus rapide que PR sur 4 et 6 workers** (`41,4 s` vs `48,5 s` sur 4w ; `32,2 s` vs `37,0 s` sur 6w) :
   - D'une part, PPR s'exécute immédiatement après PR sur la même `SparkSession` (JVM JIT déjà compilée, blocs `links` et `base_nodes` déjà chauds en RAM).
   - D'autre part, lors des premières itérations de PPR, la masse est très concentrée autour de Nantes (`v` est creux : 1 seul sommet non nul), ce qui réduit le nombre de clés actives dans le `partial_sum` avant l'`Exchange`.
4. **Piège YARN rencontré et corrigé (`spark.executor.instances`)** :
   - Lors d'un premier essai avec `spark.dynamicAllocation.enabled=false` sans préciser `spark.executor.instances`, YARN plafonnait par défaut à **2 exécuteurs** quelle que soit la taille du cluster (donnant ~`1 830 s` sur 2, 4 et 6 workers). L'ajout explicite de `spark.executor.instances=${NUM_WORKERS}` (avec `9g` heap + `1536m` overhead pour coexister proprement avec l'ApplicationMaster YARN de 1 Go) a immédiatement rétabli le parallélisme réel sur les 4 et 6 workers.

---

## 6. Preuve du plan d'exécution (`.explain("formatted")`) & coupure de lignée

Le plan complet capturé sur Dataproc (`K = 96` partitions, itération 2) est fourni dans [`results/explain_iteration.txt`](results/explain_iteration.txt).

### Extrait du plan physique réel (Dataproc, `K = 96`, itération 2)
```text
== Physical Plan ==
* Project (50)                                    <-- r(p) = (1 - d + d*D)*v(p) + d*coalesce(incoming, 0)
+- * SortMergeJoin LeftOuter (49)                 <-- [0 Exchange] base_nodes ⋈_left contributions
   :- InMemoryTableScan (1)                       <-- `base_nodes` en cache RAM (HashPartitioning(page_id, 96))
   +- * Sort (48)                                 <-- Tri local par partition uniquement (0 réseau)
      +- * HashAggregate (47)                     <-- Agrégation finale sum(contrib) par destination
         +- Exchange (46)                         <-- *** L'UNIQUE EXCHANGE ACTIF (hashpartitioning(page_id, 96)) ***
            +- * HashAggregate (45)               <-- Combiner local partial_sum(contrib) avant réseau
               +- * Project (44)                  <-- contrib = rank / out_degree
                  +- * SortMergeJoin Inner (43)   <-- [0 Exchange, 0 Sort !] links ⋈ ranks
                     :- * Filter (39)
                     :  +- InMemoryTableScan (23) <-- `links` en cache RAM (HashPartitioning(page_id, 96))
                     +- * Project (42)
                        +- * Filter (41)
                           +- * Scan ExistingRDD (40) <-- `ranks` issu de localCheckpoint(eager=True)
```

Détail des opérateurs clés prouvant le co-partitionnement et la coupure de lignée :
```text
(40) Scan ExistingRDD [codegen id : 2]
Arguments: [page_id#49, v#228, is_dangling#66, rank#320],
           MapPartitionsRDD[83] at localCheckpoint ...,
           ExistingRDD, hashpartitioning(page_id#49, 96), [page_id#49 ASC NULLS FIRST]

(43) SortMergeJoin [codegen id : 3]   <-- Aucun Exchange ni Sort avant la jointure links ⋈ ranks !
Left keys [1]: [page_id#27]
Right keys [1]: [page_id#49]
Join type: Inner

(46) Exchange                         <-- Le SEUL shuffle de l'itération (regroupement par destination)
Arguments: hashpartitioning(page_id#469, 96), ENSURE_REQUIREMENTS
```

### Pourquoi cette architecture garantit 1 seul `Exchange` et une lignée bornée
1. **Co-partitionnement en amont (`K = 96`)** : `links` et `base_nodes` sont hash-partitionnés une seule fois sur `page_id` (`repartition(96, "page_id").persist(MEMORY_AND_DISK)`). *(Les sous-arbres sous `InMemoryRelation (2)` et `(24)` dans `explain` reflètent uniquement l'historique de création du cache et ne sont jamais ré-exécutés).*
2. **Coupure de lignée par `localCheckpoint(eager=True)`** : appelé à la fin de chaque itération (suivi de `prev_ranks.unpersist()`), il tronque le plan Catalyst en un unique `Scan ExistingRDD (40)` (évitant l'explosion exponentielle du plan sur 20 itérations) **tout en conservant** `hashpartitioning(page_id, 96)` et l'ordre local `[page_id ASC NULLS FIRST]`. Résultat : `(43) SortMergeJoin Inner` s'exécute sans **aucun `Exchange` ni `Sort`**.
3. **Neutralisation de l'AQE (`spark.sql.adaptive.enabled = false`) et du Broadcast (`-1`)** : empêche Spark de fusionner dynamiquement les partitions après `(46) Exchange` (`CoalesceShufflePartitions`), ce qui garantit que `(47) HashAggregate` sort toujours sur exactement `96` partitions alignées avec `base_nodes` pour `(49) SortMergeJoin LeftOuter` (**0 `Exchange`**).

---

## 7. Bonus — Évolution dans le temps : 2008 vs 2018

Nous avons relancé exactement le même pipeline (`prepare` en `344,21 s` puis `run` sur 6 workers : `73,06 s` prep, `11,34 s/iter` PR, `9,67 s/iter` PPR, `Exchanges = 1`, `sum(r_20) = 1.00000000`) sur l'instantané du **1er mars 2008** (`enwiki.wikilink_graph.2008-03-01.csv.gz`, résultats complets dans [`results/top20_pr_2008.csv`](results/top20_pr_2008.csv), [`results/top20_ppr_nantes_2008.csv`](results/top20_ppr_nantes_2008.csv) et [`results/top20_ratio_ppr_pr_2008.csv`](results/top20_ratio_ppr_pr_2008.csv)).

### 7.1. Comparaison structurelle (10 ans d'évolution)

| Critère | Instantané 2008 | Instantané 2018 | Évolution (×) |
| :--- | ---: | ---: | ---: |
| Nombre de pages ($N$) | 3 676 055 | 13 685 336 | **×3.72** |
| Nombre de liens propres ($M$) | 50 229 695 | 163 362 641 | **×3.25** |
| *Dangling nodes* ($\deg = 0$) | 205 415 (5.59 %) | 16 438 (0.12 %) | **÷12.5** |
| Seuil PPR retenu ($10/N$) | `2.72e-06` | `7.31e-07` | — |
| Temps PR / iter. (6 workers) | `11.34 s` | `37.03 s` | ×3.27 *(linéaire en $M$)* |

### 7.2. Le centre de Wikipedia a-t-il changé en 10 ans ? (Top 10 PR)

| Rang | Top PR **2008** | `PR 2008` | Top PR **2018** | `PR 2018` |
| ---: | :--- | ---: | :--- | ---: |
| 1 | **United States** | 0.003519 | **United States** | 0.001415 |
| 2 | United Kingdom | 0.001421 | World War II | 0.000655 |
| 3 | **2007** | 0.001301 | United Kingdom | 0.000619 |
| 4 | Germany | 0.001204 | Germany | 0.000558 |
| 5 | **2006** | 0.001190 | The New York Times | 0.000527 |
| 6 | England | 0.001166 | Association football | 0.000526 |
| 7 | Race and ethnicity in the US Census | 0.001107 | List of sovereign states | 0.000524 |
| 8 | Canada | 0.001079 | Race and ethnicity in the US Census | 0.000500 |
| 9 | **2005** | 0.000996 | India | 0.000492 |
| 10 | World War II | 0.000910 | Canada | 0.000469 |

![Évolution du centre de Wikipedia entre 2008 et 2018](results/figures/evolution_2008_vs_2018.png)

- **Ce qui ne change pas** : `United States` reste solidement le centre de gravité de Wikipedia anglophone (ainsi que `United Kingdom`, `Germany`, `Canada`, `World War II`, `Race and ethnicity in the United States Census`).
- **Le changement majeur (disparition totale des années !)** : en 2008, **6 pages d'années** (`2007`, `2006`, `2005`, `2004`, `2003`, `2001`) figuraient dans le Top 20 mondial (et même dans le Top 20 PPR de Nantes !). Elles ont **complètement disparu** en 2018 : à l'époque, le manuel de style Wikipedia (*MOS:DATE*) recommandait de lier systématiquement chaque date/année dans les articles, pratique dépréciée et nettoyée massivement par bots à partir de fin 2008. En 2018, ces artefacts syntaxiques laissent place aux grands hubs thématiques et éditoriaux (`World War II` #10 → #2, `The New York Times` #5, `Association football` #6, `List of sovereign states` #7, `Animal` #12, `China` #14).

### 7.3. Le voisinage spécifique de Nantes a-t-il changé ? (Top 10 ratio `PPR / PR`)

| Rang | Top `PPR / PR` **2008** | Ratio 2008 | Top `PPR / PR` **2018** | Ratio 2018 |
| ---: | :--- | ---: | :--- | ---: |
| 1 | **Nantes** | 17 160 | **Nantes** | 14 064 |
| 2 | Alain Barbe-Torte | 8 992 | Brittany (region) | 8 275 |
| 3 | Castle of the Dukes of Brittany | 8 992 | Château des Ducs de Bretagne | 8 275 |
| 4 | Passage Pommeraye | 8 992 | Ile de Nantes | 8 275 |
| 5 | Nantes cathedral | 8 992 | West France | 7 851 |
| 6 | Théâtre Graslin | 8 861 | Passage Pommeraye | 7 820 |
| 7 | Université de Nantes | 8 756 | Coupes de France | 7 751 |
| 8 | Chronicle of Nantes | 8 755 | Palais de la Bourse (Nantes) | 7 512 |
| 9 | Notre-Dame-des-Landes | 7 974 | Cantons of Nantes | 7 497 |
| 10 | Machines of the Isle of Nantes | 7 780 | Paul-Louis Rossi | 7 317 |

- **Continuité patrimoniale** : le `Château des Ducs de Bretagne` (#3 en 2008 sous son titre anglais *Castle of the Dukes of Brittany*, #3 en 2018 sous son titre français) et le `Passage Pommeraye` (#4 en 2008, #6 en 2018) demeurent des marqueurs identitaires constants.
- **Reflet de l'actualité politique, urbaine et institutionnelle sur 10 ans** :
  - **Vie politique** : **`Jean-Marc Ayrault`** (#18 en 2008, alors maire de Nantes) laisse la place à **`Johanna Rolland`** (#14 en 2018, élue maire en 2014).
  - **Culture & urbanisme** : en 2008, l'article anglophone sur Nantes (plus court, moins de liens sortants) mettait fortement en avant `Machines of the Isle of Nantes` (#10, inaugurées en 2007), `Notre-Dame-des-Landes` (#9), `Université de Nantes` (#7), `École des mines de Nantes` (#15), `Théâtre Graslin` (#6), `Claire Bretécher` (#17) et `Tri Yann` (#19). En 2018, l'article s'est enrichi autour du réaménagement urbain (`Île de Nantes` #4 et #12, `Tour Bretagne` #13, `Estuaire (biennale)` #16, `École de design Nantes Atlantique` #19).

---

## 8. Limites méthodologiques & regard critique

1. **Biais résiduel du ratio pur `PPR(p) / PR(p)` sur les pages à faible degré entrant**
   - Même avec le seuil `10/N`, les rangs #2 à #4 du Top 20 ratio 2018 (`Brittany (region)`, `Château des Ducs de Bretagne`, `Ile de Nantes` sans accent — doublon orthographique de `Île de Nantes` #12) partagent exactement le même `PPR ≈ 2,21e-4` et le même `PR ≈ 2,67e-8`. Ce sont des pages dont l'article `Nantes` est pratiquement l'unique lien entrant, atteignant ainsi le plafond mathématique du ratio (~`8 275×`), tandis que des entités nantaises majeures mais plus citées ailleurs (`FC Nantes`, `Loire-Atlantique`, `Université de Nantes`) ont un `PR` plus fort qui abaisse leur ratio.
   - *Piste d'amélioration* : utiliser un dénominateur lissé $\frac{\text{PPR}(p)}{\text{PR}(p) + \varepsilon}$ ou une mesure d'information mutuelle / pondérée $\text{PPR}(p) \cdot \log\frac{\text{PPR}(p)}{\text{PR}(p)}$ pour équilibrer spécificité et notoriété locale.
2. **Variance des benchmarks cloud & effet mémoire**
   - Chaque taille de cluster (2, 4 et 6 workers) a été mesurée sur un seul run complet afin de préserver les crédits GCP (ce qui introduit une faible variance liée au réseau/ordonnancement cloud).
   - Le speedup légèrement super-linéaire observé sur PPR à 4 workers (`2,21×` pour `2×` vCPU) s'explique par le doublement simultané de la RAM de cache (`18 Go → 36 Go`), qui limite la pression GC/spill, ainsi que par l'exécution de PPR juste après PR sur une JVM déjà chaude.
3. **Nombre fixe d'itérations et biais linguistique**
   - Avec exactement 20 itérations ($d^{20} = 0{,}85^{20} \approx 0{,}039$), le classement du Top 20 est déjà stabilisé, mais les scores bruts n'ont pas encore atteint la convergence numérique à $10^{-6}$ (qui demanderait ~50–60 itérations).
   - Enfin, le dataset `enwiki` reflète la vision **anglophone** de Wikipedia et de Nantes (d'où la sur-représentation d'articles en anglais et de certaines traductions/variantes) ; un calcul similaire sur `frwiki` mettrait davantage en avant le tissu local francophone.

---

## 9. Références

- S. Brin, L. Page. *The Anatomy of a Large-Scale Hypertextual Web Search Engine*. Computer Networks and ISDN Systems 30(1-7), 1998.
- L. Page, S. Brin, R. Motwani, T. Winograd. *The PageRank Citation Ranking: Bringing Order to the Web*. Stanford InfoLab, 1999.
- T. H. Haveliwala. *Topic-Sensitive PageRank*. WWW 2002.
- D. F. Gleich. *PageRank Beyond the Web*. SIAM Review 57(3), 2015.
- M. Zaharia et al. *Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing*. NSDI 2012.
- M. Armbrust et al. *Spark SQL: Relational Data Processing in Spark*. SIGMOD 2015.
- C. Consonni, D. Laniado, A. Montresor. *WikiLinkGraphs: A Complete, Longitudinal and Multi-Language Dataset of the Wikipedia Link Networks*. ICWSM 2019 (`doi:10.5281/zenodo.2539424`).
