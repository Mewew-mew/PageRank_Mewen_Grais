#!/usr/bin/env bash
# =============================================================================
# Soumission d'un job PySpark sur Google Cloud Dataproc (`prepare`, `sample`, `run`).
#
# Empaquette automatiquement `src/` en `src.zip` (`--py-files`) et règle la mémoire
# et le partitionnement identiquement sur les clusters 2, 4 et 6 workers `n2-standard-4`.
#
# Usage :
#   ./scripts/submit_job.sh <CLUSTER_NAME> <REGION> <STAGE: prepare|sample|run> <ARGS_MAIN...>
#
# Exemples :
#   # 1. Conversion .csv.gz -> Parquet (à faire 1 seule fois !)
#   ./scripts/submit_job.sh pagerank-cluster-4w europe-west1 prepare \
#       --raw-input gs://BUCKET/raw/enwiki.wikilink_graph.2018-03-01.csv.gz \
#       --prepared-dir gs://BUCKET/prepared/2018_full --num-partitions 96
#
#   # 2. Création du sous-graphe induit 10 % centré sur Nantes
#   ./scripts/submit_job.sh pagerank-cluster-4w europe-west1 sample \
#       --prepared-dir gs://BUCKET/prepared/2018_full \
#       --sample-dir gs://BUCKET/prepared/2018_sample10 --num-partitions 96
#
#   # 3. Exécution PR + PPR + benchmarks + plan explain()
#   ./scripts/submit_job.sh pagerank-cluster-4w europe-west1 run \
#       --prepared-dir gs://BUCKET/prepared/2018_full \
#       --results-dir gs://BUCKET/results/full_2018_4w \
#       --cluster-nodes 4 --num-partitions 96 --dataset-label full_2018
# =============================================================================

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <CLUSTER_NAME> <REGION> <STAGE: prepare|sample|run> [ARGS...]" >&2
  exit 1
fi

CLUSTER_NAME="$1"
REGION="$2"
STAGE="$3"
shift 3

# Résolution de la racine du dépôt (indépendante du dossier courant)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Empaquetage propre du package `src/` pour distribution aux exécuteurs Dataproc
ZIP_PATH="/tmp/pagerank_src.zip"
rm -f "${ZIP_PATH}"
(cd "${REPO_ROOT}" && zip -rq "${ZIP_PATH}" src -x "*/__pycache__/*" "*.pyc")

# Déduction automatique du nombre d'exécuteurs depuis le suffixe du cluster (ex. -4w -> 4)
# Obligatoire quand `spark.dynamicAllocation.enabled=false`, sinon YARN plafonne à 2 exécuteurs !
if [[ "${CLUSTER_NAME}" =~ -([0-9]+)w$ ]]; then
  NUM_EXECUTORS="${BASH_REMATCH[1]}"
else
  echo "Erreur : impossible de déduire NUM_EXECUTORS depuis '${CLUSTER_NAME}' (attendu: *-2w, *-4w, *-6w)." >&2
  exit 1
fi

# Propriétés Spark calibrées pour n2-highmem-2 (2 vCPU / 16 Go RAM par worker) :
# - 1 exécuteur par worker (`spark.executor.instances=${NUM_EXECUTORS}`, 2 cœurs)
# - 9g heap + 1536m overhead = 10.5 Go (laisse la place à l'ApplicationMaster YARN ~1 Go
#   sur le worker qui l'héberge afin que les N exécuteurs démarrent tous à 100 % !)
# - K = 96 partitions fixes (multiple commun de 4, 8 et 12 cœurs sur 2/4/6 workers)
# - AQE = false et autoBroadcastJoinThreshold = -1 (garantie 1 seul Exchange)
SPARK_PROPS=(
  "spark.executor.instances=${NUM_EXECUTORS}"
  "spark.executor.cores=2"
  "spark.executor.memory=9g"
  "spark.executor.memoryOverhead=1536m"
  "spark.driver.memory=8g"
  "spark.sql.shuffle.partitions=96"
  "spark.sql.adaptive.enabled=false"
  "spark.sql.autoBroadcastJoinThreshold=-1"
  "spark.serializer=org.apache.spark.serializer.KryoSerializer"
  "spark.dynamicAllocation.enabled=false"
)
PROPS_CSV="$(IFS=,; echo "${SPARK_PROPS[*]}")"

echo ">>> Soumission du stage '${STAGE}' sur ${CLUSTER_NAME} (${REGION}) avec ${NUM_EXECUTORS} exécuteurs..."
gcloud dataproc jobs submit pyspark "${REPO_ROOT}/src/main.py" \
  --cluster="${CLUSTER_NAME}" \
  --region="${REGION}" \
  --py-files="${ZIP_PATH}" \
  --properties="${PROPS_CSV}" \
  -- "${STAGE}" "$@"
