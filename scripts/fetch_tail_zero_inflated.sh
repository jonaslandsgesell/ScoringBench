#!/bin/bash
# Build the 6 zero-inflated tail datasets (tail/config.py DATASETS, indices 5 to 10) from their public sources:
# download the raw files, build them with data-foundry, export them to data/tail_zero_inflated/*.parquet.
#
#   bash scripts/fetch_tail_zero_inflated.sh [WORK_DIR]      # needs git, curl, uv
#
# WORK_DIR (default ./data-foundry-work) holds the data-foundry clone and the raw files (about 1 GB).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mkdir -p "${1:-data-foundry-work}" && cd "${1:-data-foundry-work}" && pwd)"
DF_COMMIT=12e4f5e   # TabArena/data-foundry main with the zero-inflated definitions
DF="$WORK/data-foundry"
WH="$DF/local-data-warehouse"
PY="$DF/.venv/bin/python"

if [ ! -d "$DF" ]; then git clone -q https://github.com/TabArena/data-foundry.git "$DF"; fi
git -C "$DF" checkout -q "$DF_COMMIT"
(cd "$DF" && uv sync -q -p 3.12 --extra build && uv pip install -q -p .venv pyreadr)

get() { [ -s "$1" ] || curl -fsSL --retry 3 -o "$1" "$2"; }
rda2csv() { "$PY" -c "import pyreadr,sys; pyreadr.read_r(sys.argv[1])[sys.argv[2]].to_csv(sys.argv[3], index=False)" "$1" "$2" "$3"; }

noaa_storm_events_damage() {
  for f in d2007_c20260323 d2008_c20260323 d2009_c20260323 d2010_c20260323 d2011_c20260323 d2012_c20261026 \
           d2013_c20260323 d2014_c20260323 d2015_c20260323 d2016_c20260323 d2017_c20260519 d2018_c20260323 \
           d2019_c20260323 d2020_c20260323 d2021_c20260323 d2022_c20260625 d2023_c20260323 d2024_c20260728 \
           d2025_c20260819; do
    get "StormEvents_details-ftp_v1.0_$f.csv.gz" \
        "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/StormEvents_details-ftp_v1.0_$f.csv.gz"
  done
}
frempl_french_motor_personal_line() {
  mkdir -p rda
  for i in 5 6 7 8 9; do
    get "rda/freMPL$i.rda" "https://raw.githubusercontent.com/dutangc/CASdatasets/3f5c00cf7312e0a002c220668ccb73ac5b577dd0/data/freMPL$i.rda"
    rda2csv "rda/freMPL$i.rda" "freMPL$i" "freMPL$i.csv"
  done
}
pricing_game_2017_french_mtpl() {
  mkdir -p rda
  for f in pg17trainpol pg17trainclaim; do
    get "rda/$f.rda" "https://raw.githubusercontent.com/dutangc/CASdatasets/227fb56b8734bdb7c0327a41180e01d2ddaeaf26/data/$f.rda"
    rda2csv "rda/$f.rda" "$f" "$f.csv"
  done
}
pricing_game_2016_french_fleet() {
  for f in train_contrats train_sinistres; do
    get "$f.csv" "http://freakonometrics.free.fr/pricinggame/$f.csv" ||
      get "$f.csv" "http://web.archive.org/web/20250912080148id_/http://freakonometrics.free.fr/pricinggame/$f.csv"
  done
}
australian_vehicle_insurance_2004_2005() {
  get insuranceData_1.0.tar.gz https://cran.r-project.org/src/contrib/insuranceData_1.0.tar.gz
  tar xzf insuranceData_1.0.tar.gz insuranceData/data/dataCar.rda
  rda2csv insuranceData/data/dataCar.rda dataCar dataCar.csv
  rm -r insuranceData insuranceData_1.0.tar.gz
}

bemtpl97() {
  get "P&Cdata.txt" "https://raw.githubusercontent.com/katrienantonio/PE-pricing-analytics/0b279c433de7c8ef46ebf0a33cd70ebd76d2af9e/data/P%26Cdata.txt"
}

NAMES=(noaa_storm_events_damage frempl_french_motor_personal_line pricing_game_2017_french_mtpl
       pricing_game_2016_french_fleet australian_vehicle_insurance_2004_2005 bemtpl97)
for n in "${NAMES[@]}"; do
  echo "== $n"
  mkdir -p "$WH/$n"
  (cd "$WH/$n" && "$n")
  (cd "$DF" && .venv/bin/data-foundry dataset build --root datasets/_dev/tabarena-v0pt2 "$n" > "$WORK/build_$n.log")
done

"$PY" "$REPO/scripts/export_data_foundry_tail.py" --warehouse "$WH" --out "$REPO/data/tail_zero_inflated" "${NAMES[@]}"
