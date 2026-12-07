#!/usr/bin/env bash
# Download and verify the raw datasets into data/raw/ (the folder every loader reads; see configs/datasets/).
#
#   bash scripts/download_data.sh                 # all five datasets
#   bash scripts/download_data.sh bitcoinotc      # one or more of: bitcoinotc bitcoinalpha uc_irv_mess autonomous_syst sbm50
#
# The raw files are not redistributed in this repository. Bitcoin-OTC, Bitcoin-Alpha and AS-733 come from
# SNAP, UCI-Message from KONECT. SBM50 was distributed inside the IBM/EvolveGCN repository (Apache-2.0),
# which is no longer reachable on GitHub. The byte-identical archive is fetched from this repository's v1.0.0
# release, falling back to the Software Heritage archive of IBM/EvolveGCN; a local copy can be given with
#   SBM_ARCHIVE=/path/to/sbm_50t_1000n_adj.csv.tar.gz bash scripts/download_data.sh sbm50
# Every final file is checked against the SHA-256 of the exact file used for the reported experiments.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
mkdir -p "$RAW"

SBM_RELEASE_URL=https://github.com/MadeehaKanwal/adaptive-temporal-graph-compression/releases/download/v1.0.0/sbm_50t_1000n_adj.csv.tar.gz
SBM_SWH_URL=https://archive.softwareheritage.org/api/1/content/sha256:19953ff707b36dbfae1290baf63f071748363373816cad89294af04fe8a91403/raw/

declare -A SHA=(
  [soc-sign-bitcoinotc.csv]=76bd9d8f1d3ff9a1813d9fc8e6902a0ee4d0a2f8c1003842dbc9ec79149ab60c
  [soc-sign-bitcoinalpha.csv]=1b2a970f327d0ceba0c57bd5919670257cbe4cc0704e2ddac09abc4b08e2ca4d
  [opsahl-ucsocial.tar.bz2]=799d490bec42febad6633751f69333f53aa9fd91ee7023a60936b7530add65c9
  [as-733.tar.gz]=2afc026fef6fe7c55a330660847744c07414ac5763cec26a2230586862123cde
  [sbm_50t_1000n_adj.csv.tar.gz]=19953ff707b36dbfae1290baf63f071748363373816cad89294af04fe8a91403
  [sbm_50t_1000n_adj.csv]=bfae7d9d89400b42c2ef513eaeef56dbbcfae2745c59f40fb3746f9cf98c8c45
)

verify() {  # verify <file>
  local got; got=$(sha256sum "$RAW/$1" | cut -d' ' -f1)
  if [[ "$got" != "${SHA[$1]}" ]]; then
    echo "CHECKSUM MISMATCH for $RAW/$1"; echo "  expected ${SHA[$1]}"; echo "  got      $got"; return 1
  fi
  echo "ok  $RAW/$1"
}

fetch() {  # fetch <url> <file>
  if [[ -f "$RAW/$2" ]]; then echo "have $RAW/$2"; else curl -fL --retry 3 -o "$RAW/$2.part" "$1" && mv "$RAW/$2.part" "$RAW/$2"; fi
}

get_bitcoin() {  # get_bitcoin otc|alpha
  local f="soc-sign-bitcoin$1.csv"
  if [[ ! -f "$RAW/$f" ]]; then
    fetch "https://snap.stanford.edu/data/$f.gz" "$f.gz"
    gunzip -c "$RAW/$f.gz" > "$RAW/$f"
  fi
  verify "$f"
}

do_one() {
  case "$1" in
    bitcoinotc)      get_bitcoin otc ;;
    bitcoinalpha)    get_bitcoin alpha ;;
    uc_irv_mess)     fetch "http://konect.cc/files/download.tsv.opsahl-ucsocial.tar.bz2" opsahl-ucsocial.tar.bz2
                     verify opsahl-ucsocial.tar.bz2 ;;
    autonomous_syst) fetch "https://snap.stanford.edu/data/as-733.tar.gz" as-733.tar.gz
                     verify as-733.tar.gz ;;
    sbm50)
      if [[ ! -f "$RAW/sbm_50t_1000n_adj.csv" ]]; then
        if [[ -n "${SBM_ARCHIVE:-}" ]]; then cp "$SBM_ARCHIVE" "$RAW/sbm_50t_1000n_adj.csv.tar.gz"; fi
        for url in "$SBM_RELEASE_URL" "$SBM_SWH_URL"; do
          [[ -f "$RAW/sbm_50t_1000n_adj.csv.tar.gz" ]] && break
          fetch "$url" sbm_50t_1000n_adj.csv.tar.gz || echo "SBM50: $url unavailable, trying next source"
        done
        if [[ ! -f "$RAW/sbm_50t_1000n_adj.csv.tar.gz" ]]; then
          echo "SBM50: no source reachable; place sbm_50t_1000n_adj.csv.tar.gz in $RAW/ or set SBM_ARCHIVE (see data/README.md)"; return 1
        fi
        verify sbm_50t_1000n_adj.csv.tar.gz
        tar -xzf "$RAW/sbm_50t_1000n_adj.csv.tar.gz" -C "$RAW"
      fi
      verify sbm_50t_1000n_adj.csv ;;
    *) echo "unknown dataset $1"; return 1 ;;
  esac
}

DATASETS=("$@")
[[ ${#DATASETS[@]} -eq 0 ]] && DATASETS=(bitcoinotc bitcoinalpha uc_irv_mess autonomous_syst sbm50)
status=0
for d in "${DATASETS[@]}"; do do_one "$d" || status=1; done
exit $status
