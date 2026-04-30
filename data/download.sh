#!/bin/bash

BASE_URL="https://zenodo.org/records/19879186/files"

echo "Downloading NIMBUS dataset..."

wget -c $BASE_URL/hsp.tar
wget -c $BASE_URL/sat.tar

wget -c $BASE_URL/nwp_500_part1.tar
wget -c $BASE_URL/nwp_500_part2.tar

wget -c $BASE_URL/nwp_850_part1.tar
wget -c $BASE_URL/nwp_850_part2.tar

echo "Download complete!"