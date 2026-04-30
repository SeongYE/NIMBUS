#!/bin/bash

echo "Extracting hsp..."
tar -xvf hsp.tar

echo "Extracting sat..."
tar -xvf sat.tar

echo "Extracting nwp_500..."
cat nwp_500_part*.tar | tar -xvf -

echo "Extracting nwp_850..."
cat nwp_850_part*.tar | tar -xvf -

echo "Done!"