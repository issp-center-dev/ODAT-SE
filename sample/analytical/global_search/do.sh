#!/bin/sh

rm -rf output

python3 ../../../src/odatse_main.py input.toml
# mpiexec -np 4 python3 ../../../src/odatse_main.py input.toml

python3 ../minsearch/plot.py --xcol=1 --ycol=2 --format="o" --output=output/res.pdf output/0/LocalMinimaData.txt
