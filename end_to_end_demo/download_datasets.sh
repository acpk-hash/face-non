#!/bin/bash
# Download face recognition datasets for end-to-end testing
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Downloading LFW ==="
mkdir -p "$DIR/lfw_dataset"
cd "$DIR/lfw_dataset"
if [ ! -d "lfw" ]; then
    wget -q --show-progress "http://vis-www.cs.umass.edu/lfw/lfw.tgz" -O lfw.tgz
    tar xzf lfw.tgz
    rm lfw.tgz
    echo "LFW: $(ls lfw | wc -l) persons"
else
    echo "LFW already exists: $(ls lfw | wc -l) persons"
fi

echo ""
echo "=== Downloading CFP ==="
mkdir -p "$DIR/datasets"
cd "$DIR/datasets"
if [ ! -d "cfp" ]; then
    wget -q --show-progress "http://www.cfpw.io/cfp-dataset.zip" -O cfp-dataset.zip
    unzip -q cfp-dataset.zip -d cfp
    rm cfp-dataset.zip
    echo "CFP: $(ls cfp/cfp-dataset/Data/Images | wc -l) persons"
else
    echo "CFP already exists"
fi

echo ""
echo "=== Done ==="
echo "LFW: $DIR/lfw_dataset/lfw/"
echo "CFP: $DIR/datasets/cfp/"
echo ""
echo "Run tests: python3 run_e2e_test.py --all-datasets"
