#!/bin/bash
# Download Super-NaturalInstructions and build the 279-task classification split.
# Run from the repository root.
set -euo pipefail
mkdir -p data/downloads data/eval
wget -O data/downloads/superni_data.zip https://github.com/allenai/natural-instructions/archive/refs/heads/master.zip
mkdir -p data/downloads/superni
unzip -q data/downloads/superni_data.zip -d data/downloads/superni
mv data/downloads/superni/natural-instructions-master/ data/eval/superni
rm -r data/downloads/superni data/downloads/superni_data.zip

# Extract classification tasks and edit their data
python scripts/extract_classification_tasks.py
