#!/usr/bin/env bash
set -e
python -m pip install --upgrade pip
pip install -r requirements_vast.txt
python scripts/00_check_env.py
