#!/bin/bash

# Обновляем код из репозитория
git pull

# Запускаем приложение
python3 scripts/load_data_from_s3.py
python3 scripts/prepare_data.py
python3 scripts/train_model.py
python3 scripts/batch_prediction.py
