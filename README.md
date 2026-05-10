# SMART Disk Failure Prediction

Бинарная классификация отказов жёстких дисков по SMART-атрибутам с помощью XGBoost.

## Структура

```
data/          — исходные данные (не в git)
src/           — скрипты обучения, тестирования и экспорта данных
runs/          — результаты экспериментов (модели, метрики, графики)
```

## Запуск

```bash
python src/train.py
python src/test.py
```

## Результаты (v1_no_smart9)

- AUC: 0.755
- Recall: ~0.80
- Threshold: ~0.35
- Исключён: SMART 9 (hours_on)
