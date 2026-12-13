# Прогнозирование задержек авиарейсов США (`ARR_DELAY >= 15` мин)

Проект по прогнозированию существенных задержек прилёта авиарейсов США до вылета (горизонт `D-1`, датасет `flights_sample_3m.csv`, 2019–2023 гг., `2 913 802` выполненных рейсов). Валидация построена на **4-Fold Purged Rolling CV** с 14-дневным `embargo gap` (`571 313` рейсов) и полностью изолированном **Holdout Test** (`2023-06-15 .. 2023-08-31`, `150 369` рейсов).

## Итоговые результаты

| Модель | CV PR-AUC | CV ROC-AUC | Holdout PR-AUC | Holdout ROC-AUC | Holdout LogLoss | Holdout Brier | Holdout F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_LogReg_Raw` (бейзлайн, 8 фич) | 0.3095 | 0.6296 | 0.4097 | 0.6686 | 0.5513 | 0.1842 | 0.4668 |
| `B1_LGBM_Raw` (бейзлайн, 8 фич) | 0.3222 | 0.6449 | 0.4367 | 0.6925 | 0.5378 | 0.1788 | 0.4841 |
| `TFM3_V3_Standalone` (TimesFM 3.0) | 0.3440 | 0.6598 | 0.4438 | 0.6934 | 0.5313 | 0.1763 | 0.4729 |
| `LogReg_L2_Selected` (75 фич) | 0.3674 | 0.6832 | 0.4626 | 0.7069 | 0.5231 | 0.1730 | 0.4937 |
| `LightGBM_Optuna_Tuned` | 0.3704 | 0.6860 | 0.4645 | 0.7092 | 0.5209 | 0.1722 | **0.4965** |
| `CatBoost_Optuna_Tuned` | 0.3714 | 0.6863 | 0.4655 | 0.7093 | 0.5213 | 0.1724 | 0.4952 |
| `XGBoost_Optuna_Tuned` (лучшая одиночная) | 0.3723 | 0.6869 | 0.4661 | 0.7099 | 0.5205 | 0.1721 | 0.4957 |
| **`Ensemble_LOFO_PlattCalib` (итоговая)** | **0.3737** | **0.6876** | **0.4686** | **0.7115** | **0.5193** | **0.1716** | **0.4951** |

- Прирост итогового ансамбля на Holdout относительно бейзлайнов: **`+0.0589` PR-AUC / `+0.0429` ROC-AUC** к `B0_LogReg_Raw` и **`+0.0319` PR-AUC / `+0.0190` ROC-AUC** к `B1_LGBM_Raw`.
- Летом 2023 доля задержек выросла до **`26.18%`** (против `22.99%` летом 2022 и `18.3%` по train), но ансамбль сохранил ранжирование всех моделей без переобучения.

## Структура репозитория

```text
├── notebooks/
│   ├── 01_EDA.ipynb                     # EDA, утечки, сезонность, схема валидации
│   ├── 02_Stage3_Models.ipynb           # Эксперименты Этапа 3, TimesFM 3.0 и выбор модели
│   └── 03_Stage4_Interpretation.ipynb   # Этап 4: SHAP, LIME, сопоставление моделей, ошибки, срезы и дрифт
├── reports/
│   ├── EDA_REPORT.md                    # Краткий отчёт по EDA
│   ├── STAGE3_REPORT.md                 # Краткий отчёт по Этапу 3
│   └── STAGE4_REPORT.md                 # Итоговый отчёт по Этапу 4 и сводный вывод по проекту
├── src/
│   ├── prepare_data.py                  # Подготовка parquet из сырого CSV
│   ├── stage3/                          # Эксперименты Этапа 3 (exp01–exp04)
│   ├── stage4/                          # Анализ Этапа 4 (SHAP, LIME, ошибки, срезы, PSI/KS дрифт)
│   │   └── run_stage4_analysis.py       # Расчёт метрик и генерация 6 графиков в figures/stage4/
│   └── train_final_and_holdout.py       # Финальное обучение (<= 2023-05-31) и оценка на Holdout
├── models/                              # Обученные финальные модели + пакет Holdout для интерпретации
│   ├── xgb_final.ubj                    # Основная нелинейная модель (SHAP / LIME)
│   ├── logreg_final.joblib              # Линейная модель (сопоставление объяснений)
│   ├── lgbm_default_final.txt           # LightGBM Default
│   ├── lgbm_optuna_final.txt            # LightGBM Optuna
│   ├── cb_final.cbm                     # CatBoost Optuna
│   ├── resnet_final.pt                  # PyTorch PeriodicEntityResNet
│   ├── ensemble_meta.joblib             # Мета-ансамбль + Platt-калибратор
│   ├── holdout_eval_bundle.parquet      # 150 369 рейсов Holdout: метаданные + 75 фичей + прогнозы
│   ├── train_background_sample.parquet  # 5 000 строк train (фон для LIME и дрифта PSI/KS)
│   └── feature_metadata.json            # Список 75 признаков, категории, медианы, пороги
├── artifacts/                           # Логи экспериментов, Optuna, TimesFM 3.0, Holdout и Stage 4 JSON
├── figures/                             # Графики (eda/, stage3/, stage4/)
└── presentation/
    └── Flight_Delay_Prediction_Defense.pdf  # Итоговая презентация к защите (13 слайдов)
```

## Этап 4: Интерпретация, анализ ошибок и дрифт
- **Презентация к защите:** [`presentation/Flight_Delay_Prediction_Defense.pdf`](presentation/Flight_Delay_Prediction_Defense.pdf)
- **Ноутбук с визуализациями и пояснениями:** [`notebooks/03_Stage4_Interpretation.ipynb`](notebooks/03_Stage4_Interpretation.ipynb)
- **Скрипт воспроизведения:** [`src/stage4/run_stage4_analysis.py`](src/stage4/run_stage4_analysis.py) → сохраняет [`artifacts/stage4_interpretation_results.json`](artifacts/stage4_interpretation_results.json) и 6 графиков в `figures/stage4/`
- **Итоговый отчёт и сводный вывод по проекту:** [`reports/STAGE4_REPORT.md`](reports/STAGE4_REPORT.md)
- **Ключевые результаты:**
  - Главные драйверы `XGBoost_Optuna_Tuned` по TreeSHAP (`20 000` рейсов Holdout): вспомогательные регрессоры `aux_delay_q82` и `aux_delay_huber` (**34.5%**), каузальные `D-1` лаги/отмены (**21.0%**), `OOF TE` (**10.3%**) и **Google TimesFM 3.0** (**10.0%**).
  - Сопоставление с `LogReg_L2_Selected` (`Spearman ρ = 0.494`, локальная косинусная близость `0.570`): выявлена ловушка мультиколлинеарности `us_roll7_dr` (#1 в LogReg с отрицательным SHAP vs #12 в XGBoost) и преимущество XGBoost/ансамбля на спорных рейсах (`|ΔP| >= 0.10`).
  - Локальные объяснения **SHAP + LIME** для 4 кейсов (`TP`, `TN`, `FP`, `FN`) согласованы по знаку на `11/12–12/12` признаков; анализ ошибок подтвердил лучшую калибровку `Ensemble_LOFO_PlattCalib` (**`ECE = 0.0134`** vs `0.0568` у `B0`) и рост `Recall` с `67.8%` на пограничных задержках (`15–29 мин`) до **`78.2%`** на сильных (`60–119 мин`).
  - Ансамбль превосходит бейзлайн **во всех 15 авиакомпаниях**, всех тирах аэропортов и всех месяцах Holdout и автоматически адаптирует уровень прогноза при снижении задержек в августе 2023 (`29.8% → 21.7%`).

## Воспроизведение
```bash
pip install -r requirements.txt
# Поместите flights_sample_3m.csv в data/
python src/prepare_data.py
python src/train_final_and_holdout.py
python src/stage4/run_stage4_analysis.py
```
