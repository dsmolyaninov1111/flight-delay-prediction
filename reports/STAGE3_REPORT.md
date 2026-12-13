# Этап 3: Инженерия признаков, Google TimesFM 3.0 и выбор модели

На базе 4-Fold Purged CV (`571 313` рейсов, тест утечек `Future-Perturbation`: `max_abs_diff = 0.0`) мы построили `154` каузальных признака (`D-1` лаги, `FracDiff`, `OOF TE`, вспомогательные регрессоры `Huber/q82`, zero-shot прогнозы **Google TimesFM 3.0 V3**), отобрали **Топ-75** по OOF Permutation Importance + Shadow-шуму и сравнили 5 классов моделей с подбором `Optuna`. Итоговой моделью выбран калиброванный по Платту разнородный ансамбль **`Ensemble_LOFO_PlattCalib`** (`PR-AUC = 0.3737`, `ROC-AUC = 0.6876`, `Brier = 0.1532` — прирост `+0.0642 PR-AUC` к линейному бейзлайну и `+0.0515` к базовому `LightGBM`), а лучшей одиночной моделью стал **`XGBoost_CUDA_Optuna_Tuned`** (`PR-AUC = 0.3723`).

![Сравнение 5 классов моделей и Optuna](../figures/stage3/06_model_classes_and_optuna_tuning.png)
![PR, ROC и калибровка на 571 313 OOF-рейсах](../figures/stage3/07_pr_roc_and_calibration_curves.png)
