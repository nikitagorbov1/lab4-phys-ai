# Physical AI — Практика 4: мультимодальная BC-политика

Исследование проприоцепции в задаче **PandaPickCube**: манипулятор Franka Panda в MuJoCo захватывает куб и переносит его к цели. К визуальному входу добавлены положения и скорости суставов; доработаны среда, сбор демонстраций, архитектура модели, обучение и инференс.

## Результаты

Все четыре модели обучены на одной подвыборке из 1 000 эпизодов (30 эпох, batch size 64, LR 0.0001, seed 42) и проверены на 50 одинаковых стартовых конфигурациях (seed 999).

| Модель | Наблюдение | Best Eval Loss | Успехи | SR |
|---|---|---:|---:|---:|
| `bc_image` | RGB | 0.050620 | 17/50 | 34% |
| `bc_proprio` | Проприоцепция + MLP | 0.047893 | 0/50 | 0% |
| `bc_both_identity` | RGB + проприоцепция напрямую | 0.036451 | 34/50 | 68% |
| **`bc_both_mlp`** | **RGB + проприоцепция через MLP** | **0.034896** | **42/50** | **84%** |

![Сравнение успешности моделей](screenshots/lesson6_01_success_rate.png)

Добавление проприоцепции через MLP повысило SR на 50 процентных пунктов относительно image-only. Прямая конкатенация дала 68%, а проприоцепция без камеры не обеспечила ни одного успеха. Низкая ошибка предсказания действий сама по себе не гарантирует выполнение задачи.

Прежний image-only чекпоинт из практики 3 показал 43/50 (86%); он приведён справочно, поскольку использовал другие объём данных и число эпох.

## Графики обучения

![Eval Loss](screenshots/lesson5_02_eval_loss.png)

[Train Loss](screenshots/lesson5_01_train_loss.png) · [Причины неудач](screenshots/lesson6_02_failure_reasons.png) · [Все результаты (CSV)](results/final_comparison.csv)

## Отчёты по урокам

| Этап | Отчёт |
|---|---|
| Урок 2. Исходный baseline | [lesson2_baseline.md](reports/lesson2_baseline.md) |
| Урок 3. Проприоцепция в среде | [lesson3_env_proprio.md](reports/lesson3_env_proprio.md) |
| Урок 4. Сбор мультимодального датасета | [lesson4_dataset.md](reports/lesson4_dataset.md) |
| Урок 5. Обучение моделей | [lesson5_training.md](reports/lesson5_training.md) |
| Урок 6. Rollout-оценка | [lesson6_rollout.md](reports/lesson6_rollout.md) |
| Урок 7. Ablation и выводы | [lesson7_ablation.md](reports/lesson7_ablation.md) |
| Особенности Google Colab | [colab_limits.md](reports/colab_limits.md) |

[Полный отчёт по практике](reports/practice4_report.md).

## Структура репозитория

- `code/` — исходники, изменённые в ходе практики; вспомогательные модули и MuJoCo-ресурсы.
- `reports/` — отчёты по урокам и описание ограничений.
- `screenshots/` — фактические графики обучения и оценки, построенные по сохранённым метрикам (не снимки интерфейса TensorBoard).
- `results/` — журналы инференса, CSV-таблицы, журнал pytest и демонстрационные видео.
- `tests/` — 25 автоматических тестов.
- `checkpoints/` — предоставленный опорный RL-эксперт.
- `environment/`, `scripts/` — вспомогательные материалы стартового проекта.
- `train_1k_episodes.json` — индексы использованных обучающих эпизодов.

## Запуск

Эксперимент выполнен в Google Colab на **Tesla T4**, PyTorch 2.10.0+cu128, MuJoCo 3.11.0, LeRobot 0.4.4. Команды выполняются из корня репозитория.

```bash
pip install -r requirements.txt
pytest -q
```

При запуске без дисплея в Linux требуется настроенный backend OpenGL/EGL (`MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`). Для Windows рекомендован WSL2 либо Colab; настройки EGL зависят от окружения.

- [Сбор данных и подготовка выборки](reports/lesson4_dataset.md#воспроизведение)
- [Команды обучения четырёх моделей](reports/lesson5_training.md#воспроизведение)
- [Инференс и запись видео](reports/lesson6_rollout.md#воспроизведение)

Полный датасет (10 000 эпизодов, 458 102 кадра), eval-датасет и веса обученных BC-моделей оставлены на Google Drive автора. Они не входят в архив GitHub. Для повторения исходных численных результатов нужны именно сохранённые артефакты; повторный сбор создаёт другую выборку.

## Демонстрация

| Модель | Эпизод 3 | Эпизод 25 |
|---|---|---|
| Image | [успех](results/videos/bc_image_ep03_success.mp4) | [неудача](results/videos/bc_image_ep25_fail.mp4) |
| Proprio | [неудача](results/videos/bc_proprio_ep03_fail.mp4) | [неудача](results/videos/bc_proprio_ep25_fail.mp4) |
| Both MLP | [успех](results/videos/bc_both_mlp_ep03_success.mp4) | [неудача](results/videos/bc_both_mlp_ep25_fail.mp4) |
| Both Identity | [успех](results/videos/bc_both_identity_ep03_success.mp4) | [неудача](results/videos/bc_both_identity_ep25_fail.mp4) |

## Проверки и ограничения

В Colab для исходного кода пройдено **25 из 25 тестов** — [журнал pytest](results/pytest_results.txt). В финальной упаковке изменена только организация файлов и пути импорта вспомогательных скриптов; обучения и симуляции заново не проводилось.

Из-за лимитов Colab использованы 1 000 эпизодов вместо 10 000 и 30 эпох вместо 100. Для всех четырёх моделей условия одинаковы. Эксперимент проведён с одним seed обучения, а не на реальном роботе. Подробности — в [отчёте об ограничениях](reports/colab_limits.md).

Основа проекта — стартовые материалы курса Physical AI Яндекс Практикума (Practice 4).
