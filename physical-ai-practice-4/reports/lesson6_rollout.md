# Урок 6. Rollout-оценка

## Closed-loop инференс

В [inference.py](../code/inference.py) конфигурация BC восстанавливается из checkpoint: `obs_mode`, `proprio_encoder_type` и buffers нормализации. Изображение переводится из HWC uint8 в BCHW float32 [0,1], проприоцепция снимается из того же состояния симулятора. Действие предсказывается под `torch.no_grad()` и применяется к среде до успеха или тайм-аута.

Для каждой модели используется 50 эпизодов, seed=999, лимит 600 шагов. Загружены лучшие checkpoint по eval loss.

| Модель | Успехи | SR | Среднее шагов | Шагов при успехе |
|---|---:|---:|---:|---:|
| bc_image | 17/50 | 34% | 439.84 | 128.94 |
| bc_proprio | 0/50 | 0% | 600.00 | — |
| bc_both_mlp | 42/50 | 84% | 234.62 | 165.02 |
| bc_both_identity | 34/50 | 68% | 271.44 | 116.82 |

![Success Rate](../screenshots/lesson6_01_success_rate.png)

## Причины неудач

| Модель | Куб не поднят | Куб уронен | Цель не достигнута |
|---|---:|---:|---:|
| bc_image | 2 | 31 | 0 |
| bc_proprio | 42 | 8 | 0 |
| bc_both_mlp | 3 | 4 | 1 |
| bc_both_identity | 1 | 14 | 1 |

![Причины неудач](../screenshots/lesson6_02_failure_reasons.png)

![Среднее число шагов](../screenshots/lesson6_03_mean_steps.png)

## Журналы

- [bc_image](../results/rollout_bc_image.txt)
- [bc_proprio](../results/rollout_bc_proprio.txt)
- [bc_both_mlp](../results/rollout_bc_both_mlp.txt)
- [bc_both_identity](../results/rollout_bc_both_identity.txt)
- [Прежний baseline (справочно)](../results/rollout_bc_10k_image.txt)
- [Все 200 эпизодов (CSV)](../results/rollout_episodes.csv) и [сводная таблица](../results/rollout_summary.csv).

## Воспроизведение

При наличии обученных BC-моделей в `logs/<имя_модели>/checkpoints/best.pt`:

```bash
for model in bc_image bc_proprio bc_both_mlp bc_both_identity; do
  python code/inference.py --checkpoint "logs/$model/checkpoints/best.pt" --model bc --episodes 50 --seed 999
done

python code/record_videos.py --logs_dir logs --output_dir results/videos
```

В [results/videos](../results/videos/) сохранены 8 роликов (640×480, 20 FPS) по эпизодам №3 и №25. При повторной записи статусы совпали с первичной оценкой, но число шагов успешных эпизодов различалось; причина не установлена. Ролики служат визуальной демонстрацией, в итоговую статистику повторные прогоны не включены.

## Тесты

В Colab: [25 passed in 13.21s](../results/pytest_results.txt). В одном тесте строгое сравнение float32 скорректировано на абсолютную погрешность 1e-9; логика инференса не изменялась. После перепаковки выполнена статическая проверка путей и синтаксиса; полный runtime-тест требует исходного окружения.
