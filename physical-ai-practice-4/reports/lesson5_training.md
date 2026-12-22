# Урок 5. Обучение на расширенных наблюдениях

## Архитектура

[model.py](../code/model.py): условная визуальная ветка ResNet18 (512 признаков), проприоцептивная ветка MLP 16→64→64 или Identity. Вектор нормализуется как (p − mean)/(std + 1e-6), где mean/std вычисляются только по train; std — population std (unbiased=False). Статистики сохраняются в buffers модели. Общий декодер имеет слои 256→128→8 с Tanh на выходе.

| Модель | Вход декодера |
|---|---:|
| bc_image | 512 |
| bc_proprio | 64 |
| bc_both_mlp | 576 |
| bc_both_identity | 528 |

В [train_bc.py](../code/train_bc.py) добавлены выбор модальности, чтение подвыборки, нормализация, MSE по действиям, сохранение `best.pt` и `last.pt`, TensorBoard-метрики и возобновление с сохранённого состояния оптимизатора. Все четыре режима прошли пробное обучение на одной эпохе.

## Условия сравнения

| Параметр | Значение |
|---|---|
| Train | 1 000 эпизодов / 44 892 кадра |
| Eval | 200 эпизодов / 9 797 кадров |
| Эпохи | 30 |
| Batch size | 64 |
| Learning rate | 0.0001 |
| Оптимизатор / Loss | Adam / MSE |
| Seed | 42 |
| GPU | Tesla T4 |

## Результаты обучения

| Модель | Final Train Loss | Final Eval Loss | Best Eval Loss | Лучшая эпоха |
|---|---:|---:|---:|---:|
| bc_image | 0.007462 | 0.050620 | 0.050620 | 30 |
| bc_proprio | 0.043660 | 0.047893 | 0.047893 | 30 |
| bc_both_mlp | 0.005426 | 0.034896 | 0.034896 | 30 |
| bc_both_identity | 0.005840 | 0.037886 | 0.036451 | 29 |

![Train Loss](../screenshots/lesson5_01_train_loss.png)

![Eval Loss](../screenshots/lesson5_02_eval_loss.png)

[Графики по отдельным моделям](../screenshots/lesson5_03_individual_training.png) · [Best Eval Loss](../screenshots/lesson5_04_best_eval_loss.png) · [Final Losses](../screenshots/lesson5_05_final_losses.png).

Графики построены по фактически записанным метрикам обучения; это не снимки веб-интерфейса TensorBoard. История всех 120 эпох: [training_history.csv](../results/training_history.csv). Итог: [training_summary.csv](../results/training_summary.csv).

MLP-мультимодаль уменьшила best eval loss примерно на 31% относительно image-only. Однако качество предсказания действий в eval-датасете не заменяет проверку выполнения задачи в closed-loop.

## Воспроизведение

Команды Bash из корня репозитория; исходные датасеты должны быть распакованы в `dataset/train_10k` и `dataset/eval`.

```bash
common=(--train_dir dataset/train_10k --eval_dir dataset/eval --episodes_file train_1k_episodes.json --output_dir logs --epochs 30 --batch_size 64 --lr 0.0001 --seed 42 --num_workers 2)
python code/train_bc.py "${common[@]}" --exp_name bc_image --obs_mode image
python code/train_bc.py "${common[@]}" --exp_name bc_proprio --obs_mode proprio --proprio_encoder_type mlp
python code/train_bc.py "${common[@]}" --exp_name bc_both_mlp --obs_mode both --proprio_encoder_type mlp
python code/train_bc.py "${common[@]}" --exp_name bc_both_identity --obs_mode both --proprio_encoder_type identity
```

Для продолжения незавершённого эксперимента добавьте `--resume` к той же команде. В Colab указывалась папка логов на Google Drive, чтобы сохранять результаты между сессиями.

После обучения TensorBoard запускается командой:

```bash
tensorboard --logdir logs --port 6006
```

Для исходных логов на Google Drive следует указать их абсолютный путь. Сами events-файлы и BC-чекпоинты в GitHub-архив не включены.
