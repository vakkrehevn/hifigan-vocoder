# Подключение LJSpeech в Kaggle

Это инструкция на будущее; сама по себе она не запускает сессию и не обучает модель.

1. Добавьте к notebook источник LJSpeech через **Input → Add Input**. Найдите внутри подключённого набора каталог, где рядом находятся `metadata.csv` и папка `wavs/` с WAV. Путь ниже — пример, он зависит от выбранного источника. Убедитесь, что используете именно LJSpeech-1.1 и соблюдаете условия источника.
2. Откройте в notebook корень этого репозитория и подготовьте окружение. Нужные пакеты перечислены в `requirements.txt`; CPU-окружение VS Code не переносится в Kaggle. При будущей работе с GPU проверьте совместимость сборок `torch` и `torchaudio` с окружением Kaggle до установки; автоматическая установка CPU-сборки из локального `.venv` не предполагается.
3. В Python-ячейке укажите реальные пути:

```python
import os
from pathlib import Path

root = Path('/kaggle/input/PUT_YOUR_DATASET_PATH_HERE/LJSpeech-1.1')
assert (root / 'metadata.csv').is_file() and (root / 'wavs').is_dir()
os.environ['LJSPEECH_ROOT'] = str(root)
os.environ['LJSPEECH_SPLIT'] = '/kaggle/working/ljspeech_split.json'
```

4. В корне репозитория создайте разделение **один раз** (команда только читает metadata и сохраняет ID; WAV не скачиваются и не изменяются):

```bash
python -m src.datasets.ljspeech_split --root "$LJSPEECH_ROOT" --output "$LJSPEECH_SPLIT" --val-count 500 --seed 42
```

JSON содержит оба списка ID и seed. При повторном запуске с тем же metadata и параметрами результат совпадает; если существующий файл отличается, команда выдаст ошибку и не перезапишет его. Входной metadata и список ID проверяются на совпадение при загрузке датасета. Сохраняйте JSON вместе с чекпоинтами как выход notebook или отдельный Kaggle Dataset; в новой сессии подключите сохранённый файл и задайте `LJSPEECH_SPLIT` на него. Не рассчитывайте на сохранение файлов текущей сессии без явного сохранения результата.

5. Проверка загрузчика без запуска обучения (из корня репозитория):

```python
from hydra import compose, initialize
from src.datasets.data_utils import get_dataloaders

with initialize(version_base=None, config_path='src/configs'):
    cfg = compose(config_name='baseline', overrides=[
        'datasets=ljspeech', 'dataloader=ljspeech', '+mel=default', '+collate=hifigan'
    ])
    loaders, _ = get_dataloaders(cfg, 'cpu')
    batch = next(iter(loaders['train']))
    print(batch['audio'].shape, batch['mel'].shape, batch['id'])
```

Датасет требует WAV 22050 Гц и моно; он не выполняет скрытый ресэмплинг или сведение каналов. По умолчанию collate возвращает `[B, 1, 8192]` аудио и `[B, 80, 32]` mel. Train берёт случайный участок, val — фиксированный с начала записи. При короткой записи справа добавляются нули, а `valid_samples` показывает длину настоящего сигнала. Набор из тестовых файлов курса для обучения не используется.

Конфиг `baseline` в примере нужен только для проверки загрузчика. Для будущего обучения используется `train.py -cn hifigan`. Перед запуском отдельно настройте окружение и путь сохранения, например:

```bash
export HIFIGAN_SAVE_DIR=/kaggle/working/hifigan_checkpoints
python train.py -cn hifigan trainer.device=cuda
```

Чекпоинт `last.pt` заменяется каждые `trainer.checkpoint_step` шагов и после каждой эпохи. Для продолжения подайте путь к сохранённому и заново подключённому файлу через `trainer.resume_from=/path/to/last.pt`; также подключите исходный JSON со split ID. При неизменных данных и конфиге и `num_workers=0` продолжение внутри эпохи воспроизводит порядок записей и случайные сегменты; обновления после последнего сохранения придётся повторить. Сохраняйте checkpoint и split как output/dataset до завершения сессии, чтобы перенести их в следующую; сам путь `/kaggle/working` не является гарантией сохранности после её остановки. Загружайте только доверенные чекпоинты: они содержат сериализованные состояния Python/NumPy.

Тренер использует Comet; до запуска предоставьте ключ в переменной окружения `COMET_API_KEY` через защищённые средства Kaggle. Не помещайте значение ключа в notebook, конфиг или репозиторий. Параметры, память и длительность полноценного запуска на Kaggle и связь с Comet ещё не проверены. См. [документацию Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).
