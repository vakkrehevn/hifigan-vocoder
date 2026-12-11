# Статус проекта HiFi-GAN

## Данные и окружение

- Условия: https://github.com/markovka17/dla/tree/2026/hw3_nv
- Тестовые данные вне репозитория: `C:\Users\DaryaKartseva\Downloads\test_data\test_data`; пять пар WAV/TXT находятся в `gt_audio` и `transcriptions`. Тексты английские, WAV стерео; `dla` имеет частоту 44100 Гц, остальные — 22050 Гц.
- Локальная среда: Python 3.12.10, CPU, torch 2.2.0+cpu, torchaudio 2.2.0+cpu, numpy 1.26.4, hydra-core 1.3.8, comet_ml 3.59.0.
- Для сравнения с примером ДЗ установлены librosa 0.10.2.post1, scipy 1.14.1 и numba 0.61.2. Прямые зависимости и проверенные версии указаны в `requirements.txt`; W&B и инструменты разработки оставлены без закрепления версий. Полная установка в чистой среде ещё не проверена. Для Kaggle необходимо установить подходящие CUDA-сборки PyTorch и Torchaudio; локально используются CPU-сборки.
- Акустическая модель-кандидат: `speechbrain/tts-tacotron2-ljspeech`, ревизия конфигурации `9b9c602db2cd0376b3a04ce9ea9c8e490c14ac43`. Версия SpeechBrain и точный рецепт обучения опубликованных весов не зафиксированы; совместимость mel с весами ещё предстоит подтвердить. Модель и веса не скачивались.

## Mel и обработка аудио

- Модуль `src/transforms/mel_spectrogram.py` и конфиг `src/configs/mel/default.yaml` задают 22050 Гц, FFT/окно 1024, шаг 256, 80 каналов, 0–8000 Гц, окно Hann, модуль спектра, mel scale и нормализацию фильтров Slaney, `center=True`, `reflect`, `ln(clamp(mel, 1e-5))`. Это соответствует текущему рецепту SpeechBrain и примеру ДЗ по настройкам; фильтры librosa и torchaudio дают малые численные различия.
- Пример ДЗ принимает уже подготовленный waveform и не задаёт способ чтения, нормализации громкости или сведения каналов. Текущий рецепт SpeechBrain читает аудио через `read_audio` без отдельной нормализации громкости и подаёт его в mel; LJSpeech — моно. При чтении PCM с `torchaudio.load(normalize=True)` данные приводятся к float с масштабированием диапазона PCM; это не peak/loudness normalization. Вход mel-модуля — float waveform `[time]` или `[batch, time]` уже с нужной частотой, без повторного деления на максимум integer PCM.
- Преобразование в моно и ресэмплинг вызывающая сторона выполняет отдельно; модуль не проверяет частоту и не различает стерео и batch. Для внешних стерео WAV можно усреднить каналы и затем привести к 22050 Гц. Reflect padding требует более 512 отсчётов при стандартном FFT. Значение тишины около −11.512925; zero padding батча в рецепте Tacotron2 не является значением тишины.
- На секундном фрагменте `bernstein.wav` (с 1-й секунды, каналы усреднены) сравнение с примером ДЗ с librosa: формы `[1, 80, 87]`, все значения конечны, максимальная абсолютная разница `1.5735626e-5`. Совпадение на одном фрагменте не подтверждает совместимость с весами акустической модели. Конфиг mel пока не подключён к учебному pipeline.

## Генератор

- Добавлен генератор `src/model/hifigan_generator.py` и конфиг `src/configs/model/hifigan_v1.yaml`: 512 начальных каналов, upsampling `[8, 8, 2, 2]`, ядра `[16, 16, 4, 4]`, MRF с ядрами `[3, 7, 11]` и dilation `[1, 3, 5]`. Ветви MRF суммируются, как описано в статье. Произведение шагов равно 256 и проверяется относительно `hop_length` при создании модели; при объединении конфигов следует также сверить его с `mel.hop_length`.
- Локальная проверка CPU с seed 42, batch 1 и 4 mel-кадрами: вход `[1, 80, 4]`, выход `[1, 1, 1024]`, 13 936 130 параметров, все значения и градиенты конечны, диапазон выхода `[-0.297931, 0.349024]`; градиент входа ненулевой. Это проверка форм и дифференцируемости необученной модели, не качества аудио. Генератор не подключён к шаблонному `train.py`.
- Повторная сверка с разделом 2.2 и приложением A.1 статьи: V1 содержит три последовательные residual-связи, каждая охватывает пару свёрток с dilation `[1,1]`, `[3,1]`, `[5,1]`; MRF суммирует выходы трёх параллельных блоков. Текущая реализация соответствует этому описанию, изменений генератора не потребовалось.

## Дискриминаторы

- Добавлены `MultiPeriodDiscriminator` и `MultiScaleDiscriminator` в `src/model/hifigan_discriminators.py`, конфиги `src/configs/model/mpd.yaml` и `msd.yaml`. Интерфейс принимает `[batch, 1, samples]` и возвращает два списка: scores `[batch, positions]` и списки скрытых карт признаков по ветвям; выходная свёртка возвращается как score и в списки промежуточных признаков не входит.
- MPD использует периоды `[2, 3, 5, 7, 11]`, weight normalization и правый reflect padding до кратной периоду длины. Для слишком короткого для reflect сигнала применяется replicate padding. MSD использует исходный сигнал и два последовательных average pooling; у первого масштаба spectral normalization, у остальных weight normalization.
- Последовательные CPU-проверки: MPD на 2310 и 257 отсчётах, MSD на 256 и 257; scores, карты признаков и градиенты входа и всех параметров конечны, градиент входа ненулевой. Отдельно проверен padding MPD для одного отсчёта. Это проверки дифференцируемости и форм случайно инициализированных моделей, не качества обучения. PyTorch 2.2 предупреждает, что используемый `torch.nn.utils.weight_norm` устаревает.

## Функции потерь

- `src/loss/hifigan.py`: least-squares adversarial loss, сумма L1 по скрытым признакам и L1 по mel, вычисленным из пары waveform единым mel-модулем; итог генератора `adversarial + 2 * feature_matching + 45 * mel`. Ветви и слои суммируются; выходная свёртка дискриминатора представлена оценкой и не входит в скрытые признаки.
- В потере дискриминатора настоящий и сгенерированный waveform отсоединяются. В потере генератора эталонные признаки и mel вычисляются без графа; параметры дискриминаторов временно замораживаются с сохранением градиента через них к сгенерированному сигналу. Флаги параметров восстанавливаются; режим train/eval дискриминаторов не меняется (spectral normalization в train может обновлять свои буферы).
- Для mel loss требуется одинаковая форма настоящего и сгенерированного waveform; несовпадение вызывает ошибку. При `center=True`, `n_fft=1024`, `hop=256` сигнал длины 768 даёт `1 + floor(768 / 256) = 4` кадра для каждого waveform. Три входных кадра генератора дают 768 отсчётов, но mel повторно вычисленного аудио имеет 4 кадра; сравниваются mel обоих waveform, а не срез входного mel.
- CPU-проверки с уменьшенным генератором (32 начальных канала, batch 1, 3 mel-кадра) проведены последовательно с MPD и MSD. Потери и нужные градиенты конечны; градиенты генератора и эталонного аудио отсутствуют при D-проходе, градиенты дискриминаторов и эталонного аудио отсутствуют при G-проходе. Для MSD каждая из трёх составляющих отдельно дала ненулевой конечный градиент на входной mel. Исправлен отсутствовавший импорт `torch` в дискриминаторах, обнаруженный при проверке.

## Сегменты для обучения

- `AudioSegmentCollator` принимает элементы с float моно `audio` уже на частоте 22050 Гц. Берётся участок `[start, start + N * hop)`; при отсутствии `start_sample` смещение выбирается случайно по отсчётам. Для короткой записи справа добавляются нули; `start_sample` и `valid_samples` возвращаются вместе с батчем. Пустая запись отклоняется. Нули участвуют в будущих loss и оценках дискриминатора: при множестве коротких записей это может сместить обучение в сторону тишины.
- На выбранном waveform вычисляется mel с прежними `center=True`, Hann и reflect padding. Получается `N + 1` кадров: первые `N` идут в генератор; последний исключается, поскольку его центр равен правой границе участка `N * hop`. Первый кадр центрирован в начале аудиосегмента; сигнал и сетка кадров не смещаются. Генератор создаёт ровно `N * hop` отсчётов. Для mel loss из обоих waveform снова вычисляются все `N + 1` кадров.
- Окна у границ сегмента используют отражение самого сегмента, поэтому эти крайние кадры могут отличаться от предварительно рассчитанного mel полной записи, где есть соседний аудиоконтекст. Внутренние кадры совпадают с соответствующими кадрами полного сигнала при совпадающей сетке; это проверено на синтетическом сигнале. Случайные crop-начала могут не совпадать с сеткой исходной записи: mel вычисляется непосредственно после crop, с новой локальной сеткой.
- Hydra: добавить группы `+mel=default +collate=hifigan`; `collate.hop_length` и mel берутся из `mel`, размер по умолчанию — 32 кадра. `get_dataloaders` использует collate из конфига при наличии и иначе сохраняет старое поведение. Полный датасет и обучающий цикл пока не подключены. Частота, mono-формат и масштаб PCM обеспечиваются будущим dataset; collator не может определить их по одному тензору.
- Проверка CPU: 3 кадра -> 768 отсчётов эталона и генератора V1 -> 4 кадра mel loss у каждого. Синтетические импульсы сохранили относительные позиции 0 и 512; 20-отсчётный сигнал дополнен нулями до 768. Фрагмент `bernstein.wav` в 3000 отсчётов, начиная с одной секунды, использован только для проверки обработки; crop и mel совпали с прямым расчётом, значения конечны. Автотесты `tests/test_audio_segments.py` проходят. Большой датасет не загружался.

## LJSpeech

- `LJSpeechDataset` читает `metadata.csv` и `wavs/<id>.wav`, проверяет частоту 22050 Гц и моно при чтении, возвращает float waveform и ID. Train передаёт выбор случайного начала collator; val фиксирует начало в нулевом отсчёте. Длинные WAV читаются целиком перед выбором участка; оптимизация чтения пока не реализована.
- Команда `python -m src.datasets.ljspeech_split --root <root> --output <split.json> --val-count 500 --seed 42` создаёт JSON с двумя отсортированными списками ID и seed. Разбиение строится на отсортированных ID локальным генератором; повторяемо для тех же metadata, seed и val-count. Если путь уже содержит иной split, команда не перезаписывает его. Датасет требует полного соответствия ID metadata, непустых и непересекающихся списков. Сохраните JSON с экспериментом и переносите его между сессиями. Реальных списков LJSpeech пока нет: корпус не скачивался и к Kaggle не подключался.
- Конфиги `datasets=ljspeech`, `dataloader=ljspeech`, `+mel=default`, `+collate=hifigan`; переменные `LJSPEECH_ROOT` и `LJSPEECH_SPLIT` задают пути. Collator передаёт ID в batch. На временном наборе из 6 искусственных WAV проверены разделение 4/2 без пересечения, повторяемость и защита split, чтение через Hydra/get_dataloaders, train random crop, фиксированный val, батчи `[2,1,768]` и `[2,80,3]`, ошибки неверной частоты, стерео и пересечения ID.
- Инструкция подключения и сохранения ID для Kaggle: `KAGGLE_DATA.md`. Тестовые WAV курса не используются для обучения.

## GAN-тренер

- Добавлены `src/trainer/hifigan_trainer.py` и `src/configs/hifigan.yaml`, выбираемые через `python train.py -cn hifigan`; baseline-путь сохранён. Параметры статьи: два AdamW с lr `0.0002`, betas `[0.8, 0.99]`, weight decay `0.01`; два ExponentialLR с gamma `0.999` на эпоху. Настраиваются через Hydra. D объединяет MPD и MSD; G имеет отдельный оптимизатор.
- Шаг: G рассчитывает waveform, D обучается на detach; затем выполняется новый D-forward с обновлёнными весами, параметры D замораживаются для G-loss и обновляется G. Состояния градиентов обнуляются отдельно. Валидация выполняется в eval и без градиентов. Через CometMLWriter отправляются D-loss, общий G-loss и его составляющие, LR обоих оптимизаторов, global_step и val-loss; с периодом `trainer.media_step` — настоящее и сгенерированное аудио и mel-изображения. Период scalar-логирования — `trainer.log_step`; 0 для media отключает медиа. Ключ считывается из `COMET_API_KEY`, в конфиг не входит; авто-логирование окружения и вывода для Comet выключено. При resume сохраняется и используется ID эксперимента. Работа настоящего сервиса/сети ещё не проверена.
- `last.pt` атомарно заменяется каждые `trainer.checkpoint_step` шагов (по умолчанию 500, 0 отключает промежуточные сохранения) и после эпохи. Путь задаётся `trainer.save_dir` или `HIFIGAN_SAVE_DIR` (например `/kaggle/working/hifigan_checkpoints`). Сохраняются модели, оба оптимизатора и scheduler, число завершённых эпох, позиция в текущей эпохе, global_step, конфиг, split ID, Comet run ID, RNG Python, NumPy, torch и CUDA при GPU-обучении. При восстановлении проверяются split ID и важные части конфига. Загружать только доверенные checkpoint-файлы; сравнение split проверяет ID, но не содержимое WAV. Переносите checkpoint и split из временной Kaggle-сессии в сохранённый output/dataset.
- Продолжение внутри эпохи: порядок ID определяется seed и номером эпохи, а crop — seed, эпохой и ID. Восстановление пропускает уже выполненные батчи без повторной выборки случайных сегментов; сохранённое состояние RNG восстанавливается. Для этой гарантии требуется `num_workers=0` и неизменные данные, split, конфиг и версии окружения. Порядок и crop воспроизводимы; побитовая идентичность обновлений между устройствами, версиями CUDA и недетерминированными GPU-операциями не гарантируется. Если прерывание произошло до очередной записи, шаги после последнего сохранения повторятся.
- CPU smoke test: уменьшенный G (32 начальных канала), MPD/MSD (множитель каналов 0.125), batch 1, 3 mel-кадра / 768 отсчётов. Один полный D/G-шаг дал конечные потери и изменил параметры всех трёх моделей; новые вызовы D после обновления подтверждены hook-проверкой. Проверены val, восстановление всех моделей, оптимизаторов, scheduler, счётчиков и Python/NumPy/torch RNG. Отдельно `train.py -cn hifigan` с уменьшенной конфигурацией прошёл один шаг и сохранил checkpoint `epoch=1, global_step=1` на искусственном LJSpeech. Полноценный V1 и реальный Kaggle не обучались.

## Дальнейший план

- Уточнить формат признаков конкретного акустического чекпоинта и после подключения настоящего LJSpeech проверить его загрузку и общий путь тестовой ресинтезации.
- Проверить реальный запуск Comet и расход памяти в Kaggle; локально проводить только короткие проверки CPU.
- Обучать в Kaggle на GPU; сохранять и восстанавливать генератор, дискриминаторы, оптимизаторы, планировщики, шаг и состояния случайности, обеспечив сохранность чекпоинтов за пределами временной сессии. Логировать с первого шага в Comet.
- Для сдачи подготовить `synthesize.py`, ввод текста и CustomDirDataset, демо в свежем Colab с загрузкой тестового ZIP с Яндекс Диска, метрики, аудио и отчёт согласно условиям.


## 11 December 2026: text-to-speech implementation, checkpoint 51 664

- Added `synthesize.py`, `src/tts.py`, `CustomDirDataset`, Hydra config,
  separate inference dependencies and five grading transcripts.
- Acoustic model: SpeechBrain Tacotron2 LJSpeech, pinned HF revision
  `d01e530d6d8e1b388c04b882305867addbed4389`; no pretrained vocoder.
- Actual acoustic checkpoint loaded strictly on CPU. Finite [1,80,T] mel
  obtained from English text. Dates/numbers expanded before SpeechBrain cleaner.
- Project and SpeechBrain v1.0.3 mel functions compared on a synthetic waveform:
  maximum absolute error 0.0 (torch/torchaudio 2.2.0+cpu).
- Four focused tests passed. A small synthetic generator checkpoint was used
  for CLI plumbing; its audio must not be used as evidence of trained quality.
- Actual trained weights remain in user's Kaggle Version 3. Complete TTS
  inference/listening with those weights is the immediate next check.
- See README_TTS.md for commands and current limitations. Submission demo,
  neural MOS and report remain unfinished.


## 11 December 2026: real Kaggle TTS and UTMOS completed

- User ran the trusted step-51664 vocoder with Tacotron2 on Kaggle CPU/Python
  3.13. Prompt: 4.9324 s. All five grading texts succeeded and were reported
  intelligible by the user. No assistant listening claim or human MOS.
- Received hifigan_tts_results_51664.zip (3,183,673 bytes), 6 WAVs and 2 manifests.
  CRC, 22050-Hz mono PCM16, exact lengths, all text/chunk metadata and no
  clipping verified. All 5 grading transcripts match the supplied task.
- UTMOS22 strong / tarepan/SpeechMOS:v1.2.0 measured on full WAVs. Mean of
  5 grading TTS files 3.041823864, prompt 3.250254393. CPU metric environment
  torch/torchaudio2.2.0+cpu; no amplitude normalization or trimming.
- Paired LJ validation: originals UTMOS4.395534674, resynthesis2.668191751,
  n=3 each; mean log-mel MAE0.339392066 and STFT convergence0.461227824.
- Added evaluate_mos.py; raw per-file scores, hashes, figures and analysis
  saved separately. External GT audio, final Comet report and verified Colab
  demo are still missing. No claim that homework submission is complete.


## 11 December 2026: external reference dataset obtained

Public URL: https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww.
API metadata, uploaded test_data.zip and actual downloader bytes all match:
6209728 bytes, SHA256 0c085493c72493564df3a4c7b296ae7069d69887421f2d4bbcbd19517ec7dc1f.
5 exact grading texts and 5 GT WAVs verified; stereo, DLA44100/PCM16,
others22050/PCM24. Added generic public Yandex ZIP downloader and three
focused tests (nested/flat layout and traversal rejection); seven tests pass.
Prepared hifigan_external_check_51664.ipynb for Kaggle: external resynthesis
and full TTS on the three LJ validation transcripts. Actual external
resynthesis with the trained weights and LJ text synthesis remain to run.
UTMOS on prepared mono22050 PCM16 external GT mean3.347500134 (n=5);
resampled references have no gain normalization. External TTS5 mean3.0418
is already available; external GT/resynthesis paired analysis remains.


## 11 December 2026: all audio evaluation completed

Received hifigan_external_and_lj_51664.zip (6726787 bytes), step51664,
13 WAVs: 5 external references, 5 resyntheses, 3 LJ TTS. CRC, hashes, mono22050
PCM16, exact resynthesis lengths, texts and nonclipping checks passed.
User feedback: LJ examples good; external examples somewhat noisy but
broadly intelligible. No assistant listening claim and no human MOS study.
UTMOS means: external reference3.347500134 / resynthesis1.394242239 /
fullTTS3.041823864; LJ reference4.395534674 / resynthesis2.668191751 /
fullTTS3.327670972. Spectral MAE means .339392066 LJ vs .401083750 external;
STFT convergence .461227824 LJ vs .647093081 external. Three-way waveform/mel
figures and duration comparisons complete for all8 transcripts.
Report/packet now contain all25 WAVs and all individual scores/figures.

Added export_vocoder.py: exact generator/config-only export; safe load,
strict state check, SHA256, source-protection check and exact output-equivalence
test. Training writer instantiate now uses _recursive_=False/_convert_=all
matching the successful Kaggle notebook. Root requirements now include TTS
and use compatible binary ranges; install_runtime.py preserves installed binary
versions. Root requirements dry-run passes; all15 tests pass in5.84s locally.

Still pending: real compact weight export/public link, repository integration,
actual fresh Colab demo, final Comet publication/full log history verification.
GitHub plugin suggested, but connection has not been confirmed.

## Public compact checkpoint and final demo preparation

User published https://disk.360.yandex.ru/d/3bU1YmEHadVu_g. Actual downloaded
size55825483, SHA256 2a1a24dd825c9abb51efa907be9402d1e495f75acd0ae379f1cdc47c4d082b16.
Safe weights-only load and strict own-generator instantiation passed, step51664.
Added download_resources.py (vocoder SHA256 + pinned acoustic/UTMOS cache),
run_demo.py (Yandex dataset, all transcripts, typed prompt, neural MOS, runlogs/ZIP)
and demo.ipynb (clone/root install/one dataset URL/players/results).
Real local CPU end-to-end run passed: six finite nonzero mono22050 WAVs,
complete per-file UTMOS, exact dataset IDs, archive CRC. Mean2.930366850
for this new CPU run is separate from original Kaggle mean3.041823864.
All15 tests passed in5.79s after code changes.
Still pending: committing changes to private repo, actual fresh Colab Run All,
Comet report publication and full training history verification.
GitHub CLI has no authenticated account; anonymous clone of the private repo fails.
