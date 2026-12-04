"""Шаг 06. Обучение компактной TensorFlow CNN без загрузки test."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from config import CLASSES, GLOBAL_N, LOCAL_N, SEED, VERSION, CATALOG, FEATURES_DIR, RUNS
from step_02_check_catalog import read_rows, digest

def load_data(rows, split, features):
    """Читаем только нужный split; проверяем формы (1024,2)/(256,2), версию и маску. arcsinh(flux*1000) сжимает большие амплитуды; маска остаётся 0/1."""
    subset = [r for r in rows if r['split'] == split]
    if not subset:
        raise ValueError(f'Empty {split}')
    if set((r['class_label'] for r in subset)) != set(CLASSES):
        raise ValueError(f'{split} missing class')
    g, l, y = ([], [], [])
    for r in subset:
        with np.load(Path(features) / f"{r['kepid']}.npz", allow_pickle=False) as z:
            if str(z['version']) != VERSION or int(z['kepid']) != int(r['kepid']):
                raise ValueError(f"Wrong cache version/KIC {r['kepid']}")
            pair = [z['global_view'].astype('float32'), z['local_view'].astype('float32')]
        for v, n in zip(pair, (GLOBAL_N, LOCAL_N)):
            if v.shape != (n, 2) or not np.isfinite(v).all() or (not np.isin(v[:, 1], [0, 1]).all()):
                raise ValueError(f"Invalid features {r['kepid']}")
            # Сжимаем большие амплитуды, сохраняя знак и порядок значений.
            v[:, 0] = np.arcsinh(v[:, 0] * 1000)
        g.append(pair[0])
        l.append(pair[1])
        y.append(CLASSES.index(r['class_label']))
    return (subset, [np.stack(g), np.stack(l)], np.array(y, dtype='int64'))

def build_model():
    """Две одинаковые по структуре ветви, но с разными весами: Conv1D(16,7), MaxPooling1D(2), Conv1D(32,5), GlobalMaxPooling1D. Объединяем 64 признака, Dense 32, пять logits. Adam и cross-entropy."""
    from tensorflow import keras
    from tensorflow.keras import layers
    inputs = []
    outputs = []
    for name, n in [('global', GLOBAL_N), ('local', LOCAL_N)]:
        # Вход: позиции фазы и два канала (поток + маска).
        inp = keras.Input((n, 2), name=f'{name}_input')
        # 16 обучаемых фильтров ищут локальные структуры длиной 7 бинов.
        x = layers.Conv1D(16, 7, padding='same', activation='relu', name=f'{name}_conv1')(inp)
        # Уменьшаем число позиций вдвое, оставляя максимальную активацию каждой пары.
        x = layers.MaxPooling1D(2, name=f'{name}_pool')(x)
        # Второй слой комбинирует признаки первого.
        x = layers.Conv1D(32, 5, padding='same', activation='relu', name=f'{name}_conv2')(x)
        # Один максимальный отклик на фильтр: 32 числа вместо всей карты.
        x = layers.GlobalMaxPooling1D(name=f'{name}_max')(x)
        inputs.append(inp)
        outputs.append(x)
    # Объединяем Global и Local, затем классифицируем.
    x = layers.Concatenate(name='merge')(outputs)
    x = layers.Dense(32, activation='relu', name='dense')(x)
    # Пять logits — оценки классов до softmax.
    out = layers.Dense(len(CLASSES), name='logits')(x)
    model = keras.Model(inputs, out, name='ExoSAN_baseline')
    # Функция потерь сама учитывает logits; softmax вручную здесь не нужен.
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
    return model

def main():
    """Обучаем только train, выбираем лучшие веса по validation Macro-F1. Test здесь не загружается."""
    from tensorflow import keras
    from sklearn.metrics import f1_score
    ap = argparse.ArgumentParser()
    ap.add_argument('--catalog', default=CATALOG)
    ap.add_argument('--features', default=FEATURES_DIR)
    ap.add_argument('--run', default=RUNS / 'baseline_01')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()
    keras.utils.set_random_seed(a.seed)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise ValueError('Use a new empty run directory to preserve previous experiments')
    rows = read_rows(a.catalog)
    _, xt, yt = load_data(rows, 'train', a.features)
    _, xv, yv = load_data(rows, 'val', a.features)
    meta = {'catalog_sha256': digest(a.catalog), 'feature_version': VERSION, 'classes': CLASSES, 'seed': a.seed, 'epochs': a.epochs, 'patience': a.patience, 'n_train': len(yt), 'n_val': len(yv)}
    (run / 'run.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    class Monitor(keras.callbacks.Callback):
        """Callback: вычисляет Macro-F1 после каждой эпохи, сохраняет лучший checkpoint и останавливает обучение после patience эпох без улучшения."""

        def __init__(self):
            super().__init__()
            self.best = -1.0
            self.wait = 0
            self.rows = []

        def on_epoch_end(self, epoch, logs=None):
            """Получаем прогнозы validation без обновления весов; сохраняем историю и лучший checkpoint."""
            logs = logs or {}
            p = self.model.predict(xv, batch_size=256, verbose=0).argmax(axis=1)
            f = float(f1_score(yv, p, labels=range(len(CLASSES)), average='macro', zero_division=0))
            self.rows.append([epoch + 1, logs['loss'], logs['val_loss'], f])
            print(f'val_macro_f1={f:.4f}', flush=True)
            if f > self.best:
                self.best = f
                self.wait = 0
                self.model.save(run / 'best.keras')
            else:
                self.wait += 1
            if self.wait >= a.patience:
                self.model.stop_training = True
            with (run / 'history.csv').open('w', newline='', encoding='utf-8') as fobj:
                w = csv.writer(fobj)
                w.writerow(['epoch', 'train_loss', 'val_loss', 'val_macro_f1'])
                w.writerows(self.rows)
    model = build_model()
    model.summary()
    model.fit(xt, yt, validation_data=(xv, yv), batch_size=64, epochs=a.epochs, shuffle=True, callbacks=[Monitor()], verbose=2)
if __name__ == '__main__':
    main()
