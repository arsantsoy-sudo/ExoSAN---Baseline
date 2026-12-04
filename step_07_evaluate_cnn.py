"""Шаг 07. Оценка лучшей модели, графики и реальные карты активаций."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from config import CLASSES, VERSION, CATALOG, FEATURES_DIR, RUNS
from step_02_check_catalog import read_rows, digest
from step_06_train_cnn import load_data

def main():
    """Загружаем сохранённую модель и ту же таблицу. Считаем метрики, матрицу ошибок и вероятности; по запросу сохраняем активации CNN для конкретного KIC. Test требует явного разрешения."""
    from tensorflow import keras
    from scipy.special import softmax
    from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score, average_precision_score, roc_auc_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument('--catalog', default=CATALOG)
    ap.add_argument('--features', default=FEATURES_DIR)
    ap.add_argument('--run', default=RUNS / 'baseline_01')
    ap.add_argument('--split', choices=['val', 'test'], default='val')
    ap.add_argument('--final-test', action='store_true')
    ap.add_argument('--feature-kic')
    a = ap.parse_args()
    if a.split == 'test' and (not a.final_test):
        raise ValueError('Test locked: use --final-test only after freezing methodology')
    run = Path(a.run)
    meta = json.loads((run / 'run.json').read_text(encoding='utf-8'))
    if meta['catalog_sha256'] != digest(a.catalog) or meta['feature_version'] != VERSION or tuple(meta['classes']) != CLASSES:
        raise ValueError('Catalog/model mismatch')
    rows, x, y = load_data(read_rows(a.catalog), a.split, a.features)
    model = keras.models.load_model(run / 'best.keras')
    prob = softmax(model.predict(x, batch_size=256, verbose=0), axis=1)
    pred = prob.argmax(axis=1)
    # Строки матрицы — истинные метки, столбцы — прогнозы.
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    report = classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0)
    report['balanced_accuracy'] = float(balanced_accuracy_score(y, pred))
    positive = y == 0
    binary = pred == 0
    report['planet_vs_rest'] = {'pr_auc_average_precision': float(average_precision_score(positive, prob[:, 0])), 'roc_auc': float(roc_auc_score(positive, prob[:, 0])), 'false_positive_rate_at_argmax': float((binary & ~positive).sum() / (~positive).sum()), 'recall_at_argmax': float((binary & positive).sum() / positive.sum())}
    prefix = run / a.split
    prefix.mkdir(exist_ok=True)
    (prefix / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (prefix / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['kepid', 'true', 'predicted', *['prob_' + c for c in CLASSES]])
        w.writerows(([r['kepid'], CLASSES[t], CLASSES[p], *v.tolist()] for r, t, p, v in zip(rows, y, pred, prob)))
    with (prefix / 'confusion.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['true/pred', *CLASSES])
        w.writerows(([c, *v.tolist()] for c, v in zip(CLASSES, cm)))
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='Blues')
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(5), CLASSES, rotation=30, ha='right')
    ax.set_yticks(range(5), CLASSES)
    ax.set(xlabel='Predicted', ylabel='True', title=f'ExoSAN Baseline ({a.split})')
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
    fig.tight_layout()
    fig.savefig(prefix / 'confusion.png', dpi=160)
    plt.close(fig)
    with (run / 'history.csv').open(encoding='utf-8') as f:
        h = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ep = [int(r['epoch']) for r in h]
    for k in ('train_loss', 'val_loss'):
        axes[0].plot(ep, [float(r[k]) for r in h], label=k)
    axes[0].legend()
    axes[0].set_title('Loss')
    axes[1].plot(ep, [float(r['val_macro_f1']) for r in h])
    axes[1].set_title('Validation Macro-F1')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(prefix / 'history.png', dpi=160)
    plt.close(fig)
    # Вспомогательная модель возвращает промежуточные активации, не обучается.
    if a.feature_kic:
        idx = next((i for i, r in enumerate(rows) if r['kepid'] == str(int(a.feature_kic))), None)
        if idx is None:
            raise ValueError('Feature-map KIC not in requested split')
        names = ['global_conv1', 'global_pool', 'global_conv2', 'local_conv1', 'local_pool', 'local_conv2']
        probe = keras.Model(model.inputs, [model.get_layer(n).output for n in names])
        maps = probe.predict([v[idx:idx + 1] for v in x], verbose=0)
        np.savez_compressed(prefix / f'feature_maps_{a.feature_kic}.npz', **{n: v[0] for n, v in zip(names, maps)})
        fig, axes = plt.subplots(2, 3, figsize=(12, 5))
        for ax, n, v in zip(axes.flat, names, maps):
            ax.imshow(v[0].T, aspect='auto', interpolation='nearest')
            ax.set(title=n, xlabel='Position', ylabel='Filter')
        fig.tight_layout()
        fig.savefig(prefix / f'feature_maps_{a.feature_kic}.png', dpi=160)
        plt.close(fig)
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
