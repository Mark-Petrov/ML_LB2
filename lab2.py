from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, f1_score,
    precision_recall_curve, auc, RocCurveDisplay, ConfusionMatrixDisplay)

BASE = Path(__file__).resolve().parent
SEED = 42
target = 'LoanApproved'
names = ['train_c.csv', 'test_c.csv', 'ex_c.csv']

def load_data():
    roots = [BASE, BASE / 'data', Path.cwd(), Path('data')]
    if Path('/kaggle/input').exists():
        roots.extend(p.parent for p in Path('/kaggle/input').rglob(names[0]))
    for root in roots:
        if all((root / n).is_file() for n in names):
            return [pd.read_csv(root / n) for n in names]
    for path in BASE.glob('*.zip'):
        with ZipFile(path) as z:
            files = {Path(p).name: p for p in z.namelist() if '__MACOSX' not in p}
            if all(n in files for n in names):
                return [pd.read_csv(z.open(files[n])) for n in names]
    raise FileNotFoundError('Положите train_c.csv, test_c.csv и ex_c.csv или ZIP с ними рядом со скриптом.')


def scores(model, data):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(data)[:, 1]
    return model.predict(data)

def evaluate_auc(model, data, labels):
    return roc_auc_score(labels, scores(model, data))


def main():
    train, test, example = load_data()
    print('Полностью пустых строк', train.isna().all(axis=1).sum())
    train = train.dropna(subset=[target])
    print('Повторных записей среди размеченных', train.duplicated().sum())
    train = train.drop_duplicates().reset_index(drop=True)
    print('После очистки', train.shape)
    assert set(train[target].unique()) == {0, 1}
    assert list(example.columns) == ['ID', target] and len(example) == len(test)
    for name, df in zip(names, (train, test, example)):
        print(name, df.shape, 'Пропуски', df.isna().sum().sum())
    print(train.head(3).to_string())


    features = [c for c in test if c in train and c.lower() not in
                {'id', 'applicationdate', 'loanapproved'} and not c.startswith('Unnamed:')]
    X, y = train[features].copy(), train[target].astype(int)
    X_test = test[features].copy()
    X_dev, X_val, y_dev, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    print('Обучение, контроль, тест', X_dev.shape, X_val.shape, X_test.shape)
    print('Повторяющиеся строки признаков', X_dev.duplicated().sum())
    print(pd.DataFrame({'Тип': X_dev.dtypes, 'Пропуски': X_dev.isna().sum(),
                          'Уникальных': X_dev.nunique()}))

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    y_dev.value_counts(normalize=True).sort_index().plot.bar(
        ax=ax[0], rot=0, color=['#45668b', '#148575'], title='Доли классов', ylim=(0, 1))
    corr = X_dev.select_dtypes('number').corrwith(y_dev).dropna()
    corr.loc[corr.abs().nlargest(8).index].sort_values().plot.barh(
        ax=ax[1], color='#45668b', title='Корреляция с LoanApproved')
    plt.tight_layout()
    fig.savefig(BASE / 'features.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    num = X_dev.select_dtypes('number').columns.tolist()
    cat = [c for c in features if c not in num]
    prep = ColumnTransformer([
        ('numbers', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
        ('categories', make_pipeline(SimpleImputer(strategy='most_frequent'),
                                     OneHotEncoder(handle_unknown='ignore', sparse_output=False)), cat)
    ])

    models = {
        'Линейная регрессия': LinearRegression(),
        'Логистическая регрессия': LogisticRegression(max_iter=2000),
        'Бустинг': HistGradientBoostingClassifier(max_iter=220, learning_rate=0.06,
                       max_leaf_nodes=15, l2_regularization=2, random_state=SEED)
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    pipes = {k: make_pipeline(clone(prep), v) for k, v in models.items()}
    results = pd.DataFrame({k: cross_val_score(p, X_dev, y_dev, cv=cv, scoring=evaluate_auc,
                                               error_score='raise') for k, p in pipes.items()}).T
    results.columns = [f'Блок {i}' for i in range(1, 6)]
    results['Среднее'], results['Стд. откл.'] = results.mean(axis=1), results.std(axis=1)
    print(results.sort_values('Среднее', ascending=False).round(5).to_string())
    best = results['Среднее'].idxmax()
    print('Выбранная модель —', best)
    model = clone(pipes[best]).fit(X_dev, y_dev)
    s = scores(model, X_val)
    labels = (s >= 0.5).astype(int)
    pr, rc, _ = precision_recall_curve(y_val, s)
    metrics = {'ROC-AUC': roc_auc_score(y_val, s), 'PR-AUC': auc(rc, pr),
               'Precision': precision_score(y_val, labels, zero_division=0),
               'Recall': recall_score(y_val, labels, zero_division=0),
               'F1': f1_score(y_val, labels, zero_division=0)}
    print(pd.DataFrame([metrics], index=[best]).round(5))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    RocCurveDisplay.from_predictions(y_val, s, ax=ax[0], name='Контроль')
    ax[0].plot([0, 1], [0, 1], '--', color='gray')
    ax[0].set_title('ROC')
    ax[1].plot(rc, pr, label=f"PR-AUC = {metrics['PR-AUC']:.4f}")
    ax[1].axhline(y_val.mean(), color='gray', ls='--', label='Доля класса 1')
    ax[1].set(xlabel='Recall', ylabel='Precision', title='Precision–Recall')
    ax[1].legend()
    ConfusionMatrixDisplay.from_predictions(y_val, labels, ax=ax[2], cmap='Blues', colorbar=False)
    ax[2].set(title='Матрица ошибок', xlabel='Прогноз', ylabel='Факт')
    plt.tight_layout()
    fig.savefig(BASE / 'metrics.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"На контроле ROC-AUC = {metrics['ROC-AUC']:.5f}. Разница с 0,90 равна {metrics['ROC-AUC']-0.9:+.5f}.")
    print('Ложных одобрений', ((labels == 1) & (y_val == 0)).sum(),
          'Пропущенных одобрений', ((labels == 0) & (y_val == 1)).sum())

    final = clone(pipes[best]).fit(X, y)
    pred = scores(final, X_test)
    assert np.isfinite(pred).all()
    if not hasattr(final, 'predict_proba'):
        pred = 1 / (1 + np.exp(-np.clip(pred, -35, 35)))

    submission = example[['ID']].copy()
    assert submission.ID.is_unique and submission.ID.notna().all()
    if 'ID' in test:
        assert test.ID.is_unique and set(test.ID) == set(submission.ID)
        submission[target] = submission.ID.map(pd.Series(pred, index=test.ID))
    else:
        submission[target] = pred
    assert submission[target].between(0, 1).all()

    submission.to_csv(BASE / 'submission.csv', index=False)
    check = pd.read_csv(BASE / 'submission.csv')
    assert check.shape == example.shape and check.ID.equals(example.ID)
    print(check.head())
    print('Сохранено строк', len(check))


if __name__ == "__main__":
    with threadpool_limits(limits={"blas": 1, "openmp": 2}):
        main()
