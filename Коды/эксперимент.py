"""Обучение сети RBF и сравнение с прогнозами Нейросимулятора 5"""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


FEATURES = ['year', 'latitude', 'longitude', 'attached_garage_mentioned']
TARGET = 'cost_usd'
RBF = 'rbf_prediction_usd'
SIMULATOR = 'simulator_usd'
SEED = 42
USD_SCALE = 100_000


def split_data(data):
    #одни и те же округлённые координаты целиком относятся к одной выборке
    groups = data.groupby(['latitude', 'longitude']).ngroup()
    splitter = GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED)
    train_idx, rest_idx = next(splitter.split(data, groups=groups))
    splitter = GroupShuffleSplit(n_splits=1, test_size=.50, random_state=SEED)
    val_idx, test_idx = next(splitter.split(data.iloc[rest_idx], groups=groups.iloc[rest_idx]))
    train = data.iloc[train_idx].copy()
    q1, q3 = train[TARGET].quantile([.25, .75])
    #отбор очень необычных стоимостей применяется только к обучающим строкам
    iqr = q3 - q1
    train = train.loc[train[TARGET].between(q1 - 3 * iqr, q3 + 3 * iqr)].copy()
    location = train.groupby(['latitude', 'longitude']).size().idxmax()
    rows = [(year, *location, garage) for garage in (0, 1) for year in range(2006, 2018)]
    return {'train': train, 'validation': data.iloc[rest_idx[val_idx]].copy(),
            'test': data.iloc[rest_idx[test_idx]].copy(), 'scenario': pd.DataFrame(rows, columns=FEATURES)}


def write_simulator_inputs(splits, output):
    for label in ('train', 'validation', 'test'):
        frame = splits[label][[*FEATURES, TARGET]].copy()
        frame.columns = ['X1', 'X2', 'X3', 'X4', 'D1']
        frame.to_excel(output / f'нейросимулятор_{label}.xlsx', index=False)
    scenario = splits['scenario'][FEATURES].copy()
    scenario.columns = ['X1', 'X2', 'X3', 'X4']
    scenario.to_excel(output / 'нейросимулятор_сценарии.xlsx', index=False)
    #техническая колонка D1 для сценариев нужна программе при общей выгрузке, её значения не входят ни в обучение сети, ни в расчёт ошибок
    combined = pd.concat([splits['validation'], splits['test'], splits['scenario'].assign(
        cost_usd=300_000 + 1_000 * np.arange(len(scenario)))], ignore_index=True)
    combined.columns = ['X1', 'X2', 'X3', 'X4', 'D1']
    combined.to_excel(output / 'нейросимулятор_общая_проверка.xlsx', index=False)


def errors(actual, forecast):
    difference = np.asarray(forecast) - np.asarray(actual)
    return {'MAE': float(np.abs(difference).mean()), 'RMSE': float(np.sqrt((difference ** 2).mean()))}


class RBFNetwork:
    """Один слой радиально-базисных нейронов и линейный выход"""

    def __init__(self, neurons, width_factor):
        self.neurons = neurons
        self.width_factor = width_factor

    def features(self, inputs):
        distances = euclidean_distances(inputs, self.centers, squared=True)
        return np.exp(-distances / (2 * self.width ** 2))

    def fit(self, inputs, targets):
        #центры групп определяются из обучения, а выход подбирается линейной регрессией
        self.centers = KMeans(n_clusters=self.neurons, n_init=5, random_state=SEED).fit(inputs).cluster_centers_
        distances = euclidean_distances(self.centers)
        self.width = self.width_factor * np.median(distances[np.triu_indices(len(distances), k=1)])
        self.output = Ridge(alpha=.1).fit(self.features(inputs), targets / USD_SCALE)

    def predict(self, inputs):
        return np.maximum(0, self.output.predict(self.features(inputs)) * USD_SCALE)


def train_rbf(splits):
    scaler = StandardScaler().fit(splits['train'][FEATURES])
    x_train = scaler.transform(splits['train'][FEATURES])
    x_validation = scaler.transform(splits['validation'][FEATURES])
    trials = []
    models = []
    with threadpool_limits(limits=1):
        for neurons in (12, 24, 48):
            for width in (.4, .8):
                model = RBFNetwork(neurons, width)
                model.fit(x_train, splits['train'][TARGET])
                measurement = errors(splits['validation'][TARGET], model.predict(x_validation))
                trials.append({'neurons': neurons, 'width_factor': width, **measurement})
                models.append(model)
        #выбираем настройки только по валидации, не просматривая ошибки на тесте
        best_index = min(range(len(trials)), key=lambda index: trials[index]['MAE'])
        for label in ('validation', 'test', 'scenario'):
            frame = splits[label]
            frame[RBF] = models[best_index].predict(scaler.transform(frame[FEATURES]))
    return pd.DataFrame(trials), trials[best_index]


def read_simulator_export(path, splits):
    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        rows = list(workbook.active.values)
    finally:
        workbook.close()
    if tuple(rows[0][:7]) != ('X1', 'X2', 'X3', 'X4', 'D1', 'Y1', 'E1'):
        raise ValueError('Ожидается выгрузка вкладки «Проверка» с колонками X1–X4, D1, Y1 и E1.')
    expected_count = sum(len(splits[k]) for k in ('validation', 'test', 'scenario'))
    if len(rows) - 1 != expected_count:
        raise ValueError(f'В выгрузке {len(rows) - 1} строк. Ожидалось {expected_count}.')
    matrix = np.array([row[:7] for row in rows[1:]], dtype=float)
    start = 0
    for label in ('validation', 'test', 'scenario'):
        frame = splits[label]
        selected = matrix[start:start + len(frame)]
        if not np.allclose(selected[:, :4], frame[FEATURES].to_numpy(), rtol=0, atol=1e-8):
            raise ValueError(f'Порядок входных строк в выгрузке отличается от выборки {label}.')
        if not np.isfinite(selected[:, 5]).all():
            raise ValueError(f'В выборке {label} есть отсутствующие прогнозы.')
        if label != 'scenario':
            if not np.array_equal(selected[:, 4], frame[TARGET].to_numpy()):
                raise ValueError(f'Целевые значения в выгрузке отличаются от выборки {label}.')
            if not np.allclose(np.abs(selected[:, 4] - selected[:, 5]), selected[:, 6], rtol=0, atol=.001):
                raise ValueError(f'Расчёт ошибки в выгрузке не сходится для выборки {label}.')
        frame[SIMULATOR] = selected[:, 5]
        start += len(frame)


def read_simulator_model(path, splits):
    project = ET.parse(path).getroot()
    scale = project.find("DataProcessor/DataProcessor[@Type='LinearScale']")
    weights = project.find("TrainStatus/Array[@Name='Weigths']")
    input_layer = project.find("NetStruct/Layer[@Name='Input']")
    hidden_layer = project.find('NetStruct/HiddenLayers/Layer')
    output_layer = project.find("NetStruct/Layer[@Name='Output']")
    if (scale is None or weights is None or len(scale) != 5 or len(weights) != 49
            or any(layer is None for layer in (input_layer, hidden_layer, output_layer))
            or [(layer.get('Size'), layer.find('ActivationFunction').get('Type'))
                for layer in (input_layer, hidden_layer, output_layer)]
                != [('4', 'ActivationLinear'), ('8', 'ActivationTANH'), ('1', 'ActivationLinear')]):
        raise ValueError('Ожидается сохранённая модель из статьи с четырьмя входами, восьмью нейронами и одним выходом.')
    ordered = sorted(weights, key=lambda node: int(node.get('Index')))
    w = np.array([float(node.get('Value')) for node in ordered])
    c, d = np.array([[float(node.get('C')), float(node.get('D'))] for node in scale]).T
    hidden = w[9:].reshape(8, 5)
    max_difference = 0.
    for label in ('validation', 'test', 'scenario'):
        frame = splits[label]
        inputs = frame[FEATURES].to_numpy() * d[:4] - c[:4]
        scaled = np.tanh(inputs @ hidden[:, :4].T + hidden[:, 4]) @ w[:8] + w[8]
        prediction = (scaled + c[4]) / d[4]
        if SIMULATOR in frame:
            max_difference = max(max_difference, float(np.max(np.abs(frame[SIMULATOR] - prediction))))
            if max_difference > .01:
                raise ValueError('Выгруженные прогнозы отличаются от расчёта по сохранённой сети больше чем на цент.')
        else:
            frame[SIMULATOR] = prediction
    history = project.find('ErrorGraphData')
    if history is None:
        return max_difference, None
    points = []
    for series in history:
        points.extend((series.get('Id'), int(p.get('X')), float(p.get('Y'))) for p in series)
    return max_difference, pd.DataFrame(points, columns=['series', 'iteration', 'error'])


def run(data_path, output, export=None, model=None):
    splits = split_data(pd.read_csv(data_path)[[*FEATURES, TARGET]])
    output.mkdir(parents=True, exist_ok=True)
    write_simulator_inputs(splits, output)
    trials, best = train_rbf(splits)
    trials.to_csv(output / 'настройки_rbf.csv', index=False)
    summary = {'sample_counts': {label: len(frame) for label, frame in splits.items()},
            'rbf_settings': best}
    if export is not None:
        read_simulator_export(export, splits)
    if model is not None:
        difference, learning_history = read_simulator_model(model, splits)
        if export is not None:
            summary['maximum_saved_model_export_difference_usd'] = difference
        if learning_history is not None:
            learning_history.to_csv(output / 'обучение_нейросимулятора.csv', index=False)
    for label in ('validation', 'test', 'scenario'):
        frame = splits[label]
        predictions = frame.reset_index(drop=True).copy()
        predictions.insert(0, 'example', np.arange(1, len(predictions) + 1))
        predictions.to_csv(output / f'прогнозы_{label}.csv', index=False)
        if label != 'scenario':
            summary[label] = {key: errors(frame[TARGET], frame[key]) for key in (RBF, SIMULATOR) if key in frame}
    test = splits['test']
    summary['median_baseline_test'] = errors(test[TARGET], splits['train'][TARGET].median())
    valid_location = test.latitude.between(-90, 90) & test.longitude.between(-180, 180)
    summary['invalid_test_coordinates'] = int((~valid_location).sum())
    if valid_location.any():
        regular = test.loc[valid_location]
        summary['test_without_invalid_coordinates'] = {
            key: errors(regular[TARGET], regular[key]) for key in (RBF, SIMULATOR) if key in regular}
    (output / 'итоги.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('данные', type=Path, help='Подготовленный CSV «дома_сиэтла.csv»')
    parser.add_argument('--выгрузка', type=Path, help='Выгрузка общей проверки из Нейросимулятора 5 (.xlsx)')
    parser.add_argument('--модель', type=Path, help='Обученная модель Нейросимулятора 5 (.np4)')
    parser.add_argument('--результаты', type=Path, default=Path('результаты'), help='Папка для выходных файлов')
    args = parser.parse_args()
    run(args.данные, args.результаты, args.выгрузка, args.модель)
