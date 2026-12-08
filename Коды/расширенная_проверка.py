"""Пересчёт ошибок, сравнение с аналогами и проверка по участкам."""

import argparse
import csv
import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook


MODELS = ('Медиана обучения', 'Метод аналогов', 'Нейросимулятор 5', 'RBF')
FEATURES = ('year', 'latitude', 'longitude', 'attached_garage_mentioned', 'cost_usd')


def rows_from_csv(data):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
    return np.array([[float(row[key]) for key in FEATURES] for row in reader])


def archived_data(path):
    """Восстанавливает порядок строк и прогнозы двух сетей из книги эксперимента."""
    if path.is_dir():
        data = rows_from_csv((path / 'дома_сиэтла.csv').read_bytes())
        workbook_path = path / 'Сравнение моделей и графики.xlsx'
        if not workbook_path.is_file():
            workbook_path = path / 'Данные' / workbook_path.name
        workbook_bytes = workbook_path.read_bytes()
    else:
        with ZipFile(path) as archive:
            names = archive.namelist()
            data = rows_from_csv(archive.read(next(n for n in names if Path(n).name == 'дома_сиэтла.csv')))
            workbook_bytes = archive.read(next(n for n in names if Path(n).name == 'Сравнение моделей и графики.xlsx'))
    workbook = load_workbook(io.BytesIO(workbook_bytes), read_only=True, data_only=True)
    try:
        splits = {}
        for sheet in ('Валидация', 'Тест'):
            splits[sheet] = np.array([row[1:9] for row in workbook[sheet].iter_rows(
                min_row=7, max_col=9, values_only=True) if isinstance(row[1], int)], dtype=float)
        scenarios = np.array([row[1:6] for row in workbook['Сценарии'].iter_rows(
            min_row=8, max_row=19, max_col=6, values_only=True)], dtype=float)
    finally:
        workbook.close()
    return data, splits, scenarios


def training_data(project):
    training = []
    for row in project.findall("DataSet[@Name='TrainData']/DataRow"):
        values = [float(node.get('Value')) for node in row.findall("Array[@Name='Input']/Data")]
        target = float(row.find("Array[@Name='Ideal']/Data").get('Value'))
        training.append([*values, target])
    return np.array(training)


def simulator_forecasts(project, features):
    #масштаб, порядок весов и функция активации совпадают с настройками сети 4–8–1
    settings = project.find("DataProcessor/DataProcessor[@Type='LinearScale']")
    c, d = np.array([[float(x.get('C')), float(x.get('D'))] for x in settings]).T
    weights = np.array([float(w.get('Value')) for w in project.findall('TrainStatus/Array/Data')])
    hidden = weights[9:].reshape(8, 5)
    scaled = features * d[:4] - c[:4]
    estimate = np.tanh(scaled @ hidden[:, :4].T + hidden[:, 4]) @ weights[:8] + weights[8]
    return (estimate + c[4]) / d[4]


def valid_coordinates(features):
    return (np.abs(features[:, 1]) <= 90) & (np.abs(features[:, 2]) <= 180)


def comparable_costs(train, features):
    #разницы берём в годах и приближённых километрах на широте Сиэтла, несовпадение отметок о гараже даёт единицу в последнем слагаемом
    scale = np.array([1., 111., 111. * np.cos(np.deg2rad(47.6)), 1.])
    distances = np.sum(((features[:, None, :] - train[None, :, :4]) * scale) ** 2, axis=2)
    nearest = np.argsort(distances, axis=1, kind='stable')[:, :30]
    return {k: np.median(train[nearest[:, :k], 4], axis=1) for k in (5, 15, 30)}


def scores(actual, forecast):
    e = np.asarray(forecast) - actual
    return {'mae': float(np.abs(e).mean()), 'rmse': float(np.sqrt((e ** 2).mean())),
            'r2': float(1 - (e ** 2).sum() / np.square(actual - actual.mean()).sum()),
            'bias': float(e.mean())}


def group_results(rows, forecasts):
    actual = rows[:, 5]
    _, groups = np.unique(rows[:, 2:4], axis=0, return_inverse=True)
    counts = np.bincount(groups)
    residuals = np.abs(forecasts - actual[:, None])
    #сначала считаем среднюю ошибку внутри участка, затем даём участкам равный вес
    per_group = np.array([np.bincount(groups, weights=col)/counts for col in residuals.T])
    diffs = np.bincount(groups, weights=residuals[:, 2] - residuals[:, 3])
    sampled = np.random.default_rng(42).integers(0, len(counts), size=(5000, len(counts)))
    paired_samples = diffs[sampled].sum(axis=1)/counts[sampled].sum(axis=1)
    return {'count': len(counts), 'macro_mae': dict(zip(MODELS, per_group.mean(axis=1).tolist(), strict=True)),
            'paired_mae_ci': np.quantile(paired_samples, (.025, .975)).tolist()}


def main(archive, model, output):
    data, rows, scenarios = archived_data(archive)
    project = ET.parse(model).getroot()
    train = training_data(project)
    validation, test = rows['Валидация'], rows['Тест']
    assert (len(data), len(train), len(validation), len(test)) == (5760, 3882, 907, 945)
    assert set(map(tuple, np.vstack((train, validation[:, 1:6], test[:, 1:6])))).issubset(set(map(tuple, data)))
    districts = [set(map(tuple, part[:, start:start+2]))
                for part, start in ((train, 1), (validation, 2), (test, 2))]
    assert not (districts[0] & districts[1] or districts[0] & districts[2] or districts[1] & districts[2])
    #выбираем число аналогов на валидации, а тестовые строки используем для итоговой оценки
    alternative_validation = comparable_costs(train, validation[:, 1:5])
    settings = {k: scores(validation[:, 5], p)['mae'] for k, p in alternative_validation.items()}
    k = min(settings, key=settings.get)
    np.testing.assert_allclose(simulator_forecasts(project, test[:, 1:5]), test[:, 6], atol=.01, rtol=0)
    np.testing.assert_allclose(simulator_forecasts(project, validation[:, 1:5]), validation[:, 6], atol=.01, rtol=0)
    median = float(np.median(train[:, 4]))
    predictions = np.column_stack((np.full(len(test), median), comparable_costs(train, test[:, 1:5])[k], test[:, 6:8]))
    full_scores = {key: scores(test[:, 5], x) for key, x in zip(MODELS, predictions.T, strict=True)}
    clean = valid_coordinates(test[:, 1:5])
    q1, q3 = np.quantile(train[:, 4], [.25, .75])
    bins = np.digitize(test[:, 5], [q1, q3], right=True)
    bands = []
    for position in range(3):
        inside = bins == position
        bands.append({'count': int(inside.sum()), 'scores': {
            name: scores(test[inside, 5], pred[inside])
            for name, pred in zip(MODELS, predictions.T, strict=True)}})
    scenario_site = [47.67, -122.38]
    scenario_support = train[np.all(train[:, 1:3] == scenario_site, axis=1)]
    summary = {'sample_counts': [len(data), len(train), len(validation), len(test)],
            'validation_analogs': settings, 'k': k, 'train_median': median,
            'test': full_scores, 'test_valid_coordinates': {name: scores(test[clean, 5], p[clean])
                for name, p in zip(MODELS, predictions.T, strict=True)},
            'invalid_coordinates': [int((~valid_coordinates(a)).sum()) for a in (train, validation[:, 1:5], test[:, 1:5])],
            'by_location': group_results(test[clean], predictions[clean]),
            'band_limits': [float(q1), float(q3)], 'bands': bands,
            'scenario_site': scenario_site, 'scenario_support': len(scenario_support),
            'scenarios': scenarios.tolist(),

            'test_chart_examples': [int(i) for i in np.random.default_rng(42).choice(945, 14, replace=False)[:6]+1],
            'selected_examples': [test[i-1].tolist() for i in (84, 411)]}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'расширенная_проверка.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output / 'прогнозы_для_расширенной_проверки.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Номер примера','Год заявки','Широта','Долгота','Гараж','Оценка в разрешении, долл. США',*MODELS])
        writer.writerows(np.column_stack((test[:, :6], predictions)))
    print(json.dumps({key: value for key, value in summary.items() if key != 'scenarios'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Папка с CSV и книгой Excel или исходный ZIP')
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.archive, args.model, args.output)
