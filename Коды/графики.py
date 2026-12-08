"""Построение рисунков статьи или диаграмм исходного сравнения двух сетей."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = '#165674'
ORANGE = '#C36C27'
GRAY = '#687885'
ANALOG = '#A5A9AE'
GREEN = '#287A63'
LEGEND = {'frameon': False, 'fontsize': 9, 'handlelength': 1.65}


def style(*axes):
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
        axis.spines[['left', 'bottom']].set_color('#95A6B1')
        axis.tick_params(length=3, color='#95A6B1', labelcolor='#233542')
        axis.grid(axis='y', color='#E5EBEF', linewidth=.75)
        axis.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=270, facecolor='white')
    plt.close(fig)


def training(history, path):
    fig, axis = plt.subplots(figsize=(6.55, 1.68), layout='constrained')
    for identity, color, label in (('TrainError', BLUE, 'Обучающая выборка'),
                                ('TestError', ORANGE, 'Проверочная выборка')):
        points = history.loc[history.series.eq(identity)]
        axis.plot(points.iteration, points.error, color=color, lw=1.55, label=label)
    axis.set(xlabel='Итерация', ylabel='Ошибка программы', xlim=(1, 300),
            xticks=[1, 50, 100, 150, 200, 250, 300])
    axis.legend(loc='upper right', ncols=2, **LEGEND)
    style(axis)
    save(fig, path)


def comparison(test, test_errors, path):
    from эксперимент import RBF, SEED, SIMULATOR, TARGET

    fig, (examples, summary) = plt.subplots(1, 2, figsize=(6.55, 2.26), layout='constrained',
                                            gridspec_kw={'width_ratios': [1.32, 1]})
    indices = np.random.default_rng(SEED).choice(len(test), 14, replace=False)[:6]
    selected = test.iloc[indices]
    x = np.arange(len(selected))
    for key, color, label, offset in (
        (TARGET, GRAY, 'Оценка в разрешении', -.25), (SIMULATOR, BLUE, 'Нейросимулятор 5', 0),
        (RBF, ORANGE, 'Сеть RBF', .25),
    ):
        examples.bar(x + offset, selected[key] / 1000, width=.23, color=color, label=label)
    examples.set(title='а) Оценки и прогнозы по шести домам', ylabel='Стоимость, тыс. долл. США',
                xlabel='Номер примера в тестовой выборке', ylim=(0, 900))
    examples.set_xticks(x, selected.example.astype(str).tolist())
    examples.legend(loc='upper left', **LEGEND)
    for key, color, offset in ((SIMULATOR, BLUE, -.21), (RBF, ORANGE, .21)):
        values = [test_errors[key][metric] / 1000 for metric in ('MAE', 'RMSE')]
        bars = summary.bar([offset, 1 + offset], values, width=.32, color=color)
        summary.bar_label(bars, labels=[f'{v:.2f}'.replace('.', ',') for v in values], padding=3, fontsize=8.5)
    summary.set(title=f'б) Ошибки по всем {len(test)} домам', ylabel='Ошибка, тыс. долл. США',
                ylim=(0, 138), xlim=(-.48, 1.48))
    summary.set_xticks([0, 1], ['MAE', 'RMSE'])
    style(examples, summary)
    save(fig, path)


def scenarios(rows, path):
    from эксперимент import RBF, SIMULATOR

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.55, 2.2), layout='constrained')
    for axis, key, title in zip(axes, (SIMULATOR, RBF), ('а) Нейросимулятор 5', 'б) Сеть RBF'), strict=True):
        for garage, color, marker, label in ((0, BLUE, 'o', 'Гараж не указан'),
                                            (1, ORANGE, 's', 'Гараж указан')):
            data = rows.loc[rows.attached_garage_mentioned.eq(garage)].sort_values('year')
            axis.plot(data.year, data[key] / 1000, color=color, marker=marker, ms=3, lw=1.6, label=label)
        axis.set(title=title, xlabel='Год подачи заявки', ylim=(225, 455),
                xticks=[2006, 2008, 2010, 2012, 2014, 2017])
        axis.legend(loc='upper left', **LEGEND)
    axes[0].set_ylabel('Прогноз, тыс. долл. США')
    style(*axes)
    save(fig, path)


def build(directory):
    from эксперимент import SIMULATOR

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.1})
    test = pd.read_csv(directory / 'прогнозы_test.csv')
    if SIMULATOR not in test:
        raise ValueError('Пересчитайте эксперимент со сравнением сетей: передайте --выгрузка или --модель.')
    summary = json.loads((directory / 'итоги.json').read_text(encoding='utf-8'))
    comparison(test, summary['test'], directory / 'сравнение_моделей.png')
    scenarios(pd.read_csv(directory / 'прогнозы_scenario.csv'), directory / 'прогнозы_по_годам.png')
    history = directory / 'обучение_нейросимулятора.csv'
    if history.exists():
        training(pd.read_csv(history), directory / 'обучение_и_валидация.png')


def build_article(directory, output):
    """Строит три рисунка по сохранённым прогнозам из последней версии статьи."""
    if (directory / 'Данные').is_dir():
        directory = directory / 'Данные'
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((directory / 'расширенная_проверка.json').read_text(encoding='utf-8'))
    transformer = json.loads((directory / 'трансформер_результаты.json').read_text(encoding='utf-8'))
    test = pd.read_csv(directory / 'прогнозы_для_расширенной_проверки.csv').set_index('Номер примера')
    forecast = pd.read_csv(directory / 'трансформер_прогнозы.csv').set_index('Номер примера')
    actual = 'Оценка в разрешении, долл. США'
    if not test.index.equals(forecast.index) or not np.array_equal(test[actual], forecast[actual]):
        raise ValueError('Тестовые строки и оценки в двух файлах прогнозов должны совпадать.')
    test['Трансформер'] = forecast['Трансформер, долл. США']

    #риисунок 1 берёт внутреннюю кривую ошибки непосредственно из сохранённого проекта
    model_path = directory / 'нейросимулятор_5_обученная_модель.np4'
    if not model_path.is_file():
        model_path = directory / 'Нейросимулятор 5 — обученная модель.np4'
    root = ET.parse(model_path).getroot()
    history = pd.DataFrame(((series.get('Id'), int(p.get('X')), float(p.get('Y')))
                            for series in root.find('ErrorGraphData') for p in series),
                        columns=['series', 'iteration', 'error'])
    training(history, output / 'рисунок_1_обучение.png')

    #для рисунка 2 берём те же шесть номеров и те же ценовые группы, что в статье
    fig, (examples, bands) = plt.subplots(1, 2, figsize=(11.2, 4), layout='constrained')
    selected = test.loc[summary['test_chart_examples']]
    for i, (name, label, color) in enumerate(((actual, 'Оценка', GRAY), ('Нейросимулятор 5', 'Нейросимулятор 5', BLUE),
                                            ('RBF', 'RBF', ORANGE), ('Трансформер', 'Трансформер', GREEN))):
        examples.bar(np.arange(6) + (i - 1.5) * .19, selected[name] / 1000, width=.18, label=label, color=color)
    examples.set_xticks(np.arange(6), [str(int(i)) for i in selected.index])
    examples.set(title='а) Оценки и прогнозы по шести домам', xlabel='Номер примера в тестовой выборке',
                ylabel='тыс. долл. США', ylim=(0, 700))
    model_names = ['Медиана обучения', 'Метод аналогов', 'Нейросимулятор 5', 'RBF', 'Трансформер']
    for i, (name, color) in enumerate(zip(model_names, (GRAY, ANALOG, BLUE, ORANGE, GREEN), strict=True)):
        errors = transformer['band_scores'] if name == 'Трансформер' else [b['scores'][name] for b in summary['bands']]
        bands.bar(np.arange(3) + (i - 2) * .16, [e['mae'] / 1000 for e in errors], width=.15, label=name, color=color)
    bands.set_xticks(np.arange(3), ['До 226,4', '226,4–386,3', 'Свыше 386,3'])
    bands.set(title='б) Средняя абсолютная ошибка по группам', xlabel='Оценка в разрешении, тыс. долл. США',
            ylabel='тыс. долл. США', ylim=(0, 200))
    for axis in (examples, bands):
        axis.legend(ncols=2, loc='upper left', **LEGEND)
    style(examples, bands)
    save(fig, output / 'рисунок_2_проверка.png')

    #в каждом сценарии меняется только год. Две линии соответствуют двум отметкам о гараже.
    scenarios = np.asarray(summary['scenarios'])
    periods = scenarios[:, 0].astype(int)
    scenario_transformer = pd.read_csv(directory / 'трансформер_сценарии.csv').set_index(['Год', 'Отметка о гараже'])
    tr_values = scenario_transformer['Трансформер, долл. США']
    series = (scenarios[:, [1, 3]], scenarios[:, [2, 4]],
            np.array([[tr_values.loc[(year, garage)] for garage in (0, 1)] for year in periods]))
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11.2, 3.5), layout='constrained')
    for axis, title, values in zip(axes, ('а) Нейросимулятор 5', 'б) Сеть RBF', 'в) Трансформер'), series, strict=True):
        for i, (label, color) in enumerate((('Гараж не указан', BLUE), ('Гараж указан', ORANGE))):
            axis.plot(periods, values[:, i] / 1000, color=color, marker='o', label=label)
        axis.set(title=title, xlabel='Год подачи заявки', ylim=(150, 500), xticks=[2006, 2011, 2017])
        axis.legend(loc='upper left', **LEGEND)
    axes[0].set_ylabel('тыс. долл. США')
    style(*axes)
    save(fig, output / 'рисунок_3_сценарии.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('папка', type=Path, nargs='?', default=Path('результаты'), help='Папка результатов эксперимента')
    parser.add_argument('--статья', action='store_true', help='Построить рисунки последней статьи')
    parser.add_argument('--выход', type=Path, default=Path('рисунки'), help='Куда сохранить рисунки статьи')
    args = parser.parse_args()
    if args.статья:
        build_article(args.папка, args.выход)
    else:
        build(args.папка)
