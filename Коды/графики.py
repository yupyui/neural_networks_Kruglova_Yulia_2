"""Построение трёх рисунков по результатам двух сетей."""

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


def build_article(directory, output):
    """Строит три рисунка по сохранённым прогнозам из последней версии статьи."""
    if (directory / 'Данные').is_dir():
        directory = directory / 'Данные'
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((directory / 'расширенная_проверка.json').read_text(encoding='utf-8'))
    test = pd.read_csv(directory / 'прогнозы_для_расширенной_проверки.csv').set_index('Номер примера')
    actual = 'Оценка в разрешении, долл. США'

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
                                            ('Трансформер', 'Трансформер', GREEN))):
        examples.bar(np.arange(6) + (i - 1) * .22, selected[name] / 1000, width=.18, label=label, color=color)
    examples.set_xticks(np.arange(6), [str(int(i)) for i in selected.index])
    examples.set(title='а) Оценки и прогнозы по шести домам', xlabel='Номер примера в тестовой выборке',
                ylabel='тыс. долл. США', ylim=(0, 700))
    for i, (name, color) in enumerate((('Нейросимулятор 5', BLUE), ('Трансформер', GREEN))):
        errors = [band['scores'][name]['mae'] / 1000 for band in summary['bands']]
        bands.bar(np.arange(3) + (i - .5) * .25, errors, width=.23, label=name, color=color)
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
    series = (scenarios[:, [1, 3]], scenarios[:, [2, 4]])
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 3.45), layout='constrained')
    for axis, title, values in zip(axes, ('а) Нейросимулятор 5', 'б) Трансформер'), series, strict=True):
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
    build_article(args.папка, args.выход)
