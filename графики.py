"""Построение диаграмм для статьи из файлов, записанных экспериментом."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from эксперимент import RBF, SEED, SIMULATOR, TARGET


BLUE = '#165674'
ORANGE = '#C36C27'
GRAY = '#687885'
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('папка', type=Path, nargs='?', default=Path('результаты'), help='Папка результатов эксперимента')
    build(parser.parse_args().папка)
