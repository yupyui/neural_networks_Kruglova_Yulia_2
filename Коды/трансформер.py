"""Обучение табличного трансформера и выгрузка прогнозов для отчёта."""

import argparse
import csv
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

from расширенная_проверка import archived_data, scores, training_data, valid_coordinates


def norm(x):
    """Нормализация каждого вектора признака внутри блока внимания."""
    centered = x - x.mean(axis=-1, keepdims=True)
    inverse = 1 / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + 1e-5)
    return centered * inverse, inverse


def norm_back(dy, y, inverse):
    return inverse * (dy - dy.mean(axis=-1, keepdims=True) - y * np.mean(dy*y, axis=-1, keepdims=True))


def linear_grad(x, y):
    return x.reshape(-1, x.shape[-1]).T @ y.reshape(-1, y.shape[-1])


class Transformer:
    """Один блок внимания для четырёх признаков и линейный прогноз стоимости."""
    def __init__(self, size, rng):
        def matrix(rows, columns):
            return rng.normal(0, .6/np.sqrt(rows), (rows, columns))
        self.weights = {
            'feature': rng.normal(0, .4, (4, size)), 'embedding': rng.normal(0, .4, (4,size)),
            'q': matrix(size,size), 'k': matrix(size,size), 'v': matrix(size,size),
            'o': matrix(size,size), 'ff1': matrix(size,2*size), 'fb1': np.zeros(2*size),
            'ff2': matrix(2*size,size), 'fb2': np.zeros(size),
            'prediction': matrix(4*size,1), 'bias': np.zeros(1),
        }
        self.factor = 1/np.sqrt(size)

    def evaluate(self, x, target=None):
        p = self.weights
        #каждый числовой признак получает свой вектор. Матрица внимания 4х4 показывает, как признаки одной заявки учитывают друг друга
        values = x[...,None]
        tokens = values * p['feature'] + p['embedding']
        t, ti = norm(tokens)
        q, k, v = (t @ p[name] for name in ('q','k','v'))
        logits = q @ k.swapaxes(-1,-2) * self.factor
        a = np.exp(logits - logits.max(axis=-1, keepdims=True))
        a /= a.sum(axis=-1, keepdims=True)
        context = a @ v
        hidden = tokens + context @ p['o']
        z, zi = norm(hidden)
        h = z @ p['ff1'] + p['fb1']
        relu = np.maximum(0,h)
        combined = hidden + relu @ p['ff2'] + p['fb2']
        flat = combined.reshape(len(x), -1)
        forecast = (flat @ p['prediction'] + p['bias']).ravel()
        if target is None:
            return forecast

        #градиент сглаженной абсолютной ошибкию, для крупных промахов он ограничен
        err = forecast-target
        g = (np.clip(err/.5,-1,1)/len(x))[:,None]
        gradients = {'prediction': flat.T @ g, 'bias': g.sum(axis=0)}
        d_combined = (g @ p['prediction'].T).reshape(combined.shape)
        gradients['ff2'] = linear_grad(relu,d_combined)
        gradients['fb2'] = d_combined.sum(axis=(0,1))
        d_relu = (d_combined @ p['ff2'].T) * (h>0)
        gradients['ff1'] = linear_grad(z,d_relu)
        gradients['fb1'] = d_relu.sum(axis=(0,1))
        d_hidden = d_combined + norm_back(d_relu @ p['ff1'].T,z,zi)
        gradients['o'] = linear_grad(context,d_hidden)
        d_context = d_hidden @ p['o'].T
        d_attn = d_context @ v.swapaxes(-1,-2)
        d_logits = a * (d_attn - (d_attn*a).sum(axis=-1,keepdims=True)) * self.factor
        branches = (d_logits @ k, d_logits.swapaxes(-1,-2) @ q,
                    a.swapaxes(-1,-2) @ d_context)
        d_t = np.zeros_like(t)
        for name,branch in zip(('q','k','v'),branches,strict=True):
            gradients[name] = linear_grad(t,branch)
            d_t += branch @ p[name].T
        d_tokens = d_hidden + norm_back(d_t,t,ti)
        gradients['feature'] = (d_tokens*values).sum(axis=0)
        gradients['embedding'] = d_tokens.sum(axis=0)
        return forecast, gradients


def fit(train_x, train_y, valid_x, valid_y, size, seed):
    """Обновляет веса по обучению, сохраняет эпоху с лучшей ошибкой на валидации."""
    rng = np.random.default_rng(seed)
    model = Transformer(size,rng)
    one = {k:np.zeros_like(v) for k,v in model.weights.items()}
    two = {k:np.zeros_like(v) for k,v in model.weights.items()}
    step = 0
    best = None
    curve = []
    for epoch in range(1,151):
        order = rng.permutation(len(train_x))
        for start in range(0,len(order),128):
            batch = order[start:start+128]
            _, grad = model.evaluate(train_x[batch],train_y[batch])
            step += 1
            gain = .0015 * np.sqrt(1-.999**step)/(1-.9**step)
            for name,w in model.weights.items():
                g = grad[name]
                m,s = one[name],two[name]
                m *= .9
                m += .1*g
                s *= .999
                s += .001*g*g
                w -= gain*m/(np.sqrt(s)+1e-8)
        error = float(np.mean(np.abs(model.evaluate(valid_x)-valid_y))*1e5)
        curve.append(error)
        if best is None or error < best[0]:
            best = (error,epoch,{k:v.copy() for k,v in model.weights.items()})
        if epoch-best[1]>=20:
            break
    model.weights = best[2]
    return model, best[:2], curve


def main(folder,model_path,output):
    _, splits, scenarios = archived_data(folder)
    train = training_data(ET.parse(model_path).getroot())
    validation, test = splits['Валидация'],splits['Тест']
    #масштаб для всех выборок определяется исключительно по обучающим строкам
    center = np.median(train[:,:4],axis=0)
    low,high = np.quantile(train[:,:4],[.25,.75],axis=0)
    width = high-low
    width[width<=0] = 1
    def encode(data):
        return np.clip((data-center)/width,-6,6)
    target_center = np.median(train[:,4])
    train_y = (train[:,4]-target_center)/1e5
    val_y = (validation[:,5]-target_center)/1e5
    trials = []
    best = None
    for size in (8,16):
        m,result,curve = fit(encode(train[:,:4]),train_y,encode(validation[:,1:5]),val_y,size,42)
        item = {'size':size,'val_mae':result[0],'epoch':result[1],'curve':curve}
        trials.append(item)
        print(f'width={size} epoch={result[1]} val_MAE={result[0]:.2f}',flush=True)
        if best is None or result[0]<best[0]:
            best = (result[0],m,item)
    _,m,item = best
    def predict(data):
        return np.maximum(0,m.evaluate(encode(data))*1e5+target_center)
    y = test[:,5]
    pred = predict(test[:,1:5])
    v_pred = predict(validation[:,1:5])
    ok = valid_coordinates(test[:,1:5])
    _, inverse = np.unique(test[ok,2:4],axis=0,return_inverse=True)
    area = np.bincount(inverse,weights=np.abs(y[ok]-pred[ok]))/np.bincount(inverse)
    borders = np.quantile(train[:,4],[.25,.75])
    band = np.digitize(y,borders,right=True)
    output.mkdir(parents=True,exist_ok=True)
    result = {'configuration':{'size':item['size'],'epoch':item['epoch'],'max_epochs':150,'patience':20,'seed':42},
            'validation': scores(validation[:,5],v_pred), 'test':scores(y,pred),
            'test_valid_coordinates':scores(y[ok],pred[ok]), 'area_mae':float(area.mean()),
            'band_scores':[scores(y[band==i],pred[band==i]) for i in range(3)],'trials':trials}
    (output/'трансформер_результаты.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    model_params = {**m.weights, 'input_center':center, 'input_iqr':width, 'target_center':target_center}
    np.savez_compressed(output/'трансформер_веса.npz',**model_params)
    for filename, rows, estimates in (
        ('трансформер_прогнозы.csv', test, pred),
        ('трансформер_валидация.csv', validation, v_pred),
    ):
        with (output/filename).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['Номер примера', 'Оценка в разрешении, долл. США', 'Трансформер, долл. США'])
            writer.writerows(zip(rows[:, 0].astype(int), rows[:, 5], estimates, strict=True))
    with (output/'трансформер_сценарии.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['Год','Отметка о гараже','Трансформер, долл. США'])
        locations = [(year,47.67,-122.38,garage) for garage in (0,1) for year in scenarios[:,0]]
        for row, value in zip(locations,predict(np.array(locations)),strict=True):
            writer.writerow([int(row[0]),row[-1],float(value)])
    print(json.dumps({k:v for k,v in result.items() if k!='trials'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    main(args.folder,args.model,args.output)
