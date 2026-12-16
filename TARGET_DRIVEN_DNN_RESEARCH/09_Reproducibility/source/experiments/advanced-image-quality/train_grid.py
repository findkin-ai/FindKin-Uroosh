"""Train the approved CPU grid. This entry point never reads the locked manifest."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import sys
import tarfile
import time

import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from cpu_pilot import WORK, ROOT, digest, memory_mib
from scripts.quality_followup_data import statistics
from scripts.quality_followup_models import make_parts, TextureCNN

PILOT = WORK / 'runs/cpu-pilot-2026-12-15'
OUT = WORK / 'runs/cpu-grid-2026-12-15'
GRID = WORK / 'grid.proposed.json'
PROTOCOL = WORK / 'protocol.proposed.json'
MODELS = ('texture', 'residual', 'mobile', 'resnet')
NAMES = {'texture': 'Texture CNN', 'residual': 'Lightweight residual CNN',
         'mobile': 'MobileNetV3-Small', 'resnet': 'ResNet18', 'statistics': 'Statistical baseline'}
LABELS = ('Clean', 'Blur', 'Low light', 'JPEG', 'Occlusion')
BATCH = 32
THREADS = 4
GENERATOR_VERSION = 'paired-recipes-v1'


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def seed_device():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)


def brief(prefix, loss):
    print(f'{prefix}: {loss}', flush=True)


class ResidualBlock(nn.Module):
    def __init__(self, channels, width, stride):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                                   nn.BatchNorm2d(width), nn.ReLU(),
                                   nn.Conv2d(width, width, 3, 1, 1, bias=False),
                                   nn.BatchNorm2d(width))
        self.skip = nn.Identity() if channels == width and stride == 1 else nn.Sequential(
            nn.Conv2d(channels, width, 1, stride, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return torch.relu(self.block(x) + self.skip(x))


def is_transfer(family):
    return family in ('mobile', 'resnet')


def make_model(family, seed, dropout=0.0, backbone=None):
    torch.manual_seed(seed)
    if family == 'texture':
        model = TextureCNN()
        model[-1] = nn.Linear(288, len(LABELS))
        return model
    if family == 'residual':
        return nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                             ResidualBlock(16, 16, 1), ResidualBlock(16, 24, 2), ResidualBlock(24, 40, 2),
                             nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                             nn.Dropout(dropout), nn.Linear(360, len(LABELS)))
    parts = backbone if backbone is not None else make_parts(NAMES[family], ROOT / 'outputs/quality-study/sources')
    torch.manual_seed(seed)
    return nn.Sequential(parts[0], parts[1], nn.Linear(parts[2], len(LABELS)))


def input_tensor(values, normalized=False):
    x = torch.from_numpy(np.array(values, copy=True)).permute(0, 3, 1, 2).float().div_(255)
    if normalized:
        x.sub_(torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        x.div_(torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
    return x


def variants(base, record, ranges):
    # The same latent draws are reused at each severity. JPEG ranges map
    # a continuous draw to an inclusive quality integer without resampling.
    k = int(record['rgb_hash'][:16], 16)
    def make_rng(label):
        return random.Random(k ^ int.from_bytes(label.encode(), 'little'))
    blur = base.filter(ImageFilter.GaussianBlur(make_rng('blur').uniform(*ranges['blur_radius_px'])))
    dim = ImageEnhance.Brightness(base).enhance(make_rng('low').uniform(*ranges['brightness_multiplier']))
    minimum, maximum = ranges['jpeg_quality']
    quality = minimum + int(make_rng('jpeg').random() * (maximum - minimum + 1))
    with BytesIO() as stream:
        base.save(stream, format='JPEG', quality=quality, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as decoded:
            jpeg = decoded.convert('RGB')
    rng = make_rng('occlusion')
    factor = rng.uniform(*ranges['occluded_area_fraction'])
    area = base.width * base.height * factor
    aspect = rng.uniform(.7, 1.4)
    center_x, center_y = rng.uniform(.37, .63), rng.uniform(.37, .63)
    fill = tuple(rng.randint(0, 255) for _ in range(3))
    box_w, box_h = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
    x = min(base.width - box_w, max(0, round(base.width * center_x - box_w / 2)))
    y = min(base.height - box_h, max(0, round(base.height * center_y - box_h / 2)))
    masked = base.copy()
    masked.paste(fill, (x, y, x + box_w, y + box_h))
    return np.stack([np.asarray(img) for img in (base, blur, dim, jpeg, masked)])


def build_arrays(records_by_role, ranges_by_role, target):
    target.mkdir(parents=True, exist_ok=True)
    names = {row['name']: row for rows in records_by_role.values() for row in rows}
    protocol = read(PROTOCOL)
    archive_path = ROOT / protocol['dataset']['archive']
    if digest(archive_path) != read(PILOT / 'split-audit.json')['archive_sha256']:
        raise RuntimeError('Dataset digest changed')
    arrays = {}
    index = {}
    for role, records in records_by_role.items():
        filename = target / f'{role}.npy'
        arrays[role] = np.lib.format.open_memmap(filename, mode='w+', dtype=np.uint8,
                                                 shape=(len(records) * len(LABELS), 128, 128, 3))
        for i, record in enumerate(records):
            index.setdefault(record['name'], []).append((role, i * len(LABELS)))
    visited = set()
    with tarfile.open(archive_path, 'r|gz') as tar:
        for member in tar:
            if member.name not in names:
                continue
            record = names[member.name]
            raw = tar.extractfile(member).read()
            if sha256(raw).hexdigest() != record['raw_hash']:
                raise RuntimeError('Unexpected original bytes')
            with Image.open(BytesIO(raw)) as image:
                crop = ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'), (128, 128), Image.Resampling.LANCZOS)
            if sha256(crop.tobytes()).hexdigest() != record['rgb_hash']:
                raise RuntimeError('Unexpected RGB crop')
            for role, offset in index[member.name]:
                arrays[role][offset:offset + len(LABELS)] = variants(crop, record, ranges_by_role[role])
            visited.add(member.name)
    if visited != set(names):
        raise RuntimeError('Some approved originals were missing')
    for array in arrays.values():
        array.flush()


def targets(x):
    return np.tile(np.arange(len(LABELS)), len(x) // len(LABELS))


def load_development(roles=('train', 'selection')):
    development = read(PILOT / 'development-manifest.json')
    assert set(development) == {'train', 'selection', 'calibration'}
    assert [len(development[k]) for k in development] == [900, 180, 180]
    requested = {r: development[r] for r in roles}
    source_keys = [r['group'] for role in development.values() for r in role]
    if len(set(source_keys)) != len(source_keys) or read(PILOT / 'split-audit.json')['overlap'] != 0:
        raise RuntimeError('Non-disjoint groups')
    location = OUT / 'cache'
    receipt = location / ('-'.join(roles) + '.json')
    signature = {'manifest': digest(PILOT / 'development-manifest.json'), 'code': digest(Path(__file__)),
                 'ranges': read(PROTOCOL)['corruptions']['development'], 'data_version': GENERATOR_VERSION,
                 'roles': list(roles)}
    if receipt.exists():
        if read(receipt) != signature:
            raise RuntimeError('Development cache protocol changed')
    else:
        build_arrays(requested, {r: signature['ranges'] for r in roles}, location)
        write(receipt, signature)
    return [np.load(location / f'{name}.npy', mmap_mode='r') for name in roles]


@torch.inference_mode()
def embed(net, array):
    return torch.cat([net[1](net[0](input_tensor(array[i:i+BATCH], True)))
                      for i in range(0, len(array), BATCH)])


def obtain_embeddings(family, net, train, validation):
    cache = OUT / 'cache' / f'{family}-features.pt'
    timing = cache.with_suffix('.json')
    if not timing.exists():
        start, cpu = time.perf_counter(), time.process_time()
        data = [embed(net, a) for a in (train, validation)]
        temporary = cache.with_suffix('.tmp')
        torch.save(data, temporary)
        os.replace(temporary, cache)
        write(timing, {'wall_s': time.perf_counter()-start, 'cpu_s': time.process_time()-cpu,
                       'sha256': digest(cache)})
    if digest(cache) != read(timing)['sha256']:
        raise RuntimeError('Frozen feature cache failed checksum')
    return torch.load(cache, map_location='cpu', weights_only=True)


def scores(y, probabilities):
    pred = probabilities.argmax(axis=1)
    return {'loss': log_loss(y, probabilities.astype(np.float64), labels=list(range(len(LABELS)))),
            'accuracy': accuracy_score(y, pred), 'macro_f1': f1_score(y, pred, average='macro', zero_division=0)}


@torch.inference_mode()
def probabilities(model, values, cache=False):
    model.eval()
    return np.concatenate([model(b if cache else input_tensor(b)).softmax(dim=1).numpy()
                           for b in (values[i:i+BATCH] for i in range(0, len(values), BATCH))])


def atomic_torch(path, obj):
    temporary = path.with_suffix('.tmp')
    torch.save(obj, temporary)
    os.replace(temporary, path)


def state_copy(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def run_id(family, seed, arm='reference'):
    return f'{family}-{arm}-seed{seed}'


def fit(family, seed, arm):
    plan = read(GRID)
    recipe = dict(plan['residual_reference'] if arm == 'reference' else plan['residual_screen_arms'][arm])
    if is_transfer(family):
        recipe['lr'] = plan['frozen_head_lr']
    elif family == 'texture':
        recipe['lr'] = plan['texture_lr']
    conf = {'family': family, 'seed': seed, 'arm': arm, 'recipe': recipe,
            'batch': BATCH, 'threads': THREADS, 'epochs_max': plan['epochs_max'], 'patience': plan['patience'],
            'code_sha256': digest(Path(__file__)), 'development_manifest': digest(PILOT/'development-manifest.json')}
    here = OUT / 'fits' / run_id(family, seed, arm)
    here.mkdir(parents=True, exist_ok=True)
    if (here/'history.json').exists():
        if read(here/'config.json') != conf or digest(here/'best.pt') != read(here/'history.json')['checkpoint_sha256']:
            raise RuntimeError('Existing fit does not match protocol')
        return
    write(here/'config.json', conf)
    net = make_model(family, seed, recipe['dropout'])
    frozen = is_transfer(family)
    target_model = net[-1] if frozen else net
    train, validation = load_development()
    y, w = targets(train), targets(validation)
    if frozen:
        train, validation = obtain_embeddings(family, net, train, validation)
    optimizer_type = torch.optim.AdamW if recipe['optimizer'] == 'AdamW' else torch.optim.Adam
    optimizer = optimizer_type(target_model.parameters(), lr=recipe['lr'], betas=recipe['betas'],
                               eps=recipe['eps'], weight_decay=recipe['weight_decay'])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=plan['epochs_max'],
                                                           eta_min=plan['cosine_min_lr'])
                 if recipe['scheduler'] == 'cosine' else None)
    criterion = nn.CrossEntropyLoss()
    labels = torch.from_numpy(y)
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    initial = state_copy(target_model)
    init_digest = sha256()
    for value in initial.values():
        init_digest.update(value.contiguous().numpy().tobytes())
    history, best_score, best_epoch, best_state = [], -1, 0, None
    resume = here/'resume.pt'
    if resume.exists():
        progress = torch.load(resume, map_location='cpu', weights_only=True)
        if progress['config'] != conf:
            raise RuntimeError('Interrupted fit configuration changed')
        target_model.load_state_dict(progress['model'])
        optimizer.load_state_dict(progress['optimizer'])
        if scheduler:
            scheduler.load_state_dict(progress['scheduler'])
        generator.set_state(progress['generator'])
        torch.random.set_rng_state(progress['rng'])
        history, best_score, best_epoch, best_state = (progress[key] for key in ('history','best_score','best_epoch','best_state'))
    for epoch in range(len(history)+1, plan['epochs_max']+1):
        if epoch - best_epoch > plan['patience'] + 1:
            break
        target_model.train()
        wall, cpu = time.perf_counter(), time.process_time()
        lr = optimizer.param_groups[0]['lr']
        for ids in torch.randperm(len(y), generator=generator).split(BATCH):
            batch = train[ids] if frozen else input_tensor(train[ids.numpy()])
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(target_model(batch), labels[ids])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
        fit_s, cpu_s = time.perf_counter()-wall, time.process_time()-cpu
        eval_start = time.perf_counter()
        t = scores(y, probabilities(target_model, train, frozen))
        v = scores(w, probabilities(target_model, validation, frozen))
        history.append({'epoch': epoch, 'lr': lr, 'optimization_s': fit_s, 'optimization_cpu_s': cpu_s,
                        'evaluation_s': time.perf_counter()-eval_start, 'train': t, 'validation': v,
                        'process_peak_rss_mib': memory_mib()})
        if v['macro_f1'] > best_score:
            best_score, best_epoch, best_state = v['macro_f1'], epoch, state_copy(target_model)
        if scheduler:
            scheduler.step()
        atomic_torch(resume, {'config': conf, 'model': target_model.state_dict(), 'optimizer': optimizer.state_dict(),
                              'scheduler': scheduler.state_dict() if scheduler else None, 'generator': generator.get_state(),
                              'rng': torch.random.get_rng_state(), 'history': history, 'best_score': best_score,
                              'best_epoch': best_epoch, 'best_state': best_state})
        if epoch - best_epoch >= plan['patience']:
            break
    target_model.load_state_dict(best_state)
    atomic_torch(here/'best.pt', net.state_dict())
    write(here/'history.json', {'model': NAMES[family], 'seed': seed, 'arm': arm, 'selected_epoch': best_epoch,
                                'validation_macro_f1': best_score, 'initialization_sha256': init_digest.hexdigest(),
                                'checkpoint_sha256': digest(here/'best.pt'), 'checkpoint_bytes': (here/'best.pt').stat().st_size,
                                'parameters': sum(p.numel() for p in net.parameters()),
                                'trainable_parameters': sum(p.numel() for p in net.parameters() if p.requires_grad),
                                'history': history})
    brief(here.name, f'{len(history)} epochs, best {best_epoch}, val macro F1 {best_score:.4f}')


def statistical_features(array):
    return np.concatenate([statistics(array[i:i+128]) for i in range(0, len(array), 128)])


def fit_statistics():
    here = OUT/'fits/statistics'
    here.mkdir(parents=True, exist_ok=True)
    if (here/'history.json').exists():
        if digest(here/'best.joblib') != read(here/'history.json')['checkpoint_sha256']:
            raise RuntimeError('Statistical checkpoint checksum changed')
        return
    x, v = load_development()
    y, w = targets(x), targets(v)
    start, cpu = time.perf_counter(), time.process_time()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    features = statistical_features(x)
    model.fit(features, y)
    fit_s, cpu_s = time.perf_counter()-start, time.process_time()-cpu
    t = scores(y, model.predict_proba(features))
    val = scores(w, model.predict_proba(statistical_features(v)))
    joblib.dump(model, here/'best.joblib')
    write(here/'config.json', {'family': 'statistics','pipeline': ['StandardScaler','LogisticRegression'],
                              'C': 1, 'max_iter': 500, 'features': 6})
    write(here/'history.json', {'model': NAMES['statistics'], 'selected_epoch': None, 'parameters': 35,
                                'trainable_parameters': 35, 'checkpoint_sha256': digest(here/'best.joblib'),
                                'checkpoint_bytes': (here/'best.joblib').stat().st_size,
                                'train': t, 'validation': val, 'optimization_s': fit_s,
                                'optimization_cpu_s': cpu_s, 'peak_rss_mib': memory_mib()})
    brief('statistics', f'val macro F1 {val["macro_f1"]:.4f}')


def main():
    seed_device()
    plan = read(GRID)
    OUT.mkdir(parents=True, exist_ok=True)
    fit_statistics()
    seeds = plan['training_seeds']
    fit('residual', 42, 'reference')
    arms = plan['residual_screen_arms']
    for arm in arms:
        changed = [key for key, value in arms[arm].items() if value != plan['residual_reference'][key]]
        if len(changed) != 1:
            raise RuntimeError('Control changes more than one factor')
        fit('residual', 42, arm)
    contenders = ('cosine','dropout','zero_decay')
    winner = max(contenders, key=lambda arm: read(OUT/'fits'/run_id('residual',42,arm)/'history.json')['validation_macro_f1'])
    ruling = {'repeated_optimization_arms': ['adam',winner], 'source': 'seed-42 validation macro F1',
              'tie_order': list(contenders), 'grid_sha256': digest(GRID)}
    decision = OUT/'control-selection.json'
    if decision.exists() and read(decision) != ruling:
        raise RuntimeError('Previous control decision changed')
    write(decision, ruling)
    for family in MODELS:
        for seed in seeds:
            fit(family, seed, 'reference')
    for arm in ('adam',winner):
        for seed in seeds[1:]:
            fit('residual', seed, arm)
    completed = sorted(p.parent.name for p in (OUT/'fits').glob('*/history.json'))
    if len(completed) != 21:
        raise RuntimeError(f'Expected 21 completed fits, found {len(completed)}')
    for seed in seeds:
        seed_histories = [read(p) for p in (OUT/'fits').glob(f'residual-*-seed{seed}/history.json')]
        if len({h['initialization_sha256'] for h in seed_histories}) != 1:
            raise RuntimeError('A residual control started with different weights')
    write(OUT/'grid-complete.json', {'runs': completed,'grid_sha256': digest(GRID),
                                    'protocol_sha256': digest(PROTOCOL),'code_sha256': digest(Path(__file__))})
    brief('Approved grid complete', len(completed))


if __name__ == '__main__':
    main()
