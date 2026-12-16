"""Audit authorized Flowers source groups and seal a new group-disjoint evaluation manifest."""
import hashlib
import json
import random
import sys
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.quality_study_data import ARCHIVE_SHA, CATEGORIES, digest, perceptual_hash

SPLIT_SEED = 3412027
HOLDOUT_PER_SPECIES = {'selection': 30, 'calibration': 30, 'final': 40}
N_TRAIN = 600


def read(p):
    return json.loads(p.read_bytes())


def save(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def main():
    archive = ROOT/'data/raw/quality-flowers/flower_photos.tgz'
    assert digest(archive) == ARCHIVE_SHA
    prior_quality = ROOT/'outputs/quality-study'
    prior_pilot = ROOT/'experiments/advanced-image-quality/runs/cpu-pilot-2026-12-15'
    historical_final = prior_pilot/'sealed-final-manifest.json'
    assert digest(historical_final)==read(prior_pilot/'split-audit.json')['final_manifest_sha256']
    manifests = [prior_quality/'flower-quality-v1/sources.json',
                 prior_quality/'flower-quality-followup-v2/sources.json',
                 prior_pilot/'development-manifest.json', historical_final]
    historical = {}
    for p in manifests:
        raw = read(p)
        records = [r for rows in raw.values() for r in rows] if isinstance(raw,dict) else raw
        historical[p.relative_to(ROOT).as_posix()] = {r.get('archive_member',r.get('name')) for r in records}
    used = set().union(*historical.values())
    assert len(used)==2460 and sum(map(len,historical.values()))==2460

    rows, corrupt = [], 0
    license_text = ''
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            name=PurePosixPath(member.name)
            if name.parts==('flower_photos','LICENSE.txt'):
                license_text=tar.extractfile(member).read().decode('utf-8')
            if not member.isfile() or len(name.parts)!=3 or name.parts[1] not in CATEGORIES or name.suffix.lower()!='.jpg':
                continue
            raw=tar.extractfile(member).read()
            try:
                with Image.open(BytesIO(raw)) as image:
                    image=ImageOps.exif_transpose(image).convert('RGB')
                    crops=[ImageOps.fit(image,(n,n),Image.Resampling.LANCZOS) for n in (96,128,192)]
                    hashes=tuple(perceptual_hash(crop) for crop in crops)
                    rows.append({'archive_member':member.name,'species':name.parts[1],
                                 'flickr':name.stem.split('_')[0],
                                 'raw_sha256':hashlib.sha256(raw).hexdigest(),
                                 'rgb128_sha256':hashlib.sha256(crops[1].tobytes()).hexdigest(),
                                 'dhash':hashes})
            except OSError:
                corrupt+=1
    assert 'creativecommons.org/licenses/by/2.0' in license_text.lower()
    assert used <= {r['archive_member'] for r in rows}

    parents=list(range(len(rows)))
    def find(i):
        while i!=parents[i]:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    exact={}
    for i,record in enumerate(rows):
        for key in ('flickr','raw_sha256','rgb128_sha256'):
            first=exact.setdefault((key,record[key]),i)
            if first!=i: parents[find(i)]=find(first)
    hashes=[r['dhash'] for r in rows]
    for i,(a,b,c) in enumerate(hashes):
        for j in range(i):
            x,y,z=hashes[j]
            if (a^x).bit_count()<=4 or (b^y).bit_count()<=4 or (c^z).bit_count()<=4:
                parents[find(i)]=find(j)
    groups=defaultdict(list)
    for i,record in enumerate(rows):groups[find(i)].append(record)
    excluded_groups=0
    excluded_rows=0
    eligible=defaultdict(list)
    for group in groups.values():
        group=sorted(group,key=lambda r:r['archive_member'])
        names=[r['archive_member'] for r in group]
        if used.intersection(names):
            excluded_groups+=1
            excluded_rows+=len(group)
            continue
        r=group[0]
        r['source_group']=hashlib.sha256('\n'.join(names).encode()).hexdigest()
        r['group_size']=len(names)
        eligible[r['species']].append(r)
    counts={k:len(v) for k,v in sorted(eligible.items())}
    assert len(counts)==5
    rng=random.Random(SPLIT_SEED)
    roles={k:[] for k in (*HOLDOUT_PER_SPECIES,'train','reserve')}
    for species,choices in sorted(eligible.items()):
        choices.sort(key=lambda r:r['archive_member'])
        rng.shuffle(choices)
        offset=0
        for role,n in HOLDOUT_PER_SPECIES.items():
            picked=choices[offset:offset+n]
            assert len(picked)==n
            roles[role].extend(picked)
            offset+=n
        roles['reserve'].extend(choices[offset:])
    assert len(roles['reserve'])>=N_TRAIN
    rng.shuffle(roles['reserve'])
    roles['train']=roles['reserve'][:N_TRAIN]
    roles['reserve']=roles['reserve'][N_TRAIN:]
    selected=[r for records in roles.values() for r in records]
    assert len({r['source_group'] for r in selected})==len(selected)==sum(counts.values())
    assert not used.intersection(r['archive_member'] for r in selected)
    final=WORK/'locked-final-manifest.json'
    save(final,roles['final'])
    save(WORK/'development-manifest.json',{k:roles[k] for k in ('train','selection','calibration')})
    info={'archive_sha256':ARCHIVE_SHA,'license_notice':'CC BY 2.0, archive flower_photos/LICENSE.txt',
          'readable_originals':len(rows),'corrupt_originals':corrupt,
          'historical_manifest_counts':{k:len(v) for k,v in historical.items()},
          'historical_manifest_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in manifests},
          'prior_originals':len(used),'prior_linked_originals_excluded':excluded_rows,
          'prior_linked_groups_excluded':excluded_groups,'all_archive_groups':len(groups),
          'eligible_groups_by_species':counts,'eligible_groups':sum(counts.values()),
          'partition_seed':SPLIT_SEED,'assigned_groups':{k:len(v) for k,v in roles.items()},
          'species_by_role':{k:dict(Counter(r['species'] for r in v)) for k,v in roles.items()},
          'cross_role_group_overlap':0,'historical_overlap':0,
          'development_manifest_sha256':digest(WORK/'development-manifest.json'),
          'locked_manifest_sha256':digest(final),'evaluation_opened':False,
          'group_rule':'transitive links via Flickr ID, exact encoded/canonical RGB SHA-256 or dHash <=4 at 96/128/192'}
    save(WORK/'data-audit.json',info)
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
