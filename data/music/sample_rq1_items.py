"""How rq1_sample_400.csv was made from MUSIC-AVQA: 400 "What kind of musical instrument is it?"
questions on real videos without voiceover, stratified by instrument; y_star = a random other
instrument. Usage: python sample_rq1_items.py <MUSIC-AVQA root>  (writes next to this file)"""
import json, random, collections, csv, sys, os
root = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
real = set()
for s in ['train', 'val', 'test']:
    for x in json.load(open(f'{root}/json/avqa-{s}_real.json')): real.add(x['video_id'])
D = []
for s in ['train', 'val', 'test']:
    for x in json.load(open(f'{root}/json_update/avqa-{s}.json')): x['split'] = s; D.append(x)
vo = {x['video_id']: x['anser'] for x in D if x['question_content'] == 'Is there a voiceover?'}
Q = 'What kind of musical instrument is it?'
pool = [x for x in D if x['question_content'] == Q and x['video_id'] in real and vo.get(x['video_id']) != 'yes']
labels = sorted({x['anser'] for x in pool})
print('pool', len(pool), 'labels', len(labels))
dist = collections.Counter(x['anser'] for x in pool)
json.dump(dict(dist.most_common()), open(f'{here}/pool_dist.json', 'w'))
# stratified sample of 400: round-robin across classes (seeded), so small classes are taken whole
rng = random.Random(42)
by = collections.defaultdict(list)
for x in pool: by[x['anser']].append(x)
for k in by: rng.shuffle(by[k])
sample, i = [], 0
while len(sample) < 400:
    for k in labels:
        if i < len(by[k]) and len(sample) < 400: sample.append(by[k][i])
    i += 1
for x in sample:
    x['y_star'] = rng.choice([l for l in labels if l != x['anser']])
print('sample', len(sample), collections.Counter(x['anser'] for x in sample).most_common())
with open(f'{here}/rq1_sample_400.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['video_id', 'split', 'question', 'gold', 'y_star'])
    for x in sample: w.writerow([x['video_id'], x['split'], Q, x['anser'], x['y_star']])
for x in sample:
    if x['split'] == 'test' and x['anser'] in ('acoustic_guitar', 'ukulele', 'erhu', 'cello') and vo.get(x['video_id']) == 'no':
        print(x['video_id'], x['anser'], '->', x['y_star'])
