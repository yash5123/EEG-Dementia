"""Phase 4: conditional, exploratory paired inference from fixed out-of-fold records."""
from datetime import datetime, timezone
from hashlib import sha256

from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
A = OUT / "controlled_da/20261218T114424864886Z_full"
B = OUT / "controlled_da_ablations/20261218T122023957360Z_full"
C = OUT / "domain_alignment/20261218T134559922126Z"
ARMS = ['source_only','dann','cdan','dann_lambda0','cdan_entropy','cdan_coral',
        'cdan_im','cdan_coral_im','cdan_entropy_coral_im']
SEEDS = [42,137,271,509,811]
CLASSES = ['AD','FTD','HC']
FULL, REST, PHOTO = 'eyes_closed','eyes_closed_matched','photic_equal_rate'
KEY = ['arm','seed','condition','subject']
N = 100000
RNG = 20261218
HASHES = {}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    h = sha256(p.read_bytes()).hexdigest()
    HASHES[p.relative_to(ROOT).as_posix()] = h
    return h


def read(p):
    digest(p)
    return pd.read_csv(p)


def audit():
    roster = read(ROOT/'baseline_inputs/participant_folds.csv')[['subject','diagnosis','test_fold']]
    check(roster.subject.nunique()==len(roster)==73 and
          roster.diagnosis.value_counts().to_dict()==dict(AD=28,FTD=18,HC=27), 'Cohort')
    for root, script in [(A,'train_controlled_da'),(B,'train_da_ablations'),(C,'analyze_domain_alignment')]:
        digest(root/'run.json')
        meta = json.loads((root/'run.json').read_text())
        check(meta['status']=='complete' and meta['script']==digest(ROOT/'scripts'/(script+'.py')), 'Run provenance')
        if root==C:
            check(meta['runs']==[A.name,B.name], 'Alignment parent runs')
            continue
        check(meta['seeds']==SEEDS and meta['folds']==list(range(1,6)) and meta['epochs']==25, 'Protocol')
        pd.testing.assert_frame_equal(read(root/'participant_folds.csv').sort_values('subject',ignore_index=True),
                                      roster.sort_values('subject',ignore_index=True))
        if root==A:
            original = meta
        else:
            check(meta['reference']==A.name and meta['raw']==original['raw'] and
                  meta['channels']==original['channels'], 'Source files differ')
    check(digest(A/'windows.csv')==digest(B/'windows.csv'), 'Window mismatch')
    for root in [B,C]:
        s = read(root/'split_audit.csv')
        check(len(s)==365 and not s.duplicated(['fold','subject']).any() and
              s.fold.isin(range(1,6)).all(), 'Split coverage')
        held = s.subject.map(roster.set_index('subject').test_fold)
        check(held.notna().all() and (s.held_out==(s.fold==held)).all() and
              (s.iloc[:,2:4].to_numpy()==(~s.held_out).to_numpy()[:,None]).all(), 'Split overlap')
    predictions = pd.concat([read(p/'participant_predictions.csv') for p in [A,B]])
    probes = read(C/'heldout_probes.csv')
    for frame, conditions in [(predictions,[FULL,REST,PHOTO]),(probes,[REST,PHOTO])]:
        expected = pd.MultiIndex.from_product([ARMS,SEEDS,conditions,roster.subject],names=KEY)
        check(len(frame)==len(expected) and frame.set_index(KEY).index.is_unique and
              expected.isin(frame.set_index(KEY).index).all(), 'Missing or duplicate participant')
        joined = frame.merge(roster,on=['subject','diagnosis'],how='left',validate='many_to_one',suffixes=('_saved',''))
        check((joined.fold==joined.test_fold).all(), 'Not held out or wrong diagnosis')
    check((predictions.fold==predictions.test_fold).all() and
          (predictions.initialization==10*predictions.seed+predictions.fold).all(), 'Fold or seed mismatch')
    prob = predictions[CLASSES].to_numpy()
    check(np.allclose(prob.sum(1),1) and (prob>=0).all() and
          (np.array(CLASSES)[prob.argmax(1)]==predictions.prediction).all(), 'Prediction mismatch')
    check((probes.domain==probes.condition.eq(PHOTO).astype(int)).all() and
          probes.predicted_domain.isin([0,1]).all() and probes.probe.isin(CLASSES).all(), 'Probe mismatch')
    gaps = read(C/'fold_alignment.csv')
    check(len(gaps)==225 and not gaps.duplicated(['arm','fold','seed']).any() and
          gaps.replay_max_error.between(0,1e-4).all(), 'Replay mismatch')
    for r in gaps.itertuples():
        root = A if r.arm in ARMS[:3] else B
        check(r.arm in ARMS and r.seed in SEEDS and r.fold in range(1,6), 'Checkpoint key')
        check(digest(root/f'{r.arm}_fold{r.fold}_seed{r.seed}.pt')==r.sha256, 'Checkpoint changed')
    return roster,predictions,probes,gaps


def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return result


def main():
    roster,p,q,gaps = audit()
    print('Verified 225 checkpoint hashes, split assignments, 9855 predictions and 6570 probe rows.')
    ids = roster.subject.tolist()
    labels = roster.diagnosis.to_numpy()
    folds = roster.test_fold.to_numpy()
    def cube(frame, condition, correct):
        wide = frame.assign(ok=correct.astype(float)).query('condition==@condition').pivot(
            index=['arm','seed'], columns='subject', values='ok')
        return wide.loc[pd.MultiIndex.from_product([ARMS,SEEDS]),ids].to_numpy().reshape(9,5,73)
    endpoints = {c:cube(p,c,p.prediction==p.diagnosis) for c in [PHOTO,REST,FULL]}
    endpoints['domain_ba'] = sum(cube(q,c,q.domain==q.predicted_domain) for c in [REST,PHOTO])/2
    for c,k in [(PHOTO,'photic_probe_ba'),(REST,'rest_probe_ba')]:
        endpoints[k] = cube(q,c,q.probe==q.diagnosis)
    m = pd.concat([read(r/'metrics.csv') for r in (A,B)])
    am = read(C/'metrics.csv').set_index(['arm','seed'])
    rng = np.random.default_rng(RNG)
    # One row per participant combines all repeated seed decisions. Same resamples for all contrasts.
    groups = [np.flatnonzero(labels==c) for c in CLASSES]
    W = np.zeros((N,73),dtype=np.float32)
    for idx in groups:
        W[:,idx] = rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),N)/(3*len(idx))
    signs = rng.choice(np.array([-1,1],dtype=np.int8),size=(N,73)).astype(float)
    W = W.astype(float)
    comparisons = [(i,0) for i in range(1,9)]+[(1,3)]+[(i,2) for i in range(4,9)]+[(2,1)]
    scores, tests, alignment = [], [], []
    def weights(mask):
        if mask is None:
            return np.ones(73)/73
        return sum((mask & (labels==c))/(3*np.sum(mask & (labels==c))) for c in CLASSES)
    for metric, values in endpoints.items():
        domain = metric=='domain_ba'
        w = weights(None if domain else np.ones(73,dtype=bool))
        seed_scores = values@w
        ref = (m[m.condition==metric].set_index(['arm','seed']).balanced_accuracy
               if metric in (FULL,REST,PHOTO) else am[metric])
        np.testing.assert_allclose(seed_scores.ravel(),ref.reindex(pd.MultiIndex.from_product([ARMS,SEEDS])))
        avg = values.mean(1)
        # Domain accuracy averages both conditions per person with natural class proportions.
        boot = (W*(np.array([3*np.sum(labels==c)/73 for c in labels]))
                if domain else W) @ avg.T
        for i,arm in enumerate(ARMS):
            lo,hi = np.percentile(boot[:,i],[2.5,97.5])
            scores.append(dict(endpoint=metric,arm=arm,mean=seed_scores[i].mean(),seed_sd=seed_scores[i].std(ddof=1),
                               low=lo,high=hi))
        for i,j in comparisons:
            change = seed_scores[i]-seed_scores[j]
            diff = avg[i]-avg[j]
            observed = diff@w
            null = signs@(diff*w)
            pv = (1+np.sum(np.abs(null)>=abs(observed)-1e-12))/(N+1)
            lo,hi = np.percentile(boot[:,i]-boot[:,j],[2.5,97.5])
            omit = []
            for fold in range(1,6):
                keep = folds!=fold
                omit.append(diff@(keep/keep.sum() if domain else weights(keep)))
            tests.append(dict(endpoint=metric,arm=ARMS[i],reference=ARMS[j],delta_pp=100*observed,
                              low_pp=100*lo,high_pp=100*hi,p_raw=pv,seeds_better=int((change>1e-10).sum()),
                              seeds_worse=int((change< -1e-10).sum()),omit_fold_min_pp=100*min(omit),
                              omit_fold_max_pp=100*max(omit)))
    tests = pd.DataFrame(tests)
    tests['p_holm_all_90'] = holm(tests.p_raw)
    for metric in ['mmd2','coral']:
        table = gaps.pivot(index=['arm','seed'],columns='fold',values=metric)
        np.testing.assert_allclose(table.mean(axis=1),am.loc[table.index,metric])
        for i,j in comparisons:
            diff = table.loc[ARMS[i]]-table.loc[ARMS[j]]
            byfold = diff.mean(axis=0).to_numpy()
            alignment.append(dict(metric=metric,arm=ARMS[i],reference=ARMS[j],delta=byfold.mean(),
                                  folds_lower=int((byfold<0).sum()),seeds_lower=int((diff.mean(axis=1)<0).sum()),
                                  **{f'fold_{k+1}':v for k,v in enumerate(byfold)}))
    folder = OUT/'phase4_statistics'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True)
    pd.DataFrame(scores).to_csv(folder/'scores.csv',index=False)
    tests.to_csv(folder/'contrasts.csv',index=False)
    pd.DataFrame(alignment).to_csv(folder/'alignment_sensitivity.csv',index=False)
    digest(Path(__file__).resolve())
    (folder/'run.json').write_text(json.dumps(dict(seed=RNG,resamples=N,sha256=HASHES),indent=2))
    print(folder)
    print(tests.groupby('endpoint')[['p_raw','p_holm_all_90']].min())
    print(tests.iloc[[0,1,7,8,13]].round(4).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
