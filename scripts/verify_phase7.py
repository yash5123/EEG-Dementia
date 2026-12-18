"""Read-only Phase 7 checks. No EEG, GPU or network required."""
import argparse
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import phase6b_statistics as st
from phase6b_statistics import ROOT, OUT, A, B, C, D, ARMS, SEEDS, CLASSES, check

STATS = OUT/'phase6b_statistics/20261218T144253478053Z'
EFF = OUT/'phase6b_efficiency/20261218T144217043061Z'
ARCHIVE = ROOT/'results/phase7'


def windows(roster):
    w = pd.read_csv(A/'windows.csv')
    check(len(w)==25084 and len(w.merge(roster,validate='many_to_one'))==len(w),'Window assignment')
    check((w.end_sample-w.start_sample).eq(1000).all() and w.start_sample.min()>=0,'Bounds')
    w = w.sort_values(['dataset','subject','start_sample'])
    check(not (w.start_sample<w.groupby(['dataset','subject']).end_sample.shift()).any(),'Reused window')
    overlaps = pd.read_csv(ROOT/'baseline_inputs/overlaps.csv').set_index('subject')
    for ds, prefix, n in [('ds004504','closed',24829),('ds006036','photo',255)]:
        rows = w[w.dataset==ds].join(overlaps,on='subject',validate='many_to_one')
        check(len(rows)==n and rows.classification.notna().all(),'Dataset count')
        hit = (rows.start_sample < (rows[prefix+'_end_seconds']*500).round()) & (
            rows.end_sample > (rows[prefix+'_start_seconds']*500).round())
        check(not (hit & rows.classification.ne('candidate_only')).any(),'Confirmed signal reuse')
        guarded=(rows.start_sample < (rows[prefix+'_end_seconds']*500).round()+3500) & (
            rows.end_sample > (rows[prefix+'_start_seconds']*500).round()-3500)
        check(not (guarded & rows.classification.ne('candidate_only')).any(),'Guard violation')
        check((hit.sum(),guarded.sum())==((176,216) if ds=='ds004504' else (20,21)),'Candidate count')
        print(ds,'unconfirmed candidate intersections',int(hit.sum()),'with guard',int(guarded.sum()))
    photo = w[w.dataset=='ds006036']
    check(photo.nominal_hz.value_counts().to_dict()=={5:35,10:74,15:78,20:68},'Flash rates')
    check(not w[w.matched].dataset.ne('ds004504').any(),'Invalid match')
    pd.testing.assert_series_equal(photo.groupby('subject').size(),w[w.matched].groupby('subject').size())


def scores(pred):
    from sklearn.metrics import precision_recall_fscore_support
    keys = ['arm','condition','seed']
    expected = pd.concat([pd.read_csv(root/'metrics.csv') for root in (A,B,D)]).set_index(keys)
    check(len(expected)==165 and expected.index.is_unique,'Metrics coverage')
    for key,g in pred.groupby(keys):
        row = expected.loc[key]
        vals = precision_recall_fscore_support(g.diagnosis,g.prediction,labels=CLASSES,average=None,zero_division=0)
        for name,v in zip(['precision','recall','f1'],vals[:3]):
            np.testing.assert_allclose([row[name+'_'+c] for c in CLASSES],v)
            np.testing.assert_allclose(row['macro_'+name],v.mean())
        np.testing.assert_allclose(row.accuracy,(g.diagnosis==g.prediction).mean())
        np.testing.assert_allclose(row.balanced_accuracy,vals[1].mean())
    combined = pd.read_csv(EFF/'combined_results.csv').set_index('arm')
    for (arm,condition),g in expected.reset_index().groupby(keys[:2]):
        np.testing.assert_allclose(combined.loc[arm,condition],g.balanced_accuracy.mean())
        if condition==st.PHOTO:
            np.testing.assert_allclose(combined.loc[arm,'photic_ba_seed_sd'],g.balanced_accuracy.std())
            np.testing.assert_allclose(combined.loc[arm,'photic_macro_f1'],g.macro_f1.mean())
    for root,arms in [(A,ARMS[:3]),(B,ARMS[3:9]),(D,ARMS[9:]+['teacher'])]:
        hist=pd.read_csv(root/'history.csv')
        check(set(hist.arm)==set(arms),'Missing history')
        for arm in arms:
            sub=hist[hist.arm==arm]
            n=8 if arm=='teacher' else 25
            check(len(sub)==25*n and sub.initialization.eq(sub.seed*10+sub.fold+(50000 if arm=='teacher' else 0)).all(),
                  'Seed mismatch')
            check(sub.seed.isin(SEEDS).all() and sub.fold.between(1,5).all() and sub.epoch.between(1,n).all()
                  and not sub.duplicated(['seed','fold','epoch']).any(),'Incomplete schedule')


def verify():
    roster,pred,probes,gaps=st.audit()
    windows(roster)
    scores(pred)
    split=pd.read_csv(D/'split_audit.csv')
    check(split.teacher_rest_fit.equals(split.source_train),'Teacher membership')
    t=pd.read_csv(D/'teacher_targets.csv')
    check(t.initialization.eq(50000+t.seed*10+t.fold).all() and t[CLASSES].ge(0).all().all()
          and np.allclose(t[CLASSES].sum(axis=1),1),'Teacher validity')
    for root in [A,B,D]:
        meta=json.loads((root/'run.json').read_text())
        check(all(meta[k]==v for k,v in dict(batch=64,draws_per_person=32,lr=.0005,
              weight_decay=.02,label_smoothing=.05).items()),'Training settings')
    cp=pd.read_csv(EFF/'checkpoints.csv')
    keys=['arm','fold','seed']
    check(len(cp.merge(gaps,on=keys+['sha256'],validate='one_to_one'))==275 and
          cp[['cpu_changed_labels','cuda_changed_labels']].eq(0).all().all(),'Benchmark mismatch')
    times=pd.read_csv(EFF/'latency_samples.csv')
    check(len(times)==5500 and not times.duplicated(keys+['repeat']).any() and
          times.groupby(keys).size().eq(20).all(),'Timing coverage')
    combined=pd.read_csv(EFF/'combined_results.csv').set_index('arm')
    for device in ['cpu','cuda']:
        for q,label in [(.5,'median'),(.95,'p95')]:
            vals=times.groupby('arm')[device+'_ms'].quantile(q)
            np.testing.assert_allclose(combined.loc[vals.index,device+'_'+label+'_ms'],vals)
    check(combined.inference_params.eq(59981).all() and combined.macs.eq(9800311).all(),'Complexity')
    for file in ['PCA','UMAP']:
        xy=pd.read_csv(C/(file+'_coordinates.csv'))
        check(len(xy)==330 and xy.fold.eq(1).all() and xy.seed.eq(42).all() and
              set(xy.subject)==set(roster[roster.test_fold==1].subject),'Projection split')
    for file,col in [(D/'teacher_targets.csv','subject'),(B/'split_audit.csv','held_out'),
                     (A/'participant_predictions.csv','fold')]:
        def corrupt(path):
            df=pd.read_csv(path)
            if path==file:
                if col=='subject':
                    df.loc[0,col]=roster.loc[roster.test_fold==df.fold.iloc[0],'subject'].iloc[0]
                elif col=='fold':
                    df.loc[0,col]=99
                else:
                    df.loc[0,col]=not df.loc[0,col]
            return df
        with patch.object(st,'read',corrupt):
            try:
                st.audit()
            except ValueError as e:
                check(str(e) in ['Teacher leak','Split overlap','Not held out or wrong diagnosis'],'Wrong rejection')
            else:
                raise ValueError('Missed leak: '+col)
    print('Scores, 275 checkpoint hashes, schedules, teacher and fold audits, timing and three corruption tests passed.')
    with TemporaryDirectory() as tmp, patch.object(st,'OUT',Path(tmp)), contextlib.redirect_stdout(io.StringIO()):
        st.main()
        regenerated=next((Path(tmp)/'phase6b_statistics').iterdir())
        for name in ['contrasts.csv','scores.csv','alignment_sensitivity.csv']:
            pd.testing.assert_frame_equal(pd.read_csv(STATS/name),pd.read_csv(regenerated/name),
                                          rtol=1e-7,atol=1e-9)
    print('Reproduced 330 paired tests, Holm corrections, confidence intervals and 110 alignment contrasts.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-manifest',action='store_true',help='Run structural tests while assembling archive')
    args=parser.parse_args()
    if not args.skip_manifest:
        for line in (ARCHIVE/'SHA256SUMS').read_text().splitlines():
            h,name=line.split('  ',1)
            check(st.digest(ROOT/name)==h,'Archive hash mismatch: '+name)
        print('Archive hashes verified.')
    with threadpool_limits(limits=1):
        verify()
