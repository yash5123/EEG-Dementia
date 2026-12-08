from __future__ import annotations

import argparse
import hashlib
import html
import json
import platform
import re
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'A': 'AD', 'F': 'FTD', 'C': 'HC'}
COLORS = {'AD': '#b54a3b', 'FTD': '#9270b0', 'HC': '#21877c'}
mne.set_log_level('ERROR')
sns.set_theme(style='whitegrid', context='notebook')


def save_table(rows, path):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def savefig(fig, path):
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def integrate(psd, freqs, low, high):
    mask = (freqs >= low) & (freqs <= high)
    return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)


def epoch_data(data, fs, seconds):
    n = int(round(fs * seconds))
    count = data.shape[1] // n
    return data[:, :count*n].reshape(data.shape[0], count, n).transpose(1, 0, 2)


def valid_windows(raw, count, cfg, guard=0):
    starts = np.arange(count) * cfg['epoch_seconds']
    ends = starts + cfg['epoch_seconds']
    duration = raw.n_times / raw.info['sfreq']
    valid = (starts >= guard) & (ends <= duration - guard)
    for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration,
                                raw.annotations.description):
        if 'boundary' in desc.lower() or desc.lower().startswith(('bad', 'edge')):
            valid &= ~((starts < onset + dur + guard) & (ends > onset - guard))
    return valid


def qc_and_spectrum(data, raw, cfg, guard=0):
    ep = epoch_data(data, raw.info['sfreq'], cfg['epoch_seconds'])
    finite = np.isfinite(ep).all(axis=(1, 2))
    ptp = np.ptp(ep, axis=2) * 1e6
    valid = valid_windows(raw, len(ep), cfg, guard) & finite
    flat = (ptp < cfg['flat_peak_to_peak_uv']).any(axis=1)
    clean = valid & ~flat & (ptp.max(axis=1) <= cfg['peak_to_peak_threshold_uv'])
    f, p = signal.welch(ep, fs=raw.info['sfreq'], window='hann', nperseg=ep.shape[-1],
                        noverlap=0, detrend='constant', scaling='density', axis=-1)
    means = {}
    for label, keep in [('all_valid', valid), ('screened', clean)]:
        means[label] = p[keep].mean(axis=0) if keep.any() else np.full(p.shape[1:], np.nan)
    return f, means, ptp, valid, clean


def events_audit(path, raw, key):
    event_path = path.with_name(path.name.replace('_eeg.set', '_events.tsv'))
    if not event_path.exists():
        return [], []
    events = pd.read_csv(event_path, sep='\t')
    label = 'trial_type' if 'trial_type' in events else 'value'
    labels = events[label].astype('string').fillna('missing')
    rows = [{**key, 'label': name, 'count': int(n)} for name, n in labels.value_counts().items()]
    onset = pd.to_numeric(events['onset'], errors='coerce')
    duration = pd.to_numeric(events['duration'], errors='coerce')
    issues = []
    invalid = onset.isna() | (onset < 0) | (onset >= raw.n_times/raw.info['sfreq'])
    if invalid.any():
        issues.append({**key, 'issue': 'event_onset_out_of_range', 'detail': int(invalid.sum())})
    if not onset.is_monotonic_increasing:
        issues.append({**key, 'issue': 'events_not_time_sorted', 'detail': len(events)})
    if 'sample' in events:
        delta = np.abs(pd.to_numeric(events['sample'], errors='coerce') - onset*raw.info['sfreq'])
        if (delta > 1.01).any():
            issues.append({**key, 'issue': 'event_sample_time_mismatch', 'detail': float(delta.max())})
    if ((duration.fillna(0) < 0) | ((onset+duration.fillna(0)) > raw.n_times/raw.info['sfreq'])).any():
        issues.append({**key, 'issue': 'invalid_event_duration', 'detail': 'inspect event table'})
    return rows, issues


def recording_plot(raw, processed, specs, ptp, clean, key, out, cfg):
    fs = raw.info['sfreq']
    x = raw.get_data()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout='constrained')
    start = min(20., max(0., raw.n_times/fs/2 - 5))
    a, b = int(start*fs), min(raw.n_times, int((start+10)*fs))
    picks = [raw.ch_names.index(n) for n in ['Fp1', 'F3', 'C3', 'P3', 'O1', 'O2'] if n in raw.ch_names]
    for i, ch in enumerate(picks):
        t = np.arange(a, b)/fs
        axes[0, 0].plot(t, x[ch, a:b]*1e6 + i*150, color='#9a9a9a', lw=.55)
        axes[0, 0].plot(t, processed[ch, a:b]*1e6 + i*150, color='#197c8c', lw=.55)
    axes[0, 0].set(yticks=np.arange(len(picks))*150,
                   yticklabels=[raw.ch_names[c] for c in picks], xlabel='Time (s)',
                   title='Same 10 seconds: raw (gray), bandpass (teal)\n150 µV vertical spacing; original reference')
    for name, (f, p) in specs.items():
        keep = (f >= .5) & (f <= 80)
        axes[0, 1].plot(f[keep], 10*np.log10(np.maximum(p[:, keep].mean(axis=0)*1e12, 1e-20)), label=name)
    axes[0, 1].set(xlabel='Frequency (Hz)', ylabel='PSD (dB re 1 µV²/Hz)', title='Channel-mean PSD; equal-duration 4 s windows')
    axes[0, 1].legend(fontsize=8)
    centers = (np.arange(len(ptp))+.5)*cfg['epoch_seconds']
    axes[1, 0].plot(centers, ptp.max(axis=1), lw=.8, color='#666666')
    axes[1, 0].scatter(centers[~clean], ptp.max(axis=1)[~clean], s=7, color='#bd4938', label='Flagged or edge/boundary')
    axes[1, 0].axhline(cfg['peak_to_peak_threshold_uv'], color='black', ls='--')
    axes[1, 0].set(xlabel='Time (s)', ylabel='Maximum channel peak-to-peak (µV)',
                   title='Bandpass quality screen: provisional, no files deleted', yscale='symlog')
    axes[1, 0].legend(fontsize=8)
    ch = raw.ch_names.index('O1') if 'O1' in raw.ch_names else 0
    f, t, s = signal.spectrogram(x[ch], fs, window='hann', nperseg=int(fs*4), noverlap=int(fs*2))
    keep = (f >= .5) & (f <= 60)
    im = axes[1, 1].pcolormesh(t, f[keep], 10*np.log10(np.maximum(s[keep]*1e12, 1e-20)),
                              shading='auto', cmap='viridis', vmin=-15, vmax=30)
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        if re.match(r'PHOTO\s+\d', desc, re.I):
            axes[1, 1].axvline(onset, color='white', alpha=.6, lw=.6)
    axes[1, 1].set(xlabel='Time (s)', ylabel='Frequency (Hz)', title=f'{raw.ch_names[ch]} raw spectrogram; white lines = PHOTO markers')
    fig.colorbar(im, ax=axes[1, 1], label='dB re 1 µV²/Hz')
    fig.suptitle(f"{key['dataset']} · {key['subject']} · {key['diagnosis']} · {raw.n_times/fs:.1f} s", fontsize=15)
    savefig(fig, out)


def process_recording(path, dataset, subject, diagnosis, source, cfg, out):
    key = dict(dataset=dataset, subject=subject, diagnosis=diagnosis, source=source)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose='ERROR')
    issues = [{**key, 'issue': 'reader_warning', 'detail': str(w.message)} for w in caught]
    fs = float(raw.info['sfreq'])
    x = raw.get_data()
    channels = raw.ch_names
    duration = raw.n_times/fs
    rec = {**key, 'path': path.as_posix(), 'sampling_hz': fs, 'n_channels': len(channels),
           'n_samples': raw.n_times, 'duration_seconds': duration,
           'channel_names': '|'.join(channels), 'channel_types': '|'.join(raw.get_channel_types()),
           'n_annotations': len(raw.annotations), 'nonfinite_samples': int((~np.isfinite(x)).sum()),
           'signal_sha256': hashlib.sha256(x.astype('<f8').tobytes()).hexdigest(),
           'status': 'loaded', 'max_absolute_uv': float(np.nanmax(np.abs(x))*1e6)}
    if source == 'raw':
        meta_path = path.with_suffix('.json')
        meta = json.loads(meta_path.read_text(encoding='utf-8-sig')) if meta_path.exists() else {}
        for field in ['SamplingFrequency', 'RecordingDuration', 'EEGReference', 'SoftwareFilters']:
            rec['metadata_'+field] = json.dumps(meta.get(field))
        if meta.get('SamplingFrequency') != fs:
            issues.append({**key, 'issue': 'sampling_metadata_mismatch', 'detail': str(meta.get('SamplingFrequency'))})
        if abs(meta.get('RecordingDuration', duration)-duration) > 1/fs+.001:
            issues.append({**key, 'issue': 'duration_metadata_mismatch', 'detail': meta.get('RecordingDuration')})
        ch_path = path.with_name(path.name.replace('_eeg.set', '_channels.tsv'))
        if ch_path.exists():
            chmeta = pd.read_csv(ch_path, sep='\t')
            if chmeta['name'].tolist() != channels:
                issues.append({**key, 'issue': 'channel_metadata_mismatch', 'detail': '|'.join(chmeta['name'])})
        else:
            issues.append({**key, 'issue': 'missing_channels_sidecar', 'detail': str(ch_path)})
        ev, ev_issues = events_audit(path, raw, key)
        issues.extend(ev_issues)
    else:
        ev = []
    if not np.isfinite(x).all():
        rec['status'] = 'nonfinite_signal_skip_spectra'
        return rec, [], [], [], [], ev, issues, []
    channel_rows = []
    for i, name in enumerate(channels):
        channel_rows.append({**key, 'channel': name, 'std_uv': np.std(x[i])*1e6,
                             'rms_uv': np.sqrt(np.mean(x[i]**2))*1e6,
                             'mean_uv': np.mean(x[i])*1e6,
                             'min_uv': np.min(x[i])*1e6, 'max_uv': np.max(x[i])*1e6,
                             'constant_fraction': np.mean(np.diff(x[i]) == 0),
                             'extreme_value_fraction': np.mean((x[i] == x[i].min()) | (x[i] == x[i].max()))})
    stages = [('raw' if source == 'raw' else 'author_processed', x, 0.)]
    processed = None
    if source == 'raw':
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            filt = raw.copy().filter(*cfg['bandpass_hz'], method='iir',
                iir_params=dict(order=cfg['filter_order'], ftype='butter', output='sos'),
                phase='zero', skip_by_annotation=('edge', 'bad', 'boundary'), verbose='ERROR')
        issues.extend({**key, 'issue': 'filter_warning', 'detail': str(w.message)} for w in caught)
        processed = filt.get_data()
        stages.extend([('basic_bandpass', processed, cfg['filter_edge_guard_seconds']),
                       ('basic_average_reference', processed-processed.mean(axis=0, keepdims=True),
                        cfg['filter_edge_guard_seconds'])])
    summaries, band_rows, window_rows, sensitivity, spectra = [], [], [], [], []
    plot_specs = {}
    for stage, data, guard in stages:
        f, means, ptp, valid, clean = qc_and_spectrum(data, raw, cfg, guard)
        k = {**key, 'stage': stage}
        summaries.append({**k, 'n_windows': len(clean), 'n_valid_windows': int(valid.sum()),
                          'n_screened_windows': int(clean.sum()),
                          'screened_fraction_all_windows': float(clean.mean()),
                          'screened_seconds': float(clean.sum()*cfg['epoch_seconds']),
                          'median_window_max_ptp_uv': float(np.median(ptp.max(axis=1)))})
        for threshold in cfg['threshold_sensitivity_uv']:
            keep = valid & (ptp.max(axis=1) <= threshold) & (ptp.min(axis=1) >= cfg['flat_peak_to_peak_uv'])
            sensitivity.append({**k, 'threshold_uv': threshold, 'retained_windows': int(keep.sum()),
                                'retained_fraction': float(keep.mean())})
        for i in range(len(clean)):
            window_rows.append({**k, 'onset_seconds': i*cfg['epoch_seconds'], 'valid': bool(valid[i]),
                                'screened': bool(clean[i]), 'max_ptp_uv': float(ptp[i].max()),
                                'flat_channels': int((ptp[i] < cfg['flat_peak_to_peak_uv']).sum())})
        for subset, p in means.items():
            total = integrate(p, f, .5, 45)
            for band, (lo, hi) in cfg['bands_hz'].items():
                power = integrate(p, f, lo, hi)
                for i, name in enumerate(channels):
                    band_rows.append({**k, 'subset': subset, 'channel': name, 'band': band,
                                      'absolute_power_uv2': power[i]*1e12,
                                      'relative_power': power[i]/total[i] if total[i] > 0 else np.nan})
            for freq, value in zip(f[(f >= .5) & (f <= 80)], p[:, (f >= .5) & (f <= 80)].mean(axis=0)):
                spectra.append({**k, 'subset': subset, 'frequency_hz': freq, 'power_uv2_hz': value*1e12})
        p = means['all_valid']
        rec[stage+'_line_50hz_ratio'] = float(np.nanmean(integrate(p, f, 49, 51) / np.maximum(integrate(p, f, 1, 45), 1e-30)))
        if stage in ('raw', 'basic_bandpass'):
            plot_specs[stage+' all'] = (f, means['all_valid'])
        if stage == 'basic_bandpass':
            plot_specs['bandpass screened'] = (f, means['screened'])
            plot_ptp, plot_clean = ptp, clean
    if source == 'raw':
        name = f'{dataset}_{subject}.png'
        recording_plot(raw, processed, plot_specs, plot_ptp, plot_clean, key, out/'figures'/'recordings'/name, cfg)
        rec['figure'] = 'figures/recordings/'+name
    return rec, channel_rows, summaries, band_rows, window_rows, ev, issues, [sensitivity, spectra]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=ROOT/'supporting_materials'/'outputs'/'phase1')
    parser.add_argument('--config', type=Path, default=ROOT/'phase1_config.json')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--skip-hashes', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    out = args.output.resolve()
    for folder in ['tables', 'figures/recordings']:
        (out/folder).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    manifest, participants, participant_issues = [], [], []
    print('Auditing files and participant metadata', flush=True)
    for ds in cfg['datasets']:
        base = args.data_root/ds
        meta = json.loads((base/'dataset_description.json').read_text(encoding='utf-8-sig'))
        p = pd.read_csv(base/'participants.tsv', sep='\t')
        p.columns = p.columns.str.strip()
        p['dataset'] = ds
        p['diagnosis'] = p['Group'].map(GROUPS)
        participants.append(p)
        for column in ['participant_id', 'Gender', 'Age', 'Group', 'MMSE']:
            if p[column].isna().any():
                participant_issues.append({'dataset': ds, 'issue': 'missing_participant_value', 'detail': column})
        if p.participant_id.duplicated().any():
            raise ValueError(f'Duplicate participant IDs in {ds}')
        if p.diagnosis.isna().any():
            raise ValueError(f'Unknown diagnostic label in {ds}')
        for path in sorted(base.rglob('*')):
            if path.is_file():
                manifest.append({'dataset': ds, 'dataset_doi': meta.get('DatasetDOI'),
                                 'path': path.relative_to(args.data_root).as_posix(),
                                 'bytes': path.stat().st_size,
                                 'sha256': '' if args.skip_hashes else digest(path)})
    save_table(manifest, out/'tables'/'file_manifest.csv')
    subjects = save_table(pd.concat(participants, ignore_index=True), out/'tables'/'participants.csv')
    left, right = [p.set_index('participant_id') for p in participants]
    paired = left[['Gender', 'Age', 'Group', 'MMSE']].add_suffix('_closed').join(
        right[['Gender', 'Age', 'Group', 'MMSE']].add_suffix('_photo'), how='outer')
    for field in ['Gender', 'Age', 'Group', 'MMSE']:
        paired[field+'_matches'] = paired[field+'_closed'].eq(paired[field+'_photo'])
    save_table(paired.reset_index(), out/'tables'/'paired_subject_audit.csv')
    demographics = subjects.groupby(['dataset', 'diagnosis']).agg(
        subjects=('participant_id', 'size'), age_mean=('Age', 'mean'), age_sd=('Age', 'std'),
        age_min=('Age', 'min'), age_max=('Age', 'max'), mmse_mean=('MMSE', 'mean'),
        mmse_sd=('MMSE', 'std'), mmse_min=('MMSE', 'min'), mmse_max=('MMSE', 'max'),
        female=('Gender', lambda x: (x == 'F').sum()), male=('Gender', lambda x: (x == 'M').sum())).reset_index()
    save_table(demographics, out/'tables'/'demographics.csv')
    jobs = []
    for ds in cfg['datasets']:
        base = args.data_root/ds
        for source, paths in [('raw', sorted(base.glob('sub-*/eeg/*.set'))),
                              ('author_processed', sorted((base/'derivatives').rglob('*.set')))]:
            if args.limit:
                paths = paths[:args.limit]
            for path in paths:
                sid = next(p for p in path.parts if re.fullmatch(r'sub-\d+', p))
                match = subjects[(subjects.dataset == ds) & (subjects.participant_id == sid)]
                if len(match) != 1:
                    participant_issues.append({'dataset': ds, 'issue': 'orphan_recording', 'detail': str(path)})
                    continue
                jobs.append((path, ds, sid, match.diagnosis.iloc[0], source))
    rows = [[] for _ in range(10)]
    records, channels, quality, bands, windows, events, issues, thresholds, spectra, errors = rows
    issues.extend(participant_issues)
    for i, job in enumerate(jobs, 1):
        print(f'[{i}/{len(jobs)}] {job[1]} {job[2]} {job[4]}', flush=True)
        try:
            result = process_recording(*job, cfg, out)
            rec, ch, q, b, w, ev, iss, extra = result
            rec['path'] = job[0].relative_to(args.data_root).as_posix()
            records.append(rec)
            for dest, values in [(channels, ch), (quality, q), (bands, b), (windows, w), (events, ev), (issues, iss)]:
                dest.extend(values)
            if extra:
                thresholds.extend(extra[0])
                spectra.extend(extra[1])
        except Exception as exc:
            import traceback
            errors.append(dict(dataset=job[1], subject=job[2], source=job[4], error=str(exc), traceback=traceback.format_exc()))
            print(traceback.format_exc(), flush=True)
        if i % 20 == 0:
            save_table(records, out/'tables'/'recordings.csv')
            save_table(errors, out/'tables'/'errors.csv')
    names = ['recordings', 'channel_quality', 'quality_summary', 'bandpower', 'window_quality',
             'event_counts', 'issues', 'threshold_sensitivity', 'spectra', 'errors']
    for name, row in zip(names, rows):
        save_table(row, out/'tables'/f'{name}.csv')
    (out/'run.json').write_text(json.dumps({'config': cfg, 'python': platform.python_version(),
        'platform': platform.platform(), 'elapsed_seconds': time.time()-t0, 'expected_jobs': len(jobs),
        'loaded_jobs': len(records), 'errors': len(errors), 'partial_run': args.limit is not None,
        'data_root': str(args.data_root.resolve()), 'script_sha256': digest(Path(__file__)),
        'config_sha256': digest(args.config)}, indent=2))
    print(f'Completed {len(records)}/{len(jobs)} recordings; {len(errors)} errors; {time.time()-t0:.1f} s', flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
