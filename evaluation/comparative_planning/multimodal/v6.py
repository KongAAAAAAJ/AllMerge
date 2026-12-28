"""Build or reuse one archive per load and select across the complete test split."""
from collections import Counter
import json
from types import SimpleNamespace

from . import v2, v5, v6_selection
from .runner import PROTOCOL, predict_archive, resolve_path, save_json, sha256_file

VERSION = 'trace_multimodal_v6'
COMMON = ('method', 'checkpoint_sha256', 'config_sha256', 'dataset_manifest_sha256',
          'inference_seed', 'inference_steps', 'jtp_enabled', 'jtp_config_sha256',
          'control_smoothness', 'control_bounds', 'background_prediction', 'time_s',
          'actual_scoring', 'safety_config')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check_archive(case, meta, reference, scenes):
    settings = meta['settings']
    if (meta['smoke'] or meta['protocol'] != PROTOCOL or settings['physical_cases'] != [case]
            or settings['scenarios'] != scenes or settings['frame_stride'] != 1
            or settings['samples_per_episode'] is not None):
        raise ValueError(f'Expected a complete single-load prediction archive for {case}')
    for key in COMMON:
        if meta[key] != reference[key]:
            raise ValueError(f'{case} differs from reference on {key}')


def prepare_case(cfg, case, root, reference, scenes, replot):
    """Completed predictions and metrics are independently reusable."""
    pred, result = root/'v1', root/'v2'
    if not (pred/'manifest.json').is_file():
        if replot:
            raise FileNotFoundError(f'Missing {case} predictions. Run --v6 first.')
        settings = dict(cfg['multimodal'], physical_cases=[case], scenarios=scenes,
                        frame_stride=1, samples_per_episode=None, output_dir=str(pred))
        print(f'Generating {case} predictions', flush=True)
        predict_archive(cfg, settings, pred, False)
    meta = read_json(pred/'manifest.json')
    check_archive(case, meta, reference['inference'], scenes)
    required = ('manifest.json', 'metrics/candidate_metrics.csv', 'metrics/sample_metrics.csv',
                'metrics/navigation_audit.csv')
    if not all((result/name).is_file() for name in required):
        if replot:
            raise FileNotFoundError(f'Missing {case} metrics. Run --v6 first.')
        print(f'Evaluating {case} task feasibility', flush=True)
        args = SimpleNamespace(source_dir=pred, output_dir=result, replot=True)
        settings = dict(reference['settings'], source_dir=str(pred), output_dir=str(result))
        v2.run(settings, args, metrics_only=True)
    return result


def load_all(cfg, args, out, cases, scenes, src, reference, dataset):
    archives, provenance = {}, {}
    groups = {s: [] for s in scenes}
    for case in cases:
        if reference['inference']['settings']['physical_cases'] == [case]:
            folder = src
        else:
            folder = prepare_case(cfg, case, out/'archives'/case, reference, scenes, args.replot)
        source = read_json(folder/'manifest.json')
        meta = source['inference']
        check_archive(case, meta, reference['inference'], scenes)
        if (source['protocol'] != v2.VERSION or source['task'] != reference['task']
                or source['successors'] != reference['successors']
                or any(source['settings'][key] != reference['settings'][key] for key in ('navigation', 'diversity'))):
            raise ValueError(f'Incompatible V2 evaluation for {case}')
        if meta != read_json(resolve_path(source['source'])/'manifest.json'):
            raise ValueError(f'Mismatched V1 and V2 inference records for {case}')
        data, strata = v5.load_cases(folder, source)
        expected = {(r['scenario'], r['episode_index']): r['samples']
                    for r in dataset['accepted'] if r['physical_case'] == case}
        observed = Counter()
        for s in scenes:
            rows = strata[case, s]
            observed.update((s, r['episode_index']) for r in rows)
            if len({(r['episode_index'], r['frame_index'], r['vehicle_index']) for r in rows}) != len(rows):
                raise ValueError(f'Repeated sample in {case}/{s}')
            groups[s].extend(rows)
        if observed != expected:
            raise ValueError(f'Incomplete test episode coverage for {case}')
        archives[case] = data
        provenance[case] = dict(source=str(folder), frames=meta['frames'], episodes=len(observed),
                                archive_sha256=meta['archive_sha256'], index_sha256=meta['index_sha256'],
                                manifest_sha256=sha256_file(folder/'manifest.json'),
                                sample_sha256=sha256_file(folder/'metrics/sample_metrics.csv'),
                                candidate_sha256=sha256_file(folder/'metrics/candidate_metrics.csv'))
        print(f"Verified {case}: {meta['frames']} frames", flush=True)
    return groups, archives, provenance


def run(cfg, args):
    from .v6_report import publish

    config = cfg['multimodal_v6']
    src = resolve_path(args.source_dir or config['source_dir']).resolve()
    out = resolve_path(args.output_dir or config['output_dir']).resolve()
    reference = read_json(src/'manifest.json')
    if reference['protocol'] != v2.VERSION:
        raise ValueError('V6 requires a V2 reference directory')
    for path in (src, resolve_path(reference['source']).resolve()):
        if out == path or out in path.parents or path in out.parents:
            raise ValueError('Use a separate V6 output directory')
    if (out/'manifest.json').exists():
        if read_json(out/'manifest.json').get('protocol') != VERSION:
            raise FileExistsError('Use a separate V6 directory')
    elif out.exists() and any(p.name != 'archives' for p in out.iterdir()):
        raise FileExistsError('Expected an empty V6 directory or resumable archives')

    meta = reference['inference']
    dataset_path = resolve_path(cfg['open_loop']['dataset_root'])/'manifest.json'
    if sha256_file(dataset_path) != meta['dataset_manifest_sha256']:
        raise ValueError('The fixed test set differs from the reference archive')
    dataset = read_json(dataset_path)
    cases, scenes = config['physical_cases'], dataset['scenarios']
    if not cases or len(set(cases)) != len(cases) or not set(cases) <= set(dataset['physical_cases']):
        raise ValueError('Expected unique physical cases from the fixed test set')
    check_archive(meta['settings']['physical_cases'][0], meta, meta, scenes)
    if not args.replot:
        model = cfg['methods'][meta['method']]
        if (meta['inference_seed'] != cfg['open_loop']['inference_seed']
                or sha256_file(resolve_path(model['checkpoint'])) != meta['checkpoint_sha256']
                or sha256_file(resolve_path(model['config'])) != meta['config_sha256']
                or sha256_file(resolve_path(cfg['jtp_config'])) != meta['jtp_config_sha256']):
            raise ValueError('Current model, seed or JTP configuration differs from the reference')
    rules = dict(cfg['multimodal_v5']['selection'], **config['selection'])
    rules.pop('max_cases_per_scenario')
    overrides = read_json(resolve_path(args.case_list)) if args.case_list else []
    if not isinstance(overrides, list):
        raise ValueError('Expected a JSON array of main cases')
    v6_selection.validate(rules)
    groups, archives, sources = load_all(cfg, args, out, cases, scenes, src, reference, dataset)
    picks = v6_selection.choose(groups, rules, overrides)
    for case, data in archives.items():
        rows = [r for g in picks.values() for r in g if r['physical_case'] == case]
        v5.restore_offsets(data, rows, reference['settings']['diversity'])
    style = dict(reference['settings']['visualization'], endpoint_padding_s=.12)
    info = dict(protocol=VERSION, sources=sources, settings=rules, visualization=style,
                inference={k: meta[k] for k in COMMON}, navigation=reference['settings']['navigation'],
                diversity=reference['settings']['diversity'], vehicles=sum(map(len, groups.values())),
                alternatives={s: max(0, len(g)-1) for s, g in picks.items()},
                manual_cases=[v6_selection.identity(r) for r in overrides])
    info['frames'] = info['vehicles']//3
    info['candidates'] = info['vehicles']*10
    out.mkdir(parents=True, exist_ok=True)
    save_json(out/'manifest.json', dict(info, status='rendering'))
    publish(out, groups, archives, picks, info)
    shortage = [s for s, n in info['alternatives'].items() if n < rules['minimum_alternatives']]
    save_json(out/'manifest.json', dict(info, status='shortfall' if shortage else 'complete'))
    if shortage:
        raise RuntimeError(f'Insufficient distinct alternatives for {shortage}. See {out}/report.md')
    print(f"V6 complete: {info['frames']} frames, {sum(info['alternatives'].values())} alternatives, {out}")
