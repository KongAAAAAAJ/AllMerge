"""Cross-load paper figure, separate alternative albums and traceable PDF links."""
from collections import Counter

from ..reporting import SCENARIO_LABELS
from .runner import save_json, write_csv
from .v2_report import render


def summary(groups, picks, cases):
    for scene, rows in groups.items():
        for case in cases:
            pool = [r for r in rows if r['physical_case'] == case]
            chosen = [r for r in picks[scene] if r['physical_case'] == case]
            alts = [r for r in picks[scene][1:] if r['physical_case'] == case]
            counts = Counter(r['task_modes'] for r in alts)
            yield dict(scenario=scene, physical_case=case, frames=len(pool)//3, vehicles=len(pool),
                       eligible=sum(r['reason'] == 'eligible' for r in pool),
                       main=len(chosen)-len(alts), alternatives=len(alts),
                       episodes=len({r['episode_index'] for r in alts}),
                       **{f'feasible_{i}': counts[i] for i in range(4, 11)},
                       **{f'stage_{i}': sum(r['selection_stage'] == i for r in alts) for i in range(1, 6)})


def figures(folder, data, picks, style):
    scenes = list(picks)
    main = [rows[0] if rows else None for rows in picks.values()]
    render(folder/'multimodal_planning.pdf', [('TRACE', scenes, main)], data, style, by_load=True)
    index = []
    for scene, selected in picks.items():
        if not selected:
            continue
        alt = selected[1:]
        print(f"{scene}: main {selected[0]['physical_case']} / {selected[0]['archive_index']}, "
              f"{len(alt)} alternatives", flush=True)
        album = folder/f'{scene}_candidates.pdf'
        pages = []
        for i in range(0, len(alt), 4):
            chunk = alt[i:i+4]
            pages.append(('TRACE', [scene]*len(chunk), chunk))
        if pages:
            render(album, pages, data, style, extra=True, by_load=True)
        singles = folder/'individual'/scene
        singles.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(selected):
            path = singles/f"{scene}_{r['physical_case']}_sample_{r['archive_index']}_truck_{r['truck']}.pdf"
            render(path, [('TRACE', [scene], [r])], data, style, extra=True, individual=True, by_load=True)
            index.append(dict(r, is_main=i == 0, gallery_position=i or None,
                              page=(i-1)//4+1 if i else 1, row=(i-1)%4+1 if i else scenes.index(scene)+1,
                              album='figures/'+(album.name if i else 'multimodal_planning.pdf'),
                              pdf=path.relative_to(folder.parent).as_posix()))
    return index


def report(out, info, stats, index):
    lines = ['# TRACE V6 — Cross-load scenario galleries', '',
             '[Paper figure](figures/multimodal_planning.pdf) · [Case index](selection/case_index.csv) · '
             '[All scores](selection/case_ranking.csv) · [Load summary](selection/selection_summary.csv)', '',
             f"{info['frames']:,} frames, {info['vehicles']:,} truck plans and {info['candidates']:,} candidates. "
             'The main cases are separate from each album. Load and sample together identify a frame. '
             'The merge-in pool includes examples already on the target lane. '
             'The V4 population table still covers L4 only.', '',
             '| Scenario | Load | Eligible | Main | Alternatives | Alternative episodes |',
             '|---|---|---:|---:|---:|---:|']
    for r in stats:
        lines.append(f"| {r['scenario']} | {r['physical_case']} | {r['eligible']} | {r['main']} | "
                     f"{r['alternatives']} | {r['episodes']} |")
    lines += ['', 'Percentiles are pooled across loads within each scenario. Grades favor feasible mode count. '
              'The score combines the feasible fraction and the harmonic mean of the lateral and speed percentiles.',
              '', 'Stages 1 and 2 cover distinct episodes and then distinct repeat views. Stage 3 relaxes '
              'the episode cap and frame spacing. Stage 4 also removes the percentile floor. Stage 5 admits '
              'four feasible modes only if the minimum is still unmet. See the manifest for thresholds.']
    for scene, count in info['alternatives'].items():
        entries = [r for r in index if r['scenario'] == scene]
        title = SCENARIO_LABELS[scene]
        link = f'[{title}](figures/{scene}_candidates.pdf)' if count else title
        lines.extend(['', f'## {link} — {count} alternatives', ''])
        shortage = info['settings']['minimum_alternatives'] - count
        if shortage > 0:
            lines += [f'**Shortfall of {shortage} alternatives after all selection stages.**', '']
        lines += ['| Page | Load | Sample | Truck | Feasible | Lateral (m) | Speed (m/s) | Grade | Score | Stage |',
                  '|---|---|---:|---:|---:|---:|---:|---|---:|---:|']
        for r in entries:
            page = 'Main' if r['is_main'] else r['page']
            lines.append(f"| {page} | {r['physical_case']} | [{r['archive_index']}]({r['pdf']}) | {r['truck']} "
                         f"| {r['task_modes']}/10 | {r['task_lateral_m']:.3f} | {r['task_velocity_mps']:.3f} "
                         f"| {r['grade']} | {r['score']:.3f} | {r['selection_stage']} |")
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


def publish(out, groups, archives, picks, info):
    folder = out/'selection'
    folder.mkdir(exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    stats = list(summary(groups, picks, info['sources']))
    write_csv(folder/'selection_summary.csv', stats)
    write_csv(folder/'case_ranking.csv', (r for rows in groups.values()
                                        for r in sorted(rows, key=lambda x: x['rank'] or float('inf'))))
    index = figures(out/'figures', archives, picks, info['visualization'])
    write_csv(folder/'case_index.csv', index)
    save_json(folder/'selected_cases.json', [r for r in index if r['is_main']])
    save_json(folder/'alternative_cases.json', [r for r in index if not r['is_main']])
    report(out, info, stats, index)
