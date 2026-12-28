"""Format TRACE multi-panel quality tables for LaTeX and CSV."""
from ..reporting import _latex, write_csv


def cells(row, columns):
    result = dict(physical_case=row['physical_case'], scenario=row['scenario'])
    for key in columns:
        value = row[key]
        if value is None:
            result[key] = '--'
        elif key.startswith('mean_'):
            result[key] = f'{value:.3f}'
        elif key.endswith(('_pct', '_pp')):
            result[key] = f'{value:.2f}'
        else:
            result[key] = str(value)
    return result


def panel(rows, columns):
    lines = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'r'*len(columns) + '@{}}',
             r'\toprule', 'Scenario & ' + ' & '.join(columns.values()) + r' \\', r'\midrule']
    case = None
    for row in rows:
        if row['physical_case'] != case:
            case = row['physical_case']
            lines.append(r'\multicolumn{' + str(1+len(columns)) + r'}{@{}l}{' + _latex(case) + r'} \\')
        label = row['scenario'].replace('_', '-').capitalize()
        if label == 'Overall':
            lines.append(r'\midrule')
        lines.append(' & '.join([_latex(label)] + [row[k] for k in columns]) + r' \\')
    return lines + [r'\bottomrule', r'\end{tabular*}']


def table(folder, stats, filename, caption, label, columns, note, extra_panels=()):
    all_columns = dict(columns)
    for _, fields in extra_panels:
        all_columns.update(fields)
    rows = [cells(row, all_columns) for row in stats]
    write_csv(folder/(filename+'.csv'), rows)
    tex = [r'\begin{table*}[t]', r'\centering', r'\caption{'+caption+'}', r'\label{'+label+'}',
           r'\small', r'\setlength{\tabcolsep}{3pt}', *panel(rows, columns)]
    for title, fields in extra_panels:
        tex += [r'\par\medskip', title + r'\par\smallskip', *panel(rows, fields)]
    tex += [r'\par\smallskip', r'\begin{minipage}{\linewidth}\footnotesize', note,
            r'\end{minipage}', r'\end{table*}']
    (folder/(filename+'.tex')).write_text('\n'.join(tex)+'\n', encoding='utf8')
