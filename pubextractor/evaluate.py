"""Agreement between extracted values and a second coder, per field and per graph point."""
import numpy as np

from .codebook_table import _append_text_row, _openpyxl
from .output import COLUMNS, to_long

AGREEMENT_COLUMNS = ('field', 'n_pairs', 'agreement', 'kappa', 'icc', 'mae', 'bias', 'lower',
                     'upper', 'hallucinations', 'omissions')
SHEET_COLUMNS = (*COLUMNS, 'coded_value')
EMPTY = (None, '', 'not_found')


def kappa(a, b):
    """Cohen's kappa for two raters' labels; None with fewer than two pairs or chance agreement 1."""
    if len(a) != len(b):
        raise ValueError('labels must have equal length')
    if len(a) < 2:
        return None
    labels, codes = np.unique(np.asarray([*a, *b], dtype=str), return_inverse=True)
    table = np.zeros((len(labels), len(labels)))
    np.add.at(table, (codes[:len(a)], codes[len(a):]), 1 / len(a))
    chance = table.sum(axis=1) @ table.sum(axis=0)
    return None if np.isclose(chance, 1) else float((np.trace(table) - chance) / (1 - chance))


def icc(ratings):
    """ICC(2,1) from an n targets by k raters array; None with fewer than two targets.

    Two-way random effects, absolute agreement, single rater: ICC(2,1) of Shrout
    and Fleiss (1979), ICC(A,1) of McGraw and Wong (1996), from the mean squares
    (MSR - MSE) / (MSR + (k - 1) MSE + k (MSC - MSE) / n).
    """
    y = np.asarray(ratings, dtype=float)
    if y.ndim != 2 or y.shape[1] < 2 or not np.isfinite(y).all():
        raise ValueError('ratings must be a finite matrix with at least two raters')
    n, k = y.shape
    if n < 2:
        return None
    rows, cols, grand = y.mean(axis=1), y.mean(axis=0), y.mean()
    msr = k * ((rows - grand) ** 2).sum() / (n - 1)
    msc = n * ((cols - grand) ** 2).sum() / (k - 1)
    mse = ((y - rows[:, None] - cols + grand) ** 2).sum() / ((n - 1) * (k - 1))
    denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denominator) if denominator else None


def _number(value):
    try:
        number = float(value)
        return number if np.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _choices(value):
    items = value if isinstance(value, list) else str(value or '').split(';')
    return {str(item).strip().casefold() for item in items} - {''}


def _option_records(records, options):
    option_rows = []
    for r in records:
        rest = {c: v for c, v in r.items() if c != 'status'}
        chosen = _choices(r.get('value'))
        option_rows += [{**rest, 'field': f"{r['field']}: {option}",
                         'value': 'yes' if option in chosen else 'no'}
                        for option in sorted(options.get(r.get('field'), ()))]
    return option_rows


def _label(value):
    items = value if isinstance(value, list) else str(value).split(';')
    label = '; '.join(sorted(str(item).strip().casefold() for item in items))
    return 'not_found' if value is None else label


def evaluate(extracted, coded, key=('paper_id', 'field'), tolerance=None):
    """Per-field agreement between extracted records and a human-coded sheet.

    Both are long records; the coder's value is in ``value``. Records pair on
    ``key``, the first record per key counting. A pair agrees when both have no
    value, when categories match after case and spaces (multi-choice values as the
    same choices in any order, a coder writing them as ``a; b``), or when numbers are
    equal after rounding to 2 decimals (within ``tolerance`` when given). A
    field is numeric when every extracted value in it reads as a number (a coded
    value that is not a number then counts as a disagreement): it gets ICC(2,1),
    MAE, and Bland-Altman bias with 95% limits (bias +/- 1.96 SD of the
    extracted minus coded differences); any other field gets Cohen's kappa, with
    no value as its own category. A hallucination is an extracted value where
    the coder found nothing (coded ``not_found`` or blank); an omission is a
    value the coder found where extraction gave none (no value or ``not_found``).
    Returns one row per field in ``AGREEMENT_COLUMNS``; agreement is a percent.
    """
    found, truth = {}, {}
    [found.setdefault(tuple(r.get(c) for c in key),
                      None if r.get('status') == 'not_found' or r.get('value') in EMPTY
                      else r['value']) for r in extracted]
    [truth.setdefault(tuple(r.get(c) for c in key),
                      None if r.get('value') in EMPTY else r['value']) for r in coded]
    shared = [k for k in found if k in truth]
    at = key.index('field')
    rows = []
    for name in dict.fromkeys(k[at] for k in shared):
        pairs = [(found[k], truth[k]) for k in shared if k[at] == name]
        given = [a for a, _ in pairs if a is not None]
        numeric = bool(given) and not np.isnan([_number(a) for a in given]).any()
        numbers = np.asarray([[_number(v) for v in pair] for pair in pairs if None not in pair]
                             ).reshape(-1, 2)
        numbers = numbers[~np.isnan(numbers).any(axis=1)]
        difference = numbers[:, 0] - numbers[:, 1]
        close = (np.abs(difference) <= tolerance if tolerance is not None
                 else np.round(numbers[:, 0], 2) == np.round(numbers[:, 1], 2))
        labels = np.asarray([[_label(v) for v in pair] for pair in pairs])
        agree = (sum(pair == (None, None) for pair in pairs) + close.sum() if numeric
                 else (labels[:, 0] == labels[:, 1]).sum())
        spread = 1.96 * difference.std(ddof=1) if len(difference) > 1 else None
        bias = float(difference.mean()) if numeric and len(difference) else None
        stats = ({'icc': icc(numbers),
                  'mae': float(np.abs(difference).mean()) if len(difference) else None, 'bias': bias,
                  'lower': None if spread is None else bias - spread,
                  'upper': None if spread is None else bias + spread}
                 if numeric else {'kappa': kappa(labels[:, 0], labels[:, 1])})
        rows.append({**dict.fromkeys(AGREEMENT_COLUMNS), 'field': name, 'n_pairs': len(pairs),
                     'agreement': 100 * float(agree) / len(pairs), **stats,
                     'hallucinations': sum(a is not None and b is None for a, b in pairs),
                     'omissions': sum(a is None and b is not None for a, b in pairs)})
    multi = {r['field'] for r in extracted if isinstance(r.get('value'), list)}
    options = {name: set() for name in multi}
    for r in [*extracted, *coded]:
        options.get(r.get('field'), set()).update(_choices(r.get('value')))
    option_extracted = _option_records(extracted, options)
    option_coded = _option_records(coded, options)
    return rows + (evaluate(option_extracted, option_coded, key=key) if multi else [])


def _points(rows):
    return {(str(r['case']), round(float(r['session']))): float(r['outcome']) for r in rows}


def graph_agreement(extracted_rows, manual_rows, y_range=None):
    """Point-level error of extracted graph rows against a manual digitizer.

    Points pair on ``case`` and ``session`` (rounded to a whole session).
    Returns ``n_pairs``, ``mae`` in outcome units, ``mae_percent`` of
    ``y_range`` (the y-axis top minus bottom; the span of the manual outcomes
    when not given), ``missing`` manual points with no extracted point, and
    ``extra`` extracted points with no manual point.
    """
    found, manual = _points(extracted_rows), _points(manual_rows)
    shared = [k for k in manual if k in found]
    mae = float(np.mean([abs(found[k] - manual[k]) for k in shared])) if shared else None
    span = y_range or (np.ptp(list(manual.values())) if manual else None)
    return {'n_pairs': len(shared), 'mae': mae,
            'mae_percent': 100 * mae / span if mae is not None and span else None,
            'missing': len(manual) - len(shared), 'extra': len(found) - len(shared)}


def write_coding_sheet(records, path, codebook=None):
    """Write records as an .xlsx for a second coder: the long columns and an empty ``coded_value``.

    Returns the path written.
    """
    openpyxl = _openpyxl()
    from openpyxl.worksheet.datavalidation import DataValidation
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = 'coding'
    sheet.append(list(SHEET_COLUMNS))
    rows = to_long(records)
    for row in rows:
        line = ['; '.join(map(str, v)) if isinstance(v, list) else v for v in row.values()]
        _append_text_row(sheet, [v if v is None or isinstance(v, (str, int, float)) else str(v)
                                 for v in line])
    coded_column = openpyxl.utils.get_column_letter(len(SHEET_COLUMNS))
    categories = {name: field['values'] for name, field in (codebook or {}).items()
                  if field['type'] == 'category' and any(row['field'] == name for row in rows)}
    lists = book.create_sheet('codebook')
    lists.sheet_state = 'hidden'
    for number, (name, values) in enumerate(categories.items(), start=1):
        _append_text_row(lists, [name, *values])
        last_column = openpyxl.utils.get_column_letter(len(values) + 1)
        cells = [f'{coded_column}{line}' for line, row in enumerate(rows, start=2)
                 if row['field'] == name]
        rule = DataValidation(type='list', formula1=f'codebook!$B${number}:${last_column}${number}',
                              allow_blank=True, showErrorMessage=True,
                              error=f'Pick a {name} value from the codebook list.',
                              sqref=' '.join(cells))
        sheet.add_data_validation(rule)
    sheet.freeze_panes = 'A2'
    book.save(path)
    return path


def read_coding_sheet(path):
    """Coded records from a filled coding sheet, with the coder's ``coded_value`` as ``value``.

    The extraction's ``status`` is left out, so two coders' sheets compare on
    their own values: ``evaluate(read_coding_sheet(first), read_coding_sheet(second))``.
    """
    book = _openpyxl().load_workbook(path, read_only=True, data_only=True)
    lines = list(book.worksheets[0].iter_rows(values_only=True))
    book.close()
    header = lines[0] if lines else ()
    missing = [column for column in ('paper_id', 'field', 'coded_value') if column not in header]
    if missing:
        raise ValueError(f"coding sheet is missing columns: {', '.join(missing)}")
    rows = [dict(zip(lines[0], line)) for line in lines[1:] if any(v is not None for v in line)]
    return [{**{c: v for c, v in row.items() if c not in ('coded_value', 'status')},
             'value': row.get('coded_value')} for row in rows]


def disagreements(first, second, key=('paper_id', 'field')):
    firsts, seconds = {}, {}
    for r in first:
        firsts.setdefault(tuple(r.get(c) for c in key), None if r.get('value') in EMPTY else r['value'])
    for r in second:
        seconds.setdefault(tuple(r.get(c) for c in key), None if r.get('value') in EMPTY else r['value'])
    shared = [k for k in firsts if k in seconds]
    same_number = [np.round(_number(firsts[k]), 2) == np.round(_number(seconds[k]), 2) for k in shared]
    return [{**dict(zip(key, k)), 'first': firsts[k], 'second': seconds[k]}
            for k, number in zip(shared, same_number)
            if not number and _label(firsts[k]) != _label(seconds[k])]
