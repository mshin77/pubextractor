import pytest

from pubextractor import (
    AGREEMENT_COLUMNS,
    disagreements,
    evaluate,
    graph_agreement,
    icc,
    kappa,
    read_coding_sheet,
    unknown_values,
    write_coding_sheet,
)


def pairs(field, extracted, coded):
    left = [{'paper_id': f"S{i}", 'field': field, 'value': v, 'status': 'extracted'}
            for i, v in enumerate(extracted)]
    right = [{'paper_id': f"S{i}", 'field': field, 'value': v} for i, v in enumerate(coded)]
    return left, right


def test_kappa_matches_hand_worked_value():
    # hand-worked: po = 4/6, pe = 0.5, kappa = (4/6 - 0.5) / 0.5 = 1/3
    assert kappa(list('xxyyxy'), list('xyyyxx')) == pytest.approx(1 / 3)


def test_kappa_matches_sklearn():
    metrics = pytest.importorskip('sklearn.metrics')
    a, b = list('aabbcabcca'), list('abbbcacbca')
    assert kappa(a, b) == pytest.approx(metrics.cohen_kappa_score(a, b))


def test_kappa_is_none_when_chance_agreement_is_one():
    assert kappa(['x', 'x'], ['x', 'x']) is None


def test_icc_matches_mean_squares_by_hand():
    # hand-worked mean squares: MSR = 91/24, MSC = 9/8, MSE = 1/8, ICC(2,1) = 44/53
    assert icc([[1, 2], [2, 2], [3, 4], [4, 5]]) == pytest.approx(44 / 53)


def test_icc_matches_shrout_fleiss_table_2():
    # Shrout and Fleiss (1979), Table 2 data and Table 4 ICC(2,1) = .29
    ratings = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9],
               [6, 2, 4, 7]]
    assert icc(ratings) == pytest.approx(0.29, abs=0.005)


def test_evaluate_numeric_field():
    # hand-worked: differences -1, 0, -1, -1; bias -0.75, SD 0.5, limits -0.75 +/- 0.98
    rows = evaluate(*pairs('n', [1, 2, 3, 4], [2, 2, 4, 5]))
    assert list(rows[0]) == list(AGREEMENT_COLUMNS)
    row = rows[0]
    assert row['n_pairs'] == 4
    assert row['agreement'] == pytest.approx(25.0)
    assert row['kappa'] is None
    assert row['icc'] == pytest.approx(44 / 53)
    assert row['mae'] == pytest.approx(0.75)
    assert row['bias'] == pytest.approx(-0.75)
    assert row['lower'] == pytest.approx(-1.73)
    assert row['upper'] == pytest.approx(0.23)


def test_evaluate_categorical_field():
    row = evaluate(*pairs('design', list('xxyyxy'), list('xyyyxx')))[0]
    assert row['agreement'] == pytest.approx(400 / 6)
    assert row['kappa'] == pytest.approx(1 / 3)
    assert (row['icc'], row['mae'], row['bias']) == (None, None, None)


def test_hallucinations_and_omissions():
    extracted, coded = pairs('g', ['a', 'b', None, 'c', 'd'], ['a', 'not_found', 'b', '', 'd'])
    row = evaluate(extracted, coded)[0]
    assert (row['hallucinations'], row['omissions']) == (2, 1)
    assert row['agreement'] == pytest.approx(40.0)


def test_status_not_found_counts_as_no_value():
    extracted, coded = pairs('g', ['a'], ['a'])
    extracted[0].update({'status': 'not_found'})
    assert evaluate(extracted, coded)[0]['omissions'] == 1


def test_numeric_tolerance():
    assert evaluate(*pairs('m', [10.004], [10.0]))[0]['agreement'] == 100.0
    assert evaluate(*pairs('m', [10.4], [10.0]))[0]['agreement'] == 0.0
    assert evaluate(*pairs('m', [10.4], [10.0]), tolerance=0.5)[0]['agreement'] == 100.0


def test_only_shared_keys_are_paired():
    extracted, coded = pairs('m', [1, 2, 3], [1, 2])
    assert evaluate(extracted, coded)[0]['n_pairs'] == 2


def test_graph_agreement():
    manual = [{'case': 'A', 'session': s, 'outcome': y} for s, y in ((1, 10), (2, 20), (3, 30))]
    extracted = [{'case': 'A', 'session': s, 'outcome': y} for s, y in ((1, 11), (2, 18), (4, 40))]
    result = graph_agreement(extracted, manual, y_range=100)
    assert result == {'n_pairs': 2, 'mae': pytest.approx(1.5), 'mae_percent': pytest.approx(1.5),
                      'missing': 1, 'extra': 1}
    assert graph_agreement(extracted, manual)['mae_percent'] == pytest.approx(7.5)


def test_graph_agreement_reads_csv_strings():
    manual = [{'case': 'A', 'session': '1.02', 'outcome': '10'}]
    extracted = [{'case': 'A', 'session': '1', 'outcome': '12.5'}]
    assert graph_agreement(extracted, manual, y_range=50)['mae_percent'] == pytest.approx(5.0)


def test_coding_sheet_round_trip(tmp_path):
    openpyxl = pytest.importorskip('openpyxl')
    records = [{'paper_id': 'S01', 'field': 'design', 'value': 'group', 'status': 'extracted'},
               {'paper_id': 'S01', 'field': 'sample_size', 'value': 46, 'status': 'review'}]
    path = write_coding_sheet(records, tmp_path / 'coding.xlsx')
    book = openpyxl.load_workbook(path)
    sheet = book.active
    header = [cell.value for cell in sheet[1]]
    assert header[-1] == 'coded_value'
    assert [cell.value for cell in sheet['B'][1:]] == ['design', 'sample_size']
    assert sheet.cell(2, len(header)).value is None
    sheet.cell(2, len(header)).value = 'single_case'
    sheet.cell(3, len(header)).value = 46
    book.save(path)
    coded = read_coding_sheet(path)
    assert [(r['field'], r['value']) for r in coded] == [('design', 'single_case'),
                                                         ('sample_size', 46)]
    assert 'coded_value' not in coded[0]
    rows = {row['field']: row for row in evaluate(records, coded)}
    assert rows['design']['agreement'] == 0.0
    assert rows['sample_size']['agreement'] == 100.0


def test_kappa_is_blank_with_one_pair():
    from pubextractor.evaluate import kappa
    assert kappa(['group'], ['single_case']) is None


def test_text_typed_into_a_number_field_counts_as_disagreement():
    from pubextractor.evaluate import evaluate
    extracted = [{'paper_id': p, 'field': 'n', 'value': v} for p, v in (('a', 46), ('b', 60), ('c', 30))]
    coded = [{'paper_id': 'a', 'field': 'n', 'value': 'forty'}, {'paper_id': 'b', 'field': 'n', 'value': 60},
             {'paper_id': 'c', 'field': 'n', 'value': 31}]
    row = evaluate(extracted, coded)[0]
    assert row['kappa'] is None and row['mae'] == 0.5
    assert round(row['agreement'], 1) == 33.3


CODEBOOK = {'quality': {'type': 'category', 'values': ['high', 'medium', 'low']},
            'tools': {'type': 'multi_category', 'values': ['tablet', 'laptop']},
            'notes': {'type': 'text', 'values': []}}


def test_unknown_values_are_exact_codebook_matches():
    records = [{'paper_id': 'S01', 'field': 'quality', 'value': 'high'},
               {'paper_id': 'S02', 'field': 'quality', 'value': 'High'},
               {'paper_id': 'S03', 'field': 'quality', 'value': 'lw'},
               {'paper_id': 'S04', 'field': 'quality', 'value': None},
               {'paper_id': 'S05', 'field': 'tools', 'value': ['tablet', 'phone']},
               {'paper_id': 'S06', 'field': 'notes', 'value': 'anything'}]
    assert [(u['paper_id'], u['value']) for u in unknown_values(records, CODEBOOK)] == [
        ('S02', 'High'), ('S03', 'lw'), ('S05', ['tablet', 'phone'])]


def test_coding_sheet_offers_codebook_values(tmp_path):
    openpyxl = pytest.importorskip('openpyxl')
    records = [{'paper_id': 'S01', 'field': 'quality', 'value': 'high', 'status': 'extracted'},
               {'paper_id': 'S01', 'field': 'notes', 'value': 'pilot', 'status': 'extracted'},
               {'paper_id': 'S02', 'field': 'quality', 'value': 'low', 'status': 'extracted'}]
    codebook = {**CODEBOOK, 'setting': {'type': 'category', 'values': ['school, urban', 'home']}}
    records.append({'paper_id': 'S01', 'field': 'setting', 'value': 'home', 'status': 'extracted'})
    path = write_coding_sheet(records, tmp_path / 'coding.xlsx', codebook)
    book = openpyxl.load_workbook(path)
    sheet = book.active
    rules = sheet.data_validations.dataValidation
    column = openpyxl.utils.get_column_letter(sheet.max_column)
    assert [(rule.formula1, str(rule.sqref)) for rule in rules] == [
        ('codebook!$B$1:$D$1', f'{column}2 {column}4'), ('codebook!$B$2:$C$2', f'{column}5')]
    lists = book['codebook']
    assert lists.sheet_state == 'hidden'
    assert [list(row) for row in lists.iter_rows(values_only=True)] == [
        ['quality', 'high', 'medium', 'low'], ['setting', 'school, urban', 'home', None]]
    assert read_coding_sheet(path)[0]['paper_id'] == 'S01'
    assert write_coding_sheet(records, tmp_path / 'plain.xlsx') and not openpyxl.load_workbook(
        tmp_path / 'plain.xlsx').active.data_validations.dataValidation



def test_multi_choice_values_agree_in_any_order(tmp_path):
    openpyxl = pytest.importorskip('openpyxl')
    extracted = [{'paper_id': 'S01', 'field': 'tools', 'value': ['tablet', 'laptop']},
                 {'paper_id': 'S02', 'field': 'tools', 'value': ['tablet']},
                 {'paper_id': 'S03', 'field': 'tools', 'value': ['laptop']}]
    path = write_coding_sheet(extracted, tmp_path / 'coding.xlsx')
    assert openpyxl.load_workbook(path).active['C2'].value == 'tablet; laptop'
    coded = [{'paper_id': 'S01', 'field': 'tools', 'value': 'Laptop; tablet'},
             {'paper_id': 'S02', 'field': 'tools', 'value': ['tablet']},
             {'paper_id': 'S03', 'field': 'tools', 'value': 'tablet'}]
    rows = evaluate(extracted, coded)
    assert rows[0]['agreement'] == pytest.approx(200 / 3)
    assert [(row['field'], row['agreement']) for row in rows[1:]] == [
        ('tools: laptop', pytest.approx(200 / 3)), ('tools: tablet', pytest.approx(200 / 3))]


def test_two_coders_compare_on_their_own_values(tmp_path):
    openpyxl = pytest.importorskip('openpyxl')
    records = [{'paper_id': 'S01', 'field': 'quality', 'value': None, 'status': 'not_found'},
               {'paper_id': 'S02', 'field': 'quality', 'value': 'low', 'status': 'extracted'},
               {'paper_id': 'S03', 'field': 'quality', 'value': 'high', 'status': 'extracted'}]
    sheets = []
    for name, coded in [('first', ['low', 'low', 'high']), ('second', ['low', 'medium', None])]:
        path = write_coding_sheet(records, tmp_path / f'{name}.xlsx')
        book = openpyxl.load_workbook(path)
        sheet = book.active
        [sheet.cell(row=number, column=sheet.max_column, value=value)
         for number, value in enumerate(coded, start=2)]
        book.save(path)
        sheets.append(read_coding_sheet(path))
    assert 'status' not in sheets[0][0]
    assert evaluate(*sheets)[0]['agreement'] == pytest.approx(100 / 3)
    assert disagreements(*sheets) == [
        {'paper_id': 'S02', 'field': 'quality', 'first': 'low', 'second': 'medium'},
        {'paper_id': 'S03', 'field': 'quality', 'first': 'high', 'second': None}]
    numbers = [{'paper_id': 'S01', 'field': 'n', 'value': '0.50'},
               {'paper_id': 'S02', 'field': 'n', 'value': 12}]
    assert disagreements(numbers, [{'paper_id': 'S01', 'field': 'n', 'value': 0.5},
                                   {'paper_id': 'S02', 'field': 'n', 'value': 13}]) == [
        {'paper_id': 'S02', 'field': 'n', 'first': 12, 'second': 13}]
