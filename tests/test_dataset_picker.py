from ppe_pipeline_api.data import catalog_view
from ppe_pipeline_api.routers import track2_retention


def test_picker_pages_compact_columns(monkeypatch):
    queries = []
    def rows(sql, params):
        queries.append((sql, params))
        return [{'version_id': str(i), 'run_id': 'r'} for i in range(11)]
    monkeypatch.setattr(catalog_view, '_rows', rows)
    monkeypatch.setattr(catalog_view, 'run_numbers', lambda ids: {'r': 95})
    monkeypatch.setattr(catalog_view, 'dataset_run_numbers', lambda ids: {})
    result = catalog_view.dataset_picker(10, 20)
    assert len(result['versions']) == 10
    assert result['next_offset'] == 30
    assert result['versions'][0]['run_number'] == 95
    sql, params = queries[0]
    assert params == (11, 20)
    assert 'SELECT *' not in sql and 'OFFSET' in sql
    assert "WHERE kind='version'" in sql


def test_summary_bypasses_full_record_scan(monkeypatch):
    from ppe_pipeline_api import record_store, dataset_versions
    monkeypatch.setattr(record_store, 'enabled', lambda: True)
    monkeypatch.setattr(dataset_versions, 'listing', lambda *a: (_ for _ in ()).throw(AssertionError('full scan')))
    monkeypatch.setattr(catalog_view, 'dataset_picker', lambda limit, offset: {'versions': [], 'next_offset': None})
    assert track2_retention.list_versions(10, True, 0, session={}) == {'versions': [], 'next_offset': None}


def test_last_page_has_no_next_page(monkeypatch):
    monkeypatch.setattr(catalog_view, '_rows', lambda *a: [])
    monkeypatch.setattr(catalog_view, 'run_numbers', lambda ids: {})
    monkeypatch.setattr(catalog_view, 'dataset_run_numbers', lambda ids: {})
    assert catalog_view.dataset_picker()['next_offset'] is None
