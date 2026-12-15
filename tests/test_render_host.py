import importlib.util
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from prism_memory.render_host import create_render_app
from prism_memory.api.app import create_app
from prism_memory.storage.store import Store

TOKEN = 'local-test-only-' + 'x' * 40


def test_render_requires_secret(monkeypatch):
    monkeypatch.delenv('PRISM_DEMO_TOKEN', raising=False)
    with pytest.raises(RuntimeError, match='PRISM_DEMO_TOKEN'):
        create_render_app()


def test_render_demo_reseeds_and_authenticates(monkeypatch):
    monkeypatch.setenv('PRISM_DEMO_TOKEN', TOKEN)
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', '{}')
    monkeypatch.delenv('LLM_MODEL', raising=False)
    monkeypatch.setenv('API_SPEND_LIMIT_USD', '0')
    app = create_render_app()
    try:
        with TestClient(app) as client:
            assert client.get('/healthz').json()['storage'] == 'ephemeral'
            assert client.get('/').url.path == '/demo'
            assert client.get('/demo').headers['cache-control'] == 'no-store'
            assert client.get('/demo').headers['x-frame-options']=='DENY'
            assert "frame-ancestors 'none'" in client.get('/demo').headers['content-security-policy']
            assert TOKEN not in client.get('/demo').text
            assert client.get('/v1/beliefs').status_code == 401
            headers = {'Authorization': f'Bearer {TOKEN}'}
            assert client.get('/v1/beliefs?user_id=other', headers=headers).status_code == 403
            assert client.get('/v1/demo/story', headers=headers).json()['story']
            assert client.get('/v1/demo/benchmarks', headers=headers).json()['runs']
            assert client.post('/v1/context/query', headers=headers, json={'user_id':'demo-persona','query':'decline_meeting_calls'}).json()['authorization'] == 'not_determined_by_memory'
    finally:
        app.state.store.close()


def test_health_reports_db_failure():
    store = Store(':memory:')
    app = create_app(store)
    with TestClient(app) as client:
        assert client.get('/healthz').status_code == 200
        store.close()
        assert client.get('/healthz').status_code == 503


def test_keepalive_url_and_probe(monkeypatch):
    spec = importlib.util.spec_from_file_location('keepalive', Path(__file__).resolve().parents[1] / 'scripts/keepalive.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.health_url('https://example.com/') == 'https://example.com/healthz'
    for bad in ('http://example.com', 'https://user:pass@example.com', 'https://example.com/a', 'https://example.com/?token=x'):
        with pytest.raises(ValueError):mod.health_url(bad)
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, n): return json.dumps({'status': 'ok'}).encode()
    monkeypatch.setattr(mod, 'urlopen', lambda *args, **kwargs: Response())
    assert mod.probe('https://example.com/healthz')['status'] == 'ok'
