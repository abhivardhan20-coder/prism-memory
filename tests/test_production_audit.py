"""Production audit regression tests; no real credentials or provider calls."""
import json
import pytest
from fastapi.testclient import TestClient
from prism_memory.api.app import create_app
from prism_memory.storage.store import Store
from prism_memory.policy.access import authenticate
from prism_memory import workbench as wb

@pytest.fixture
def system(monkeypatch):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS",json.dumps({
        "test-owner":{"user_id":"demo-persona","role":"owner","scopes":["general","private"],"sensitivities":["general","private","sensitive"]}}))
    monkeypatch.setenv("PRISM_MODEL_PROVIDER","gemini")
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    monkeypatch.delenv("GROQ_API_KEY",raising=False)
    store=Store(":memory:")
    with TestClient(create_app(store)) as c:
        yield store,c
    store.close()

def h(key="key"):
    return {"Authorization":"Bearer test-owner","Idempotency-Key":key}

def save_statement(c,event="statement",polarity=1,scope="general"):
    text="I decline notifications." if polarity==1 else "I do not decline notifications."
    data={"event_id":event,"user_id":"demo-persona","text":text,"consent":True,
          "occurred_at":"2026-12-12T10:00:00Z","consent_scope":scope,
          "claims":[{"predicate":"decline_notifications","value":"yes","memory_type":"preference","polarity":polarity,"quote":text}]}
    r=c.post("/v1/ingest/message",headers=h(event),json=data)
    assert r.status_code==200,r.text
    return next(b for b in c.get("/v1/beliefs",headers=h()).json()["memories"] if b["scope"]==scope and b["predicate"]=="decline_notifications")

def feedback(c,b,action,value=None):
    return c.post("/v1/feedback",headers=h("feedback-"+action),json={
        "user_id":"demo-persona","memory_id":b["id"],"action":action,
        "event_id":"feedback-"+action,"occurred_at":"2026-12-15T10:00:00Z","value":value})

def test_negative_confirmation_keeps_polarity_and_reinforces(system):
    s,c=system
    old=save_statement(c,polarity=-1)
    assert old["asserted_polarity"]==-1
    r=feedback(c,old,"confirm")
    assert r.status_code==200,r.text
    b=c.get("/v1/beliefs",headers=h()).json()["memories"][0]
    assert b["asserted_polarity"]==-1 and b["epistemic_status"]=="active"
    assert b["assertion_confidence"]>old["assertion_confidence"]
    assert len(b["evidence_ids"])==2

@pytest.mark.parametrize("polarity",[1,-1])
def test_reject_withdraws_approval_without_creating_opposite_evidence(system,polarity):
    s,c=system
    old=save_statement(c,polarity=polarity)
    before=len(s.get_events("demo-persona"))
    r=feedback(c,old,"reject")
    assert r.status_code==200,r.text
    assert r.json()["effect"]=="rejected_approval"
    assert len(s.get_events("demo-persona"))==before
    b=c.get("/v1/beliefs",headers=h()).json()["memories"][0]
    assert b["approval_status"]=="rejected" and b["asserted_polarity"]==polarity
    assert b["evidence_ids"]==old["evidence_ids"]
    result=c.post("/v1/workbench/reason",headers=h(),json={"user_id":"demo-persona","question":"decline_notifications","include_candidates":True}).json()
    assert not result["context"]["memories"]

@pytest.mark.parametrize("value",[None,"yes"])
def test_correction_requires_different_value(system,value):
    s,c=system
    b=save_statement(c)
    assert feedback(c,b,"correct",value).status_code==422
    assert len(s.get_events("demo-persona"))==1

def test_conditional_feedback_refuses_global_correction(monkeypatch):
    from prism_memory.render_host import create_render_app
    token="audit-owner-"+"z"*40
    monkeypatch.setenv("PRISM_DEMO_TOKEN",token)
    app=create_render_app()
    try:
        with TestClient(app) as c:
            headers={"Authorization":"Bearer "+token,"Idempotency-Key":"conditional-review"}
            b=next(b for b in c.get("/v1/beliefs",headers=headers).json()["memories"]
                   if b["predicate"]=="accept_calls_from_contact" and b["context_scope"]=={"counterpart":"contact:b"})
            before=app.state.store.get_events("demo-persona")
            for action in ("confirm","correct"):
                r=c.post("/v1/feedback",headers=headers,json={"user_id":"demo-persona","memory_id":b["id"],
                     "event_id":"wrong-context-"+action,"occurred_at":"2027-01-05T12:00:00Z","action":action,"value":"no"})
                assert r.status_code==409,r.text
            assert app.state.store.get_events("demo-persona")==before
            r=c.post("/v1/memories/"+b["id"]+"/approval",headers=headers,json={"user_id":"demo-persona","approve":False})
            assert r.status_code==200
            all_b=c.get("/v1/beliefs",headers=headers).json()["memories"]
            assert next(x for x in all_b if x["id"]==b["id"])["approval_status"]=="rejected"
            assert next(x for x in all_b if x["predicate"]==b["predicate"] and x["context_scope"]=={"counterpart":"contact:a"})["approval_status"]=="approved"
    finally:app.state.store.close()

def test_inflight_advice_invalidated_on_erasure(system,monkeypatch):
    s,c=system
    b=save_statement(c)
    def provider(instruction,data,schema):
        assert any(x["id"]==b["id"] for x in data["memories"])
        s.erase("demo-persona",b)
        return {"summary":"Old evidence","decision_status":"recommend_action","recommended_action":"Decline notifications.",
                "reasoning":"Old memory supports declining.","cited_memory_ids":[b["id"]],"uncertainties":[],"review_questions":[]}
    monkeypatch.setattr(wb,"selected_provider_json",provider)
    r=c.post("/v1/workbench/reason",headers=h(),json={"user_id":"demo-persona","question":"decline_notifications","allow_external":True})
    assert r.status_code==409,r.text
    assert b["id"] not in r.text
    assert c.get("/v1/beliefs",headers=h()).json()["memories"]==[]

def test_no_stale_recommendation_after_concurrent_policy_change(system,monkeypatch):
    from prism_memory.schema.models import Policy
    s,c=system
    b=save_statement(c)
    def provider(instruction,data,schema):
        s.policy_put(Policy(user_id="demo-persona",policy_id="boundary",text="Review first."))
        return {"summary":"Old evidence","decision_status":"recommend_action","recommended_action":"Decline notifications.",
                "reasoning":"The previously approved preference supported this.","cited_memory_ids":[b["id"]],"uncertainties":[],"review_questions":[]}
    monkeypatch.setattr(wb,"selected_provider_json",provider)
    r=c.post("/v1/workbench/reason",headers=h(),json={"user_id":"demo-persona","question":"decline_notifications","allow_external":True})
    assert r.status_code==409 and b["id"] not in r.text

@pytest.mark.parametrize("config",["{","[]",'{"test-owner":null}','{"test-owner":{"user_id":"u","role":"owner","scopes":"general","sensitivities":[]}}'])
def test_invalid_auth_config_fails_closed(monkeypatch,config):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS",config)
    assert authenticate("test-owner") is None

def test_unicode_user_id_is_safe_and_non_ascii_bearer_denied(monkeypatch):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS",json.dumps({"ascii-token":{"user_id":"persona-\u00e9","role":"owner","scopes":["general"],"sensitivities":["general"]}}))
    p=authenticate("ascii-token")
    assert p and p.can_user("persona-\u00e9") and not p.can_user("different")
    assert authenticate("non-ascii-\u00e9") is None

def test_large_body_rejected_before_decode(system):
    s,c=system
    r=c.post("/v1/ingest/handoff",headers={**h(),"Content-Type":"application/json"},content=b"x"*131073)
    assert r.status_code==413 and not s.get_events("demo-persona")

def test_nan_validation_error_is_json_safe(system):
    s,c=system
    payload={"event_id":"nan","user_id":"demo-persona","text":"I choose x","occurred_at":"2026-12-15T10:00:00Z",
             "consent":True,"claims":[{"predicate":"choice","value":float("nan"),"quote":"I choose x"}]}
    r=c.post("/v1/ingest/message",headers={**h(),"Content-Type":"application/json"},content=json.dumps(payload))
    assert r.status_code==422,r.text
    assert isinstance(r.json()["detail"],list)
    assert not s.get_events("demo-persona")

def test_naive_historical_cutoff_rejected(system):
    _,c=system
    assert c.get("/v1/beliefs",headers=h(),params={"as_of":"2026-12-15T10:00:00"}).status_code==422

def test_hosted_no_implicit_extraction(system,monkeypatch):
    s,c=system
    c.app.state.hosted_demo=True
    monkeypatch.setattr("prism_memory.api.app.Client",lambda:pytest.fail("Implicit extraction must not be invoked"))
    r=c.post("/v1/ingest/message",headers=h(),json={"user_id":"demo-persona","event_id":"statement","text":"I like tea.",
             "consent":True,"occurred_at":"2026-12-15T10:00:00Z"})
    assert r.status_code==422 and not s.get_events("demo-persona")

@pytest.mark.parametrize("endpoint,spend",[("http://example.org/v1","10"),("https://example.org/v1","0"),("file:///tmp/key","10")])
def test_legacy_remote_endpoint_guard(monkeypatch,endpoint,spend):
    from prism_memory.llm.client import Client,RealLLMUnavailable
    monkeypatch.setenv("LLM_MODEL","controlled-test")
    monkeypatch.setenv("LLM_BASE_URL",endpoint)
    monkeypatch.setenv("API_SPEND_LIMIT_USD",spend)
    monkeypatch.setattr("prism_memory.llm.client.httpx.post",lambda *a,**kw:pytest.fail("Unsafe endpoint called"))
    with pytest.raises(RealLLMUnavailable):Client().chat([])

def test_benchmark_provenance(system,monkeypatch):
    _,c=system
    monkeypatch.setenv("RENDER_GIT_COMMIT","current-test-commit")
    r=c.get("/v1/demo/benchmarks",headers=h()).json()
    assert r["release_commit"]=="current-test-commit"
    assert r["provenance_notice"]
    assert r["runs"] and all(x["git_commit"] and x["dataset_hash"] and x["created_at"] for x in r["runs"])
