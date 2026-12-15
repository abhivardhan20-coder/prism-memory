import json
import pytest
from fastapi.testclient import TestClient
from prism_memory.api.app import create_app
from prism_memory.storage.store import Store
from prism_memory import workbench as wb

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS",json.dumps({
        "owner":{"user_id":"demo-persona","role":"owner","scopes":["general","private"],"sensitivities":["general","private","sensitive"]},
        "reader":{"user_id":"demo-persona","role":"reader","scopes":["general"],"sensitivities":["general"]}}))
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    monkeypatch.delenv("PRISM_GEMINI_ENABLED",raising=False)
    monkeypatch.setenv("PRISM_MODEL_PROVIDER","gemini")
    store=Store(":memory:")
    with TestClient(create_app(store)) as c:
        yield c
    store.close()

def h(token="owner", key="snapshot"):
    return {"Authorization":"Bearer "+token,"Idempotency-Key":key}

def snapshot(**changes):
    o={"event_id":"edit-1","user_id":"demo-persona","recording_id":"edit-1","media_start_s":0,
       "duration_s":30,"recording_start":"2026-12-15T10:00:00Z","activity":"meeting","place":"office",
       "quality":0.95,"consent":True,"signals":{"audio":"speech"},"unavailable":{"audio":"denied"},
       "claims":[{"predicate":"decline_meeting_calls","value":"yes","source_class":"user_action","quality":0.9}]}
    o.update(changes)
    return o

def test_preview_no_write_and_commit(client):
    body={"snapshot":snapshot(),"question":"decline_meeting_calls","include_candidates":True}
    r=client.post("/v1/workbench/validate",json=body,headers=h())
    assert r.status_code==200,r.text
    assert r.json()["normalized_snapshot"]["quality"]==0.67
    assert r.json()["normalized_snapshot"]["signals"]["audio"] is None
    assert not client.get("/v1/beliefs",headers=h()).json()["memories"]
    r=client.post("/v1/workbench/run",json=body,headers=h())
    assert r.status_code==200,r.text
    j=r.json()
    assert j["ingested"] and not j["context"]["memories"]
    assert j["observation_memories"]
    assert j["assessment"]["review_state"]=="insufficient_evidence"
    assert j["observation_assessment"]["review_state"]=="review_candidates"
    assert j["memory_basis"]=="pre_observation"
    assert j["assessment"]["decision_confidence"] is None
    assert j["authorization"]==wb.AUTHORIZATION
    assert j["model_assistance"]["state"]=="not_requested"
    r=client.post("/v1/workbench/run",json=body,headers=h())
    assert r.status_code==200 and not r.json()["ingested"]
    assert r.json()["model_assistance"]["state"]=="skipped_duplicate"
    changed={"snapshot":snapshot(place="home")}
    assert client.post("/v1/workbench/run",json=changed,headers=h()).status_code==422

@pytest.mark.parametrize("changes,code",[
    ({"user_id":"other"},403),({"consent":False},403),({"duration_s":31},422),
    ({"channel":"authenticated_user"},422),({"unknown_field":1},422),
    ({"claims":[{"predicate":"bad","value":True,"source_class":"explicit_user"}]},422),
    ({"claims":[{"predicate":"bad","value":True,"memory_type":"policy","source_class":"ambient_speech"}]},422),
    ({"claims":[None]},422)])
def test_invalid(client,changes,code):
    assert client.post("/v1/workbench/run",json={"snapshot":snapshot(**changes)},headers=h()).status_code==code

def test_auth(client):
    assert client.get("/v1/workbench/status").status_code==401
    assert client.get("/v1/workbench/status",headers=h("reader")).status_code==403
    assert not client.get("/v1/workbench/status",headers=h()).json()["gemini"]["enabled"]

def test_no_key_falls_back(client):
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"meeting","allow_external":True},headers=h())
    assert r.status_code==200,r.text
    assert r.json()["model_assistance"]["state"]=="unavailable"
    assert r.json()["assessment"]["review_state"]=="insufficient_evidence"

def model_advice(summary="No evidence", cited=(), status="request_clarification",
                 action="Ask the user to confirm the preference.", reasoning="The available approved evidence is insufficient to justify a personalized action."):
    return {"summary":summary,"decision_status":status,"recommended_action":action,
            "reasoning":reasoning,"cited_memory_ids":list(cited),"uncertainties":[],"review_questions":[]}

def test_provider_evidence_validation(client,monkeypatch):
    monkeypatch.setattr(wb,"gemini_json",lambda *a:model_advice(summary="Unverified",cited=["fake"],status="recommend_action"))
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"meeting","allow_external":True},headers=h())
    assert r.status_code==200 and r.json()["model_assistance"]["state"]=="invalid_output"
    monkeypatch.setattr(wb,"gemini_json",lambda *a:model_advice())
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"meeting","allow_external":True},headers=h())
    assert r.json()["model_assistance"]["state"]=="completed"

def test_extraction_review_only(client,monkeypatch):
    source="I prefer tea."
    monkeypatch.setattr(wb,"gemini_json",lambda *a:{"claims":[{"predicate":"drink","value":"tea","memory_type":"preference","quote":source}]})
    payload={"user_id":"demo-persona","text":source,"allow_external":True}
    r=client.post("/v1/workbench/extract",json=payload,headers=h())
    assert r.status_code==200 and r.json()["requires_user_review"]
    assert not client.get("/v1/beliefs",headers=h()).json()["memories"]
    assert client.post("/v1/workbench/extract",json={**payload,"allow_external":False},headers=h()).status_code==403

def test_no_private_memory_sent(client,monkeypatch):
    for scope in ["general","private"]:
        text="I prefer tea."
        r=client.post("/v1/ingest/message",headers=h(key=scope),json={"user_id":"demo-persona","event_id":scope,"text":text,"occurred_at":"2026-12-15T10:00:00Z","consent":True,"consent_scope":scope,"claims":[{"predicate":"drink","value":"tea","quote":text,"memory_type":"preference"}]})
        assert r.status_code==200,r.text
    def model(instruction,data,schema):
        assert data["memories"]
        assert len(data["memories"])==1
        return model_advice(summary="Evidence exists",cited=[data["memories"][0]["id"]],
                            status="recommend_action",action="Offer tea in the morning.",
                            reasoning="The approved statement records a preference for tea.")
    monkeypatch.setattr(wb,"gemini_json",model)
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"drink tea","allow_external":True},headers=h())
    assert r.status_code==200 and r.json()["model_assistance"]["state"]=="completed"


def test_two_distinct_snapshots_ignore_seeded_meeting(client):
    meeting = {"snapshot":snapshot(),"include_candidates":True}
    first = client.post("/v1/workbench/run",json=meeting,headers=h(key="meeting")).json()
    assert first["query"]["mode"] == "snapshot"
    assert {b["predicate"] for b in first["observation_memories"]} == {"decline_meeting_calls"}
    library = snapshot(event_id="library",recording_id="library",activity="studying",place="library",
        claims=[{"predicate":"studies_in_quiet_library","value":"yes","source_class":"user_action","quality":0.95},
                {"predicate":"mutes_notifications_while_studying","value":"yes","source_class":"user_action","quality":0.95},
                {"predicate":"study_session_location","value":"library","memory_type":"spatial","source_class":"sensor_context"}])
    body={"snapshot":library,"include_candidates":True}
    r=client.post("/v1/workbench/run",json=body,headers=h(key="library"))
    assert r.status_code==200,r.text
    data=r.json()
    expected={c["predicate"] for c in library["claims"]}
    assert data["context"]["memories"] == []
    assert {b["predicate"] for b in data["observation_memories"]} == expected
    assert "decline_meeting_calls" not in data["assessment"]["summary"]
    assert data["assessment"]["review_state"]=="insufficient_evidence"
    assert data["observation_assessment"]["review_state"]=="review_candidates"
    assert all(any("library" in e["source_event_ids"] for e in b["evidence_summary"]) for b in data["observation_memories"])
    # A custom question may intentionally retrieve older evidence, but cannot replace this event's receipt.
    custom=client.post("/v1/workbench/run",json={**body,"question":"decline_meeting_calls"},headers=h(key="library"))
    assert custom.status_code==200,custom.text
    assert not custom.json()["ingested"]
    assert {b["predicate"] for b in custom.json()["context"]["memories"]}=={"decline_meeting_calls"}
    assert {b["predicate"] for b in custom.json()["observation_memories"]}==expected
    # Natural language is matched against split predicates, not generic memory words.
    q={"user_id":"demo-persona","question":"What can we infer about studying in a quiet library?","include_candidates":True}
    data=client.post("/v1/workbench/reason",json=q,headers=h()).json()
    assert data["context"]["memories"]
    assert all(b["predicate"] in expected for b in data["context"]["memories"])
    data=client.post("/v1/workbench/reason",json={**q,"question":"What can you infer about the user?"},headers=h()).json()
    assert data["context"]["memories"]==[]

def test_snapshot_without_claims_never_falls_back_to_demo(client):
    client.post("/v1/workbench/run",json={"snapshot":snapshot(),"include_candidates":True},headers=h(key="prior"))
    r=client.post("/v1/workbench/run",json={"snapshot":snapshot(event_id="empty",recording_id="empty",activity="unknown",place="unknown",signals={},unavailable={},claims=[]),"include_candidates":True},headers=h(key="empty"))
    assert r.status_code==200,r.text
    j=r.json()
    assert j["ingested"] and j["observation_memories"]==[] and j["context"]["memories"]==[]
    assert j["assessment"]["review_state"]=="insufficient_evidence"

def test_receipt_includes_candidates_when_retrieval_excludes_them(client):
    r=client.post("/v1/workbench/run",json={"snapshot":snapshot()},headers=h())
    assert r.status_code==200,r.text
    assert r.json()["context"]["memories"]==[]
    assert len(r.json()["observation_memories"])==1
    assert r.json()["observation_assessment"]["review_state"]=="review_candidates"

def test_private_snapshot_does_not_send_auto_question_to_provider(client,monkeypatch):
    def unexpected(*args):
        pytest.fail("Private snapshot must never call the model")
    monkeypatch.setattr(wb,"gemini_json",unexpected)
    r=client.post("/v1/workbench/run",json={"snapshot":snapshot(consent_scope="private"),"allow_external":True,"include_candidates":True},headers=h())
    assert r.status_code==200,r.text
    assert r.json()["model_assistance"]["state"]=="not_requested"
    assert r.json()["observation_memories"]

@pytest.mark.parametrize("status,body,expected,detail",[
    (400,{"error":{"details":[{"reason":"API_KEY_INVALID"}]}},401,"API key"),
    (403,{},403,"denied access"),
    (404,{},404,"model was not found"),
    (429,{},429,"quota"),
    (500,{},502,"provider request failed"),
])
def test_sanitized_provider_errors(status,body,expected,detail):
    import httpx
    error=wb.provider_failure(httpx.Response(status,json=body))
    assert error.status_code==expected and detail in error.detail


@pytest.fixture
def provider_config(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY","test-key-not-real")
    monkeypatch.setenv("PRISM_GEMINI_ENABLED","true")
    monkeypatch.setenv("PRISM_GEMINI_MODEL","gemini-3.5-flash")
    monkeypatch.setenv("PRISM_GEMINI_FALLBACK_MODEL","gemini-3.5-flash-lite")
    monkeypatch.setenv("PRISM_GEMINI_CALLS_PER_HOUR","20")
    monkeypatch.setattr(wb,"_calls",wb.deque())
    monkeypatch.setattr(wb,"_verified_model",None)
    monkeypatch.setattr(wb.time,"sleep",lambda _:None)

def test_transport_timeout_retry_and_thinking(provider_config,monkeypatch):
    import httpx
    replies=[httpx.Response(503),httpx.Response(200,json={"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":'{"ok":true}'}]}}]})]
    attempts=[]
    class FakeClient:
        def __init__(self,**kw):
            assert kw["timeout"].read > 30
            assert kw["follow_redirects"] is False
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def post(self,url,headers,json):
            assert headers["x-goog-api-key"]=="test-key-not-real"
            assert json["generationConfig"]["thinkingConfig"]=={"thinkingLevel":"low"}
            attempts.append(url)
            return replies.pop(0)
    monkeypatch.setattr(wb.httpx,"Client",FakeClient)
    result=wb.gemini_json("test",{},wb.ProbeResult.model_json_schema())
    assert result=={"ok":True}
    assert len(attempts)==len(wb._calls)==2
    assert attempts[0].endswith("/gemini-3.5-flash:generateContent")
    assert attempts[1].endswith("/gemini-3.5-flash-lite:generateContent")
    assert wb.provider_metadata(result)=={"model":"gemini-3.5-flash-lite","configured_model":"gemini-3.5-flash","fallback_used":True,"attempts":2}
    assert wb.model_status()["connection_verified"]
    assert not wb.model_status()["primary_connection_verified"]

def test_read_timeout_does_not_repeat_billed_request(provider_config,monkeypatch):
    import httpx
    from fastapi import HTTPException
    class FakeClient:
        def __init__(self,**kw): pass
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def post(self,*a,**kw): raise httpx.ReadTimeout("simulated timeout")
    monkeypatch.setattr(wb.httpx,"Client",FakeClient)
    with pytest.raises(HTTPException) as e:
        wb.gemini_json("test",{},wb.ProbeResult.model_json_schema())
    assert e.value.status_code==504
    assert len(wb._calls)==1

def test_probe_is_explicit_and_uses_no_persona_data(client,monkeypatch):
    calls=[]
    def model(instruction,data,schema):
        calls.append(data)
        return {"ok":True}
    monkeypatch.setattr(wb,"gemini_json",model)
    assert client.post("/v1/workbench/model-check",json={},headers=h()).status_code==403
    assert client.post("/v1/workbench/model-check",json={"allow_external":True},headers=h("reader")).status_code==403
    r=client.post("/v1/workbench/model-check",json={"allow_external":True},headers=h())
    assert r.status_code==200 and r.json()["state"]=="completed"
    assert calls==[{"test":"PRISM synthetic connectivity probe"}]

def test_advice_retry_never_recommits_observation(client,monkeypatch):
    from fastapi import HTTPException
    body={"snapshot":snapshot(),"include_candidates":True}
    r=client.post("/v1/workbench/run",json=body,headers=h())
    assert r.status_code==200
    before=client.get("/v1/beliefs",headers=h()).json()["memories"]
    request={"user_id":"demo-persona","event_id":"edit-1","include_candidates":True,"allow_external":True}
    def timeout(*a): raise HTTPException(504,"simulated timeout")
    monkeypatch.setattr(wb,"gemini_json",timeout)
    r=client.post("/v1/workbench/advise-observation",json=request,headers=h())
    assert r.status_code==200 and r.json()["model_assistance"]["http_status"]==504
    monkeypatch.setattr(wb,"gemini_json",lambda *a:model_advice(summary="No approved evidence"))
    r=client.post("/v1/workbench/advise-observation",json=request,headers=h())
    assert r.status_code==200 and r.json()["model_assistance"]["state"]=="completed"
    assert client.get("/v1/beliefs",headers=h()).json()["memories"]==before
    assert client.post("/v1/workbench/advise-observation",json={**request,"allow_external":False},headers=h()).status_code==403
    assert client.post("/v1/workbench/advise-observation",json={**request,"event_id":"unknown"},headers=h()).status_code==404

def test_advice_retry_private_observation_stays_local(client,monkeypatch):
    r=client.post("/v1/workbench/run",json={"snapshot":snapshot(consent_scope="private")},headers=h())
    assert r.status_code==200
    def unexpected(*a): pytest.fail("Private data cannot be exported")
    monkeypatch.setattr(wb,"gemini_json",unexpected)
    r=client.post("/v1/workbench/advise-observation",json={"user_id":"demo-persona","event_id":"edit-1","allow_external":True},headers=h())
    assert r.status_code==200 and r.json()["model_assistance"]["state"]=="not_requested"


@pytest.mark.parametrize("change",[
    {"reasoning":""},
    {"reasoning":"   "},
    {"recommended_action":""},
    {"decision_status":"execute"},
    {"decision_status":"recommend_action"},
    {"cited_memory_ids":["fabricated"]},
])
def test_action_and_reasoning_are_validated(client,monkeypatch,change):
    monkeypatch.setattr(wb,"gemini_json",lambda *a:{**model_advice(),**change})
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"meeting","allow_external":True},headers=h())
    assert r.status_code==200,r.text
    assert r.json()["model_assistance"]["state"]=="invalid_output"
    assert "output" not in r.json()["model_assistance"]

def test_missing_reasoning_or_action_is_not_accepted(client,monkeypatch):
    for field in ("reasoning","recommended_action","decision_status","cited_memory_ids"):
        out=model_advice()
        del out[field]
        monkeypatch.setattr(wb,"gemini_json",lambda *a:out)
        r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"meeting","allow_external":True},headers=h())
        assert r.json()["model_assistance"]["state"]=="invalid_output"

def test_decision_has_grounded_references_and_server_authority(client,monkeypatch):
    statement="I prefer tea in the morning."
    r=client.post("/v1/ingest/message",headers=h(key="tea"),json={"user_id":"demo-persona","event_id":"tea",
        "text":statement,"occurred_at":"2026-12-15T10:00:00Z","consent":True,
        "claims":[{"predicate":"morning_drink","value":"tea","quote":statement,"memory_type":"preference"}]})
    assert r.status_code==200,r.text
    before=client.get("/v1/beliefs",headers=h()).json()["memories"]
    def provider(instruction,data,schema):
        assert "WHY" in instruction
        assert set(("recommended_action","reasoning","decision_status","cited_memory_ids"))<=set(schema["required"])
        assert data["situation"]=={"activity":"breakfast"}
        assert len(data["memories"])==1
        memory=data["memories"][0]
        return model_advice(summary="Tea is supported by an explicit preference.",
            cited=[memory["id"],memory["id"]],status="recommend_action",
            action="Offer tea as an option.",reasoning="The approved morning-drink memory records tea; offer it rather than ordering automatically.")
    monkeypatch.setattr(wb,"gemini_json",provider)
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"morning_drink tea",
        "context":{"activity":"breakfast"},"allow_external":True},headers=h())
    assert r.status_code==200,r.text
    m=r.json()["model_assistance"]
    assert m["state"]=="completed" and m["advisory_only"] and m["requires_action_approval"]
    assert m["authorization"]==wb.AUTHORIZATION
    assert m["output"]["recommended_action"]=="Offer tea as an option."
    assert "approved morning-drink memory" in m["output"]["reasoning"]
    assert len(m["output"]["cited_memory_ids"])==1
    assert m["supporting_memories"][0]["id"]==m["output"]["cited_memory_ids"][0]
    assert m["supporting_memories"][0]["confidence"]==before[0]["confidence"]
    assert client.get("/v1/beliefs",headers=h()).json()["memories"]==before

def test_no_evidence_returns_reasoned_clarification_and_local_fallback(client,monkeypatch):
    monkeypatch.setattr(wb,"gemini_json",lambda *a:model_advice())
    r=client.post("/v1/workbench/run",json={"snapshot":snapshot(),"include_candidates":True},headers=h())
    j=r.json()
    assert j["assessment"]["recommended_next_step"]
    assert j["assessment"]["decision_rationale"]
    r=client.post("/v1/workbench/advise-observation",json={"user_id":"demo-persona","event_id":"edit-1",
        "include_candidates":True,"allow_external":True},headers=h())
    m=r.json()["model_assistance"]
    assert m["state"]=="completed"
    assert m["output"]["decision_status"]=="request_clarification"
    assert m["output"]["reasoning"]
    assert m["supporting_memories"]==[]


@pytest.mark.parametrize("first_status,second_status,backup,expected_attempts,expected_status",[
    (503,503,"gemini-3.5-flash-lite",2,503),
    (503,429,"gemini-3.5-flash-lite",2,429),
    (429,503,"gemini-3.5-flash-lite",1,429),
    (401,503,"gemini-3.5-flash-lite",1,401),
    (503,503,"",2,503),
])
def test_failover_is_bounded_and_preserves_nontransient_errors(provider_config,monkeypatch,first_status,second_status,backup,expected_attempts,expected_status):
    import httpx
    from fastapi import HTTPException
    monkeypatch.setenv("PRISM_GEMINI_MODEL","gemini-flash-latest")
    monkeypatch.setenv("PRISM_GEMINI_FALLBACK_MODEL",backup)
    replies=[httpx.Response(first_status),httpx.Response(second_status)]
    urls=[]
    class FakeClient:
        def __init__(self,**kw): pass
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def post(self,url,headers,json):
            urls.append(url)
            return replies.pop(0)
    monkeypatch.setattr(wb.httpx,"Client",FakeClient)
    with pytest.raises(HTTPException) as e:
        wb.gemini_json("test",{},wb.ProbeResult.model_json_schema())
    assert e.value.status_code==expected_status
    assert len(urls)==len(wb._calls)==expected_attempts
    if expected_attempts==2:
        assert urls[1].endswith("/"+(backup or "gemini-flash-latest")+":generateContent")
        assert "Primary gemini-flash-latest returned HTTP 503" in e.value.detail

def test_probe_reports_real_backup_model(client,monkeypatch):
    monkeypatch.setenv("PRISM_GEMINI_MODEL","gemini-flash-latest")
    monkeypatch.setattr(wb,"gemini_json",lambda *a:wb.GeminiResult({"ok":True},"gemini-3.5-flash-lite","gemini-flash-latest",2))
    result=client.post("/v1/workbench/model-check",json={"allow_external":True},headers=h()).json()
    assert result["state"]=="completed" and result["verified"]
    assert result["model"]=="gemini-3.5-flash-lite" and result["fallback_used"]
    assert result["configured_model"]=="gemini-flash-latest" and result["attempts"]==2


@pytest.fixture
def groq_config(monkeypatch):
    monkeypatch.setenv("PRISM_MODEL_PROVIDER","groq")
    monkeypatch.setenv("PRISM_GROQ_ENABLED","true")
    monkeypatch.setenv("PRISM_GROQ_MODEL","openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_API_KEY","controlled-test-not-a-real-key")
    monkeypatch.setattr(wb,"_calls",wb.deque())
    monkeypatch.setattr(wb,"_verified_groq_model",None)
    monkeypatch.setattr(wb.time,"sleep",lambda _:None)

def test_groq_transport_strict_schema_and_private_reasoning(groq_config,monkeypatch):
    import httpx
    sent=[]
    class FakeClient:
        def __init__(self,**kw):
            assert kw["follow_redirects"] is False
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def post(self,url,headers,json):
            sent.append(json)
            assert url=="https://api.groq.com/openai/v1/chat/completions"
            assert headers["Authorization"]=="Bearer controlled-test-not-a-real-key"
            assert json["model"]=="openai/gpt-oss-20b"
            assert json["include_reasoning"] is False and json["reasoning_effort"]=="low"
            assert "tools" not in json
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{"content":'{"ok":true}',"reasoning":"private"}}]})
    monkeypatch.setattr(wb.httpx,"Client",FakeClient)
    result=wb.selected_provider_json("test",{},wb.ProbeResult.model_json_schema())
    assert result=={"ok":True}
    assert wb.active_model_status()["connection_verified"]
    assert sent[0]["response_format"]["json_schema"]["strict"] is True
    assert sent[0]["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    schema=wb.strict_groq_schema(wb.ModelAdvice.model_json_schema())
    assert set(schema["required"])==set(schema["properties"])
    assert schema["properties"]["decision_status"]["enum"]
    assert len(wb._calls)==1

def test_groq_advisory_keeps_evidence_and_authority(client,monkeypatch,groq_config):
    def controlled(instruction,data,schema):
        assert schema["title"]=="ModelAdvice"
        assert data["memories"]==[]
        return wb.GeminiResult(model_advice(),"openai/gpt-oss-20b","openai/gpt-oss-20b",1)
    monkeypatch.setattr(wb,"groq_json",controlled)
    monkeypatch.setattr(wb,"gemini_json",lambda *a:pytest.fail("Must not cross providers"))
    r=client.get("/v1/workbench/status",headers=h()).json()
    assert r["model_provider"]["provider"]=="groq"
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"study","allow_external":True},headers=h())
    assert r.status_code==200,r.text
    m=r.json()["model_assistance"]
    assert m["state"]=="completed" and m["provider"]=="groq"
    assert m["model"]=="openai/gpt-oss-20b" and m["output"]["reasoning"]
    assert m["requires_action_approval"] and m["supporting_memories"]==[]
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"study","allow_external":False},headers=h())
    assert r.json()["model_assistance"]["state"]=="not_requested"

@pytest.mark.parametrize("code",[401,403,429,503])
def test_groq_error_limits_and_no_cross_provider(groq_config,monkeypatch,code):
    import httpx
    from fastapi import HTTPException
    class FakeClient:
        def __init__(self,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def post(self,*a,**kw):return httpx.Response(code,json={"error":{"message":"do not expose upstream body"}})
    monkeypatch.setattr(wb.httpx,"Client",FakeClient)
    monkeypatch.setattr(wb,"gemini_json",lambda *a:pytest.fail("Must not cross providers"))
    with pytest.raises(HTTPException) as e:
        wb.selected_provider_json("test",{},wb.ProbeResult.model_json_schema())
    assert e.value.status_code==code and "do not expose" not in e.value.detail
    assert len(wb._calls)==(2 if code==503 else 1)

def test_groq_extraction_uses_json_object_mode(groq_config,monkeypatch):
    import httpx
    class FakeClient:
        def __init__(self,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def post(self,url,headers,json):
            assert json["response_format"]=={"type":"json_object"}
            assert "ExtractionResult" in json["messages"][0]["content"]
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{"content":'{"claims":[]}'}}]})
    monkeypatch.setattr(wb.httpx,"Client",FakeClient)
    assert wb.groq_json("test",{},wb.ExtractionResult.model_json_schema())=={"claims":[]}


@pytest.mark.parametrize("caller,expected_polarity", [("contact:a",1),("contact:b",-1)])
def test_seeded_incoming_call_auto_retrieval_without_claims(monkeypatch,caller,expected_polarity):
    from prism_memory.render_host import create_render_app
    token="test-owner-token-"+("x"*40)
    monkeypatch.setenv("PRISM_DEMO_TOKEN",token)
    monkeypatch.setenv("PRISM_MODEL_PROVIDER","groq")
    monkeypatch.setenv("PRISM_GROQ_ENABLED","true")
    monkeypatch.setenv("GROQ_API_KEY","controlled-test-not-a-real-key")
    seen=[]
    def controlled(instruction,data,schema):
        seen.append(data)
        return wb.GeminiResult(model_advice("Context retrieved", [x["id"] for x in data["memories"]],
            "recommend_action", "Review whether to accept or defer the call.", "The applicable call preferences support reviewing the situation."),
            "openai/gpt-oss-20b","openai/gpt-oss-20b",1)
    monkeypatch.setattr(wb,"groq_json",controlled)
    # Replay the exact downloadable owner test files, not just a similar fixture.
    from pathlib import Path
    o=json.loads((Path(__file__).parent/"fixtures"/("seeded_call_"+caller[-1]+".json")).read_text())
    o["consent"]=True
    with TestClient(create_render_app()) as c:
        headers=h(token,"incoming-"+caller)
        before=c.get("/v1/beliefs",headers=headers).json()["memories"]
        response=c.post("/v1/workbench/run",headers=headers,json={"snapshot":o,"question":"","allow_external":True})
        assert response.status_code==200,response.text
        j=response.json()
        assert j["query"]["mode"]=="situation"
        assert j["query"]["situation_terms"]==["call"]
        assert not j["observation_memories"]
        memories=j["context"]["memories"]
        assert {x["predicate"] for x in memories}=={"accept_calls_from_contact","decline_meeting_calls"}
        conditional=next(x for x in memories if x["predicate"]=="accept_calls_from_contact")
        assert conditional["context_scope"]=={"counterpart":caller}
        assert conditional["asserted_polarity"]==expected_polarity
        assert j["model_assistance"]["state"]=="completed"
        assert j["final_result"]["flag"]=="YES"
        assert j["final_result"]["evidence_confidence"]==min(x["assertion_confidence"] for x in memories)
        assert j["final_result"]["decision_confidence"] is None
        assert j["final_result"]["cited_memory_count"]==2
        assert seen[0]["situation"]["counterpart"]==caller
        assert seen[0]["situation"]["decision_pending"] is True
        assert seen[0]["situation"]["observed_signals"]["call_status"]=="ringing"
        assert {x["id"] for x in seen[0]["memories"]}=={x["reference"] for x in memories}
        assert not any(x["predicate"]=="accept_calls_from_contact" and x["context"].get("counterpart")!=caller for x in seen[0]["memories"])
        # Compare epistemic state and evidence IDs rather than projection timestamps.
        after=c.get("/v1/beliefs",headers=headers).json()["memories"]
        fingerprint=lambda rows:{x["id"]:(x["alpha"],x["beta"],x["evidence_ids"],x["approval_status"]) for x in rows}
        assert fingerprint(before)==fingerprint(after)
        retry=c.post("/v1/workbench/advise-observation",headers=headers,json={"user_id":"demo-persona","event_id":o["event_id"],"allow_external":True})
        assert retry.status_code==200,retry.text
        assert retry.json()["query"]["mode"]=="situation"
        assert retry.json()["model_assistance"]["state"]=="completed"
        assert retry.json()["final_result"]==j["final_result"]
        assert seen[1]==seen[0]

def test_situation_conflicting_caller_is_not_assumed(client):
    from prism_memory.ingest.worklet1_adapter import adapt
    o=adapt(snapshot(claims=[],unavailable={},context={"counterpart":"contact:a"},
                      signals={"incoming_call":True,"caller_reference":"contact:b"}))
    question,mode,predicates,anchors,context,safe=wb.snapshot_query(o,"")
    assert mode=="situation" and anchors=={"call"}
    assert "counterpart" not in context and "counterpart" not in safe
    assert safe["observed_signals"]["caller_identity_conflict"] is True
    assert "caller_reference" not in safe["observed_signals"]

def test_generic_claim_free_activity_retrieves_prior_not_unrelated(client):
    for key,predicate in (("study","studies_in_quiet_library"),("plant","plant_care")):
        statement="I "+predicate
        response=client.post("/v1/ingest/message",headers=h(key=key),
            json={"user_id":"demo-persona","event_id":key,"text":statement,
                  "occurred_at":"2026-12-10T12:00:00Z","consent":True,
                  "claims":[{"predicate":predicate,"value":"yes","quote":statement,"memory_type":"behavioural"}]})
        assert response.status_code==200,response.text
    response=client.post("/v1/workbench/run",headers=h(key="situational"),
        json={"snapshot":snapshot(event_id="study-now",recording_id="study-now",claims=[],
              activity="studying",place="library",signals={},unavailable={})})
    assert response.status_code==200,response.text
    assert {x["predicate"] for x in response.json()["context"]["memories"]}=={"studies_in_quiet_library"}


def test_pending_call_prioritizes_decision_topic_over_unrelated_claims(client):
    from prism_memory.ingest.worklet1_adapter import adapt
    o=adapt(snapshot(context={"counterpart":" contact:a ","call_state":"RINGING"},
        signals={"call_status":"Ringing","caller_reference":"contact:a","call_outcome":None},
        unavailable={},claims=[{"predicate":"room_lighting","value":"on","source_class":"sensor_context"}]))
    question,mode,predicates,anchors,context,safe=wb.snapshot_query(o,"")
    assert mode=="situation" and predicates is None and anchors=={"call"}
    assert safe["decision_pending"] is True and context["counterpart"]=="contact:a"
    assert "room_lighting" not in question

def test_terminal_outcome_does_not_become_pending_decision(client):
    from prism_memory.ingest.worklet1_adapter import adapt
    o=adapt(snapshot(claims=[],unavailable={},context={"call_state":"ringing"},
        signals={"incoming_call":True,"call_outcome":"declined"}))
    question,mode,predicates,anchors,context,safe=wb.snapshot_query(o,"")
    assert mode=="situation" and safe["decision_pending"] is False
    assert safe["observed_signals"]["call_status_conflict"] is True

@pytest.mark.parametrize("context,signals",[
    ({},{"incoming_call":True}),
    ({"counterpart":"contact:a"},{"incoming_call":True,"caller_reference":"contact:b"}),
    ({"counterpart":"Unknown"},{"incoming_call":True,"caller_reference":"unverified person"}),
])
def test_custom_snapshot_query_cannot_apply_unknown_contact(monkeypatch,context,signals):
    from prism_memory.render_host import create_render_app
    token="test-owner-token-"+("y"*40)
    monkeypatch.setenv("PRISM_DEMO_TOKEN",token)
    monkeypatch.setenv("PRISM_MODEL_PROVIDER","groq")
    monkeypatch.setenv("PRISM_GROQ_ENABLED","true")
    monkeypatch.setenv("GROQ_API_KEY","controlled-test-not-a-real-key")
    seen=[]
    def controlled(instruction,data,schema):
        seen.append(data)
        return model_advice("Only general meeting evidence", [x["id"] for x in data["memories"]],
                            "request_clarification", "Ask who is calling.", "The contact-specific preference requires a known caller.")
    monkeypatch.setattr(wb,"groq_json",controlled)
    with TestClient(create_render_app()) as c:
        o=snapshot(event_id="unknown-caller",recording_id="unknown-caller",claims=[],unavailable={},context=context,signals=signals)
        j=c.post("/v1/workbench/run",headers=h(token,"unknown-caller"),
                 json={"snapshot":o,"question":"decline_meeting_calls accept_calls_from_contact","allow_external":True}).json()
        assert j["query"]["mode"]=="custom"
        assert {x["predicate"] for x in j["context"]["memories"]}=={"decline_meeting_calls"}
        if context.get("counterpart")=="contact:a" and signals.get("caller_reference")=="contact:b":
            assert not seen
            assert j["model_assistance"]["state"]=="blocked_conflict"
            assert j["assessment"]["review_state"]=="review_conflict"
            assert j["final_result"]["status"]=="review_conflict"
            assert j["final_result"]["flag"]=="NO"
        else:
            assert {x["predicate"] for x in seen[0]["memories"]}=={"decline_meeting_calls"}
            assert "counterpart" not in seen[0]["situation"]
            assert "caller_reference" not in seen[0]["situation"].get("observed_signals",{})
            assert j["model_assistance"]["state"]=="completed"

@pytest.mark.parametrize("status,action,expected",[
    ("insufficient_evidence","request_clarification","Defer the decision"),
    ("request_clarification","Clarification needed","Ask the user"),
])
def test_action_status_label_is_normalized_and_attributed(client,monkeypatch,status,action,expected):
    monkeypatch.setattr(wb,"gemini_json",lambda *a:model_advice(status=status,action=action))
    r=client.post("/v1/workbench/reason",json={"user_id":"demo-persona","question":"meeting","allow_external":True},headers=h())
    m=r.json()["model_assistance"]
    assert m["state"]=="completed" and m["action_source"]=="server_safe_clarification"
    assert m["output"]["recommended_action"].startswith(expected)

def test_negative_assertion_summary_uses_assertion_confidence():
    b={"statement":"accept_calls_from_contact: not yes","status":"active","approval_status":"approved",
       "confidence":0.13,"assertion_confidence":0.87,"evidence_summary":[{}],"reference":"negative"}
    a=wb.local_assessment({"memories":[b],"conflicts":[]})
    assert "assertion confidence 0.870" in a["summary"]


def test_first_observation_retry_excludes_newly_formed_memory(client,monkeypatch):
    seen=[]
    def controlled(instruction,data,schema):
        seen.append(data)
        return model_advice()
    monkeypatch.setattr(wb,"gemini_json",controlled)
    o=snapshot(event_id="new-study",recording_id="new-study",activity="studying",place="library",
               unavailable={},signals={"device_focus_mode":"enabled","phone_notifications":"muted"},
               claims=[{"predicate":"mutes_notifications_while_studying","value":"yes","source_class":"user_action","quality":0.95}])
    j=client.post("/v1/workbench/run",headers=h(key="new-study"),json={"snapshot":o,"include_candidates":True,"allow_external":True}).json()
    assert j["assessment"]["approved_memory_count"]==0
    assert j["context"]["memories"]==[]
    assert j["observation_memories"][0]["assertion_confidence"]==pytest.approx(1.95/2.95)
    assert j["observation_memories"][0]["learning_effect"]=="new_projection"
    assert j["model_assistance"]["decision_confidence"] is None
    assert j["final_result"]["flag"]=="NO"
    assert j["final_result"]["evidence_confidence"] is None
    assert j["final_result"]["eligible_approved_memory_count"]==0
    assert seen[0]["memory_basis"]=="pre_observation" and seen[0]["memories"]==[]
    assert seen[0]["situation"]["observed_signals"]["phone_notifications"]=="muted"
    retry=client.post("/v1/workbench/advise-observation",headers=h(),json={"user_id":"demo-persona","event_id":"new-study","include_candidates":True,"allow_external":True}).json()
    assert retry["context"]["memories"]==[] and retry["assessment"]["decision_confidence"] is None
    assert retry["final_result"]==j["final_result"]
    assert seen[1]==seen[0]

def test_reinforcement_and_retry_keep_prior_confidence(client,monkeypatch):
    seen=[]
    def controlled(instruction,data,schema):
        seen.append(data)
        return model_advice()
    monkeypatch.setattr(wb,"gemini_json",controlled)
    # Independent episodes on separate days. Third observation promotes the
    # belief, but cannot retroactively become approved historical evidence.
    for i in range(3):
        event=f"independent-{i}"
        o=snapshot(event_id=event,recording_id=event,recording_start=f"2026-12-{10+i:02d}T10:00:00Z",
                   unavailable={},signals={},claims=[{"predicate":"study_habit","value":"yes","source_class":"user_action","quality":1}],quality=1)
        r=client.post("/v1/workbench/run",headers=h(key=event),json={"snapshot":o,"include_candidates":True,"allow_external":True})
        assert r.status_code==200,r.text
    j=r.json()
    prior=j["context"]["memories"][0];learned=j["observation_memories"][0]
    assert prior["epistemic_status"]=="candidate" and learned["epistemic_status"]=="active"
    assert prior["confidence"]<learned["confidence"]
    assert learned["previous_assertion_confidence"]==prior["assertion_confidence"]
    assert learned["new_independent_evidence_count"]==1
    assert seen[-1]["memories"]==[]
    retry=client.post("/v1/workbench/advise-observation",headers=h(),json={"user_id":"demo-persona","event_id":"independent-2","include_candidates":True,"allow_external":True}).json()
    assert retry["context"]["memories"][0]["confidence"]==prior["confidence"]
    assert retry["context"]["memories"][0]["epistemic_status"]=="candidate"
    assert seen[-1]["memories"]==[]

def test_prior_view_ignores_later_new_memory(client,monkeypatch):
    monkeypatch.setattr(wb,"gemini_json",lambda *a:model_advice())
    o=snapshot(event_id="before-statement",recording_id="before-statement",claims=[],unavailable={},activity="studying",place="library")
    first=client.post("/v1/workbench/run",headers=h(key="before-statement"),json={"snapshot":o,"question":"morning_drink"}).json()
    assert first["context"]["memories"]==[]
    text="I prefer tea."
    r=client.post("/v1/ingest/message",headers=h(key="later-statement"),json={"user_id":"demo-persona","event_id":"later-statement","text":text,"occurred_at":"2026-12-01T10:00:00Z","consent":True,"claims":[{"predicate":"morning_drink","value":"tea","quote":text,"memory_type":"preference"}]})
    assert r.status_code==200,r.text
    retry=client.post("/v1/workbench/advise-observation",headers=h(),json={"user_id":"demo-persona","event_id":"before-statement","question":"morning_drink","allow_external":True}).json()
    assert retry["context"]["memories"]==[]
    current=client.post("/v1/workbench/reason",headers=h(),json={"user_id":"demo-persona","question":"morning_drink"}).json()
    assert len(current["context"]["memories"])==1

def test_prior_approval_override_and_erasure_safety():
    from prism_memory.ingest.worklet1_adapter import adapt
    store=Store(":memory:")
    try:
        first=adapt(snapshot(event_id="prior",recording_id="prior",unavailable={}))
        assert store.ingest(first,"prior",capture_prior_basis=True)
        belief=store.scoped("beliefs","demo-persona",["general"],["general"])[0]
        store.approve("demo-persona",belief["id"],True)
        second=adapt(snapshot(event_id="current",recording_id="current",claims=[],unavailable={}))
        assert store.ingest(second,"current",capture_prior_basis=True)
        view=store.prior_observation_view("demo-persona","current",["general"],["general"])
        assert view.scoped("beliefs","demo-persona",["general"],["general"])[0]["approval_status"]=="approved"
        store.approve("demo-persona",belief["id"],False)
        assert store.prior_observation_view("demo-persona","current",["general"],["general"]).scoped("beliefs","demo-persona",["general"],["general"])==[]
        store.erase("demo-persona",belief)
        assert store.prior_observation_view("demo-persona","current",["general"],["general"]) is None
    finally:store.close()


def test_overlapping_recording_window_is_not_new_independent_episode(client):
    # Insert a later window first, then an earlier adjacent window. Regrouping
    # may change projection IDs, but both windows describe one episode.
    kwargs={"recording_id":"single-recording","recording_start":"2026-12-12T10:00:00Z",
            "duration_s":30,"unavailable":{},"signals":{},"quality":1,
            "claims":[{"predicate":"study_habit","value":"yes","source_class":"user_action","quality":1}]}
    a=snapshot(event_id="window-later",media_start_s=30,**kwargs)
    b=snapshot(event_id="window-earlier",media_start_s=0,**kwargs)
    first=client.post("/v1/workbench/run",headers=h(key="window-later"),json={"snapshot":a,"include_candidates":True})
    assert first.status_code==200,first.text
    assert first.json()["observation_memories"][0]["new_independent_evidence_count"]==1
    second=client.post("/v1/workbench/run",headers=h(key="window-earlier"),json={"snapshot":b,"include_candidates":True})
    assert second.status_code==200,second.text
    j=second.json()
    assert len(j["context"]["memories"])==1
    assert len(j["observation_memories"])==1
    assert j["observation_memories"][0]["new_independent_evidence_count"]==0
    assert j["observation_memories"][0]["assertion_confidence"]==pytest.approx(j["context"]["memories"][0]["assertion_confidence"])


def _validation_memory(mid, score, **changes):
    b={"reference":mid,"status":"active","approval_status":"approved",
       "scope":"general","sensitivity":"general","context_scope":{},
       "assertion_confidence":score,"confidence":score}
    b.update(changes)
    return b

def _validation_model(ids, decision="recommend_action", state="completed"):
    return {"state":state,"output":{"decision_status":decision,"cited_memory_ids":ids},
            "supporting_memories":[{"id":mid} for mid in set(ids)]}

def test_final_validation_uses_weakest_cited_assertion_not_positive_probability():
    memories=[_validation_memory("a",.91),_validation_memory("b",.87,confidence=.13,asserted_polarity=-1),
              _validation_memory("unreferenced",.65)]
    r=wb.final_validation({"memories":memories,"conflicts":[]},_validation_model(["a","b","b"]))
    assert r["flag"]=="YES" and r["evidence_supported"] is True
    assert r["evidence_confidence"]==.87 and r["cited_memory_count"]==2
    assert r["decision_confidence"] is None and r["authorization"]==wb.AUTHORIZATION
    assert r["requires_action_approval"] is True

@pytest.mark.parametrize("variant,expected_status",[
    ("empty","insufficient_evidence"),
    ("candidate","insufficient_evidence"),
    ("private","insufficient_evidence"),
    ("unknown_condition","insufficient_evidence"),
    ("clarification","clarification_required"),
    ("timeout","model_not_completed"),
    ("not_requested","model_not_completed"),
    ("invalid_output","model_not_completed"),
    ("unverified_citation","invalid_citations"),
    ("no_citations","invalid_citations"),
    ("missing_attached_citation","invalid_citations"),
    ("missing_score","invalid_evidence_confidence"),
    ("nan","invalid_evidence_confidence"),
    ("ledger_conflict","review_conflict"),
    ("caller_conflict","review_conflict"),
    ("call_status_conflict","review_conflict"),
])
def test_final_validation_fails_closed(variant,expected_status):
    memory=_validation_memory("a",.9)
    context={"memories":[memory],"conflicts":[]}
    model=_validation_model(["a"])
    situation={}
    if variant=="empty":context["memories"]=[]
    elif variant=="candidate":memory["approval_status"]="pending"
    elif variant=="private":memory["scope"]="private"
    elif variant=="unknown_condition":memory["context_scope"]={"counterpart":"contact:a"}
    elif variant=="clarification":model["output"]["decision_status"]="request_clarification"
    elif variant in ("timeout","not_requested","invalid_output"):model["state"]=variant
    elif variant=="unverified_citation":model=_validation_model(["other"])
    elif variant=="no_citations":model=_validation_model([])
    elif variant=="missing_attached_citation":model["supporting_memories"]=[]
    elif variant=="missing_score":memory.pop("assertion_confidence")
    elif variant=="nan":memory["assertion_confidence"]=float("nan")
    elif variant=="ledger_conflict":context["conflicts"]=[{"memory_id":"a"}]
    elif variant=="caller_conflict":situation={"observed_signals":{"caller_identity_conflict":True}}
    elif variant=="call_status_conflict":situation={"observed_signals":{"call_status_conflict":True}}
    result=wb.final_validation(context,model,situation)
    assert result["flag"]=="NO" and result["evidence_supported"] is False
    assert result["status"]==expected_status
    assert result["evidence_confidence"] is None and result["decision_confidence"] is None
    assert result["authorization"]==wb.AUTHORIZATION


@pytest.mark.parametrize("include_candidates",[False,True])
def test_relevant_contested_memory_blocks_advice_even_when_hidden(client,monkeypatch,include_candidates):
    # One positive and one negative independent action create a contested
    # belief, while a different approved study memory is also retrievable.
    for i,polarity in enumerate((1,-1)):
        o=snapshot(event_id=f"conflict-{i}",recording_id=f"conflict-{i}",activity="studying",
                   place="library",recording_start=f"2026-12-{10+i}T10:00:00Z",quality=1,
                   signals={},unavailable={},claims=[{"predicate":"study_notifications","value":"mute",
                   "source_class":"user_action","polarity":polarity,"quality":1}])
        response=client.post("/v1/workbench/run",headers=h(key=o["event_id"]),json={"snapshot":o})
        assert response.status_code==200,response.text
    text="I prefer a quiet study area."
    response=client.post("/v1/ingest/message",headers=h(key="study-area"),json={
        "user_id":"demo-persona","event_id":"study-area","text":text,"occurred_at":"2026-12-12T10:00:00Z",
        "consent":True,"claims":[{"predicate":"study_area","value":"quiet","memory_type":"preference","quote":text}]})
    assert response.status_code==200,response.text
    def unexpected(*a,**kw):raise AssertionError("Known conflict must not call an external provider")
    monkeypatch.setattr(wb,"selected_provider_json",unexpected)
    response=client.post("/v1/workbench/reason",headers=h(),json={
        "user_id":"demo-persona","question":"study_notifications study_area","k":1,
        "include_candidates":include_candidates,"allow_external":True})
    assert response.status_code==200,response.text
    j=response.json()
    assert any(c["predicate"]=="study_notifications" for c in j["context"]["conflicts"])
    assert j["assessment"]["review_state"]=="review_conflict"
    assert j["model_assistance"]["state"]=="blocked_conflict"
    assert j["final_result"]["flag"]=="NO" and j["final_result"]["evidence_confidence"] is None
    if not include_candidates:
        assert all(b["epistemic_status"]!="contested" for b in j["context"]["memories"])
    # Unrelated queries must not be blocked by a different topic's conflict.
    result=client.post("/v1/workbench/reason",headers=h(),json={
        "user_id":"demo-persona","question":"study_area quiet","include_candidates":False})
    # Lexical overlap in "study" is intentionally conservative. An unrelated
    # topic with no common terms must never inherit the contested record.
    unrelated=client.post("/v1/workbench/reason",headers=h(),json={
        "user_id":"demo-persona","question":"gardening roses","include_candidates":False}).json()
    assert not unrelated["context"]["conflicts"]

def test_opposite_approved_assertions_across_scopes_are_not_actionable(client,monkeypatch):
    for i,(scope,polarity) in enumerate((("general",1),("private",-1))):
        text="Mute notifications." if polarity==1 else "Do not mute notifications."
        r=client.post("/v1/ingest/message",headers=h(key=f"opposite-{i}"),json={
            "user_id":"demo-persona","event_id":f"opposite-{i}","text":text,"consent":True,
            "consent_scope":scope,"occurred_at":"2026-12-12T10:00:00Z",
            "claims":[{"predicate":"mute_notifications","value":"yes","polarity":polarity,
                       "memory_type":"preference","quote":text}]})
        assert r.status_code==200,r.text
    monkeypatch.setattr(wb,"selected_provider_json",lambda *a,**kw:pytest.fail("Opposing approved memories must stay local"))
    j=client.post("/v1/workbench/reason",headers=h(),json={
        "user_id":"demo-persona","question":"mute_notifications","k":1,"allow_external":True}).json()
    assert j["assessment"]["review_state"]=="review_conflict"
    assert len([c for c in j["context"]["conflicts"] if c.get("kind")=="opposing_assertions"])==2
    assert j["model_assistance"]["state"]=="blocked_conflict"
    assert j["final_result"]["flag"]=="NO"

@pytest.mark.parametrize("field,value",[
    ("media_start_s",1e100),("media_start_s","Infinity"),
    ("signals",{"bad":float("nan")}),
    ("claims",[{"predicate":"bad","source_class":"user_action","value":float("inf")}]),
])
def test_malformed_numeric_snapshot_fails_cleanly_without_write(client,field,value):
    payload={"snapshot":snapshot(**{field:value})}
    r=client.post("/v1/workbench/run",headers={**h(),"Content-Type":"application/json"},
                  content=json.dumps(payload))
    assert r.status_code==422,r.text
    assert client.get("/v1/beliefs",headers=h()).json()["memories"]==[]

def test_duplicate_receipt_cannot_claim_new_learning(client):
    body={"snapshot":snapshot(),"include_candidates":True}
    first=client.post("/v1/workbench/run",headers=h(),json=body).json()
    assert first["ingested"] and first["observation_memories"][0]["new_independent_evidence_count"]==1
    second=client.post("/v1/workbench/run",headers=h(),json=body).json()
    assert not second["ingested"]
    assert second["observation_memories"][0]["learning_effect"]=="existing_observation_no_write"
    assert second["observation_memories"][0]["new_independent_evidence_count"]==0
