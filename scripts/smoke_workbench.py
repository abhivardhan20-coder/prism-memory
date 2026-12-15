"""Browser-level synthetic end-to-end check. No real provider calls or secrets."""
import os
import subprocess
import sys
import time
import urllib.request
from playwright.sync_api import sync_playwright, expect

BASE = "http://127.0.0.1:10000"
TOKEN = "browser-ci-only-" + "z"*40

def run_controlled_provider_server():
    # Mock only Groq transport, not the workbench API, schema or retrieval.
    from prism_memory import workbench as wb
    from prism_memory.render_host import main as serve
    def controlled(instruction,data,schema):
        if schema.get("title")=="ProbeResult":
            return {"ok":True}
        assert schema.get("title")=="ModelAdvice"
        memories=data["memories"]
        if memories:
            caller=data.get("situation",{}).get("counterpart")
            action={"contact:a":"Consider accepting the call from Contact A.",
                    "contact:b":"Decline the meeting call."}.get(caller,"Offer the recorded preference as an option.")
            return {"summary":"Controlled provider found approved evidence.",
                    "decision_status":"recommend_action","recommended_action":action,
                    "reasoning":"The approved memory supports the option; do not execute it automatically.",
                    "cited_memory_ids":[memories[0]["id"]],"uncertainties":["Context may change."],"review_questions":[]}
        return {"summary":"Controlled provider has no approved evidence.",
                "decision_status":"request_clarification","recommended_action":"Ask the user to confirm the observation.",
                "reasoning":"No approved supporting memory is available for this situation.",
                "cited_memory_ids":[],"uncertainties":["The observation is not yet an established preference."],
                "review_questions":["Is this a usual behaviour?"]}
    wb.groq_json=controlled
    serve()

def main():
    env = dict(os.environ, PRISM_DEMO_TOKEN=TOKEN, PORT="10000", PRISM_MODEL_PROVIDER="groq",
               PRISM_GROQ_ENABLED="true", PRISM_GROQ_MODEL="openai/gpt-oss-20b",
               GROQ_API_KEY="ci-controlled-provider-not-a-real-key")
    server = subprocess.Popen([sys.executable,__file__,"--controlled-provider-server"],env=env)
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError("Server stopped")
            try:
                with urllib.request.urlopen(BASE+"/healthz",timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("Server did not start")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome",headless=True,args=["--no-sandbox"])
            page = browser.new_page(viewport={"width":1280,"height":900})
            errors=[]
            page.on("pageerror",lambda error: errors.append(str(error)))
            page.goto(BASE+"/demo")
            page.get_by_label("Owner access token").fill(TOKEN)
            page.get_by_role("button",name="Connect",exact=True).click()
            expect(page.get_by_text("Authenticated · ephemeral storage")).to_be_visible(timeout=15000)
            expect(page.get_by_role("button",name="Test Groq connection")).to_be_enabled()
            expect(page.get_by_label("Allow Groq to process",exact=False)).not_to_be_checked()
            page.get_by_label("Where · Place").fill("library")
            page.get_by_label("What · Activity").fill("study")
            page.get_by_label("Predicate",exact=True).fill("browser_test_preference")
            page.get_by_label("Value (JSON)",exact=True).fill('"quiet"')
            expect(page.get_by_label("Question / retrieval query")).to_have_value("")
            page.get_by_label("I consent to storing this synthetic observation.").check()
            page.get_by_role("button",name="Validate snapshot").click()
            expect(page.get_by_text("Snapshot validated; no memory written.")).to_be_visible()
            page.get_by_role("button",name="Commit & reason").click()
            expect(page.get_by_text("Saved and retrieved through the actual memory API.")).to_be_visible(timeout=15000)
            expect(page.get_by_text("Review state: insufficient_evidence")).to_be_visible()
            expect(page.get_by_text("Historical matches: 0 · Approved: 0 · Unapproved: 0")).to_be_visible()
            summary=page.get_by_role("region",name="Final validation result")
            expect(summary.get_by_text("NO",exact=True)).to_be_visible()
            expect(summary.locator(".result-headline")).to_have_text("Personalized recommendation supported: NO")
            expect(summary.get_by_text("N/A",exact=True)).to_be_visible()
            expect(page.get_by_text("Memories supported by this snapshot",exact=False)).to_be_visible()
            expect(page.get_by_text("Decision confidence: N/A",exact=False)).to_be_visible()
            expect(page.get_by_role("heading",name="browser_test_preference: quiet")).to_have_count(1)
            expect(page.get_by_role("heading",name="decline_meeting_calls: yes")).to_have_count(0)
            expect(page.get_by_role("heading",name="Local decision rationale")).to_be_visible()
            page.get_by_label("Allow Groq to process",exact=False).check()
            page.get_by_role("button",name="Retry Groq (no memory write)").click()
            expect(page.get_by_role("heading",name="Final recommended action")).to_be_visible(timeout=15000)
            expect(page.get_by_role("heading",name="Why Groq recommends this")).to_be_visible()
            expect(page.get_by_text("Ask the user to confirm the observation.",exact=True)).to_be_visible()
            expect(page.get_by_text("No approved supporting memory is available for this situation.",exact=True)).to_be_visible()
            expect(page.get_by_text("Approved memories supplied: 0 · Cited: 0")).to_be_visible()
            expect(summary.get_by_text("NO",exact=True)).to_be_visible()
            expect(summary.get_by_text("N/A",exact=True)).to_be_visible()
            expect(page.get_by_role("heading",name="browser_test_preference: quiet")).to_have_count(1)
            page.get_by_role("button",name="Why? / evidence").first.click()
            expect(page.locator("pre").filter(has_text="source_event_ids").first).to_be_visible()
            # Import a genuinely different snapshot. No meeting defaults or stale custom query may survive.
            import json
            snapshot={"event_id":"browser-commute","recording_id":"browser-commute","activity":"commuting","place":"station",
                      "media_start_s":0,"duration_s":30,"quality":0.95,"claims":[{"predicate":"commutes_by_train","value":"yes","memory_type":"behavioural","source_class":"user_action"}]}
            page.get_by_label("Question / retrieval query").fill("decline_meeting_calls")
            page.get_by_label("Import JSON snapshot").set_input_files({"name":"commute.json","mimeType":"application/json","buffer":json.dumps(snapshot).encode()})
            expect(page.get_by_label("Question / retrieval query")).to_have_value("")
            expect(page.get_by_label("Where · Place")).to_have_value("station")
            expect(page.get_by_label("Predicate",exact=True)).to_have_value("commutes_by_train")
            page.get_by_label("I consent to storing this synthetic observation.").check()
            page.get_by_role("button",name="Commit & reason").click()
            expect(page.get_by_text("Saved and retrieved through the actual memory API.")).to_be_visible(timeout=15000)
            expect(page.get_by_role("heading",name="commutes_by_train: yes")).to_have_count(1)
            expect(page.get_by_role("heading",name="decline_meeting_calls: yes")).to_have_count(0)
            expect(page.get_by_role("heading",name="browser_test_preference: quiet")).to_have_count(0)
            page.get_by_role("button",name="Memory explorer",exact=True).click()
            page.get_by_label("Filter memories").fill("browser_test_preference")
            expect(page.get_by_role("heading",name="browser_test_preference",exact=False).first).to_be_visible(timeout=15000)
            page.get_by_role("button",name="User statements",exact=True).click()
            page.get_by_label("I consent to storing this synthetic statement.").check()
            page.get_by_role("button",name="Save reviewed statement").click()
            expect(page.get_by_text("Statement stored; open Memory explorer to inspect it.")).to_be_visible()
            page.get_by_role("button",name="Reasoning & retrieval",exact=True).click()
            page.get_by_label("Question",exact=True).fill("morning_drink tea")
            page.get_by_label("Situation context (editable JSON)").fill("{}")
            page.get_by_label("Allow Groq to process",exact=False).check()
            page.get_by_role("button",name="Run retrieval and reasoning").click()
            expect(page.get_by_text("Reasoning completed.")).to_be_visible(timeout=15000)
            expect(page.get_by_text("Review state: provide_context")).to_be_visible()
            expect(page.get_by_role("heading",name="Why Groq recommends this")).to_be_visible()
            expect(page.get_by_text("Offer the recorded preference as an option.",exact=True)).to_be_visible()
            expect(page.get_by_text("The approved memory supports the option; do not execute it automatically.",exact=True)).to_be_visible()
            expect(page.get_by_role("button",name="Inspect cited evidence")).to_be_visible()
            expect(summary.get_by_text("YES",exact=True)).to_be_visible()
            expect(summary.locator(".result-value").nth(1)).to_have_text("90.0%")
            expect(summary.locator(".result-headline")).to_have_text("Offer the recorded preference as an option: YES")
            # Claim-free scenario exercises the same path as the owner's imported JSON.
            page.get_by_role("button",name="Snapshot editor",exact=True).click()
            call={"event_id":"browser-call-a","recording_id":"browser-call-a",
                  "recording_start":"2027-01-03T10:00:00+05:30","activity":"meeting","place":"office",
                  "media_start_s":0,"duration_s":30,"quality":0.95,"claims":[],
                  "context":{"counterpart":"contact:a","call_state":"ringing","call_urgency":"non_urgent"},
                  "signals":{"incoming_call":True,"caller_reference":"contact:a","call_status":"ringing","call_outcome":None}}
            page.get_by_label("Import JSON snapshot").set_input_files({"name":"call.json","mimeType":"application/json","buffer":json.dumps(call).encode()})
            expect(page.get_by_label("Event ID",exact=True)).to_have_value("browser-call-a")
            expect(page.get_by_text("Snapshot imported. Review fields and give consent.")).to_be_visible()
            expect(page.get_by_label("Question / retrieval query")).to_have_value("")
            page.get_by_label("I consent to storing this synthetic observation.").check()
            page.get_by_label("Allow Groq to process",exact=False).check()
            page.get_by_role("button",name="Commit & reason").click()
            expect(page.get_by_text("Saved and retrieved through the actual memory API.")).to_be_visible(timeout=15000)
            expect(page.get_by_text("This observation did not create or reinforce any structured memory.",exact=False)).to_be_visible()
            expect(page.get_by_text("Query: incoming call",exact=False)).to_be_visible()
            expect(page.get_by_role("heading",name="decline_meeting_calls: yes")).to_be_visible()
            expect(page.get_by_role("heading",name="accept_calls_from_contact: yes")).to_be_visible()
            expect(page.get_by_role("heading",name="Detected situation")).to_be_visible()
            expect(page.get_by_role("heading",name="Why Groq recommends this")).to_be_visible(timeout=15000)
            expect(summary.locator(".result-headline")).to_have_text("Consider accepting the call from Contact A: YES")
            # Run Contact B with an empty query, and verify the negative assertion.
            call["event_id"]="browser-call-b";call["recording_id"]="browser-call-b"
            call["context"]["counterpart"]="contact:b";call["signals"]["caller_reference"]="contact:b"
            page.get_by_label("Import JSON snapshot").set_input_files({"name":"call-b.json","mimeType":"application/json","buffer":json.dumps(call).encode()})
            expect(page.get_by_label("Event ID",exact=True)).to_have_value("browser-call-b")
            expect(page.get_by_text("Snapshot imported. Review fields and give consent.")).to_be_visible()
            expect(page.get_by_label("Question / retrieval query")).to_have_value("")
            page.get_by_label("I consent to storing this synthetic observation.").check()
            page.get_by_label("Allow Groq to process",exact=False).check()
            page.get_by_role("button",name="Commit & reason").click()
            expect(page.get_by_role("heading",name="accept_calls_from_contact: not yes")).to_be_visible(timeout=15000)
            expect(page.get_by_role("heading",name="accept_calls_from_contact: yes")).to_have_count(0)
            expect(page.get_by_text("Assertion confidence · negative assertion",exact=True)).to_be_visible()
            expect(page.get_by_role("heading",name="Why Groq recommends this")).to_be_visible(timeout=15000)
            expect(summary.get_by_text("YES",exact=True)).to_be_visible()
            expect(summary.locator(".result-value").nth(1)).not_to_have_text("N/A")
            expect(summary.locator(".result-headline")).to_have_text("Decline the meeting call: YES")
            # The action headline must update with the model response; do not
            # retain a previous caller's action or infer an opposite action from NO.
            expect(summary.get_by_text("Consider accepting the call from Contact A",exact=False)).to_have_count(0)
            page.set_viewport_size({"width":390,"height":844})
            expect(summary.locator(".result-headline")).to_be_visible()
            expect(summary.get_by_text("Advisory only · Separate authorization required",exact=True)).to_be_visible()
            page.get_by_role("button",name="Disconnect").click()
            expect(page.get_by_role("heading",name="Connect to begin")).to_be_visible()
            assert not errors,errors
            browser.close()
        print("Browser E2E passed: authenticate, edit, validate, ingest, inspect evidence, statement, grounded action explanation, safe clarification, disconnect (controlled provider).")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

if __name__ == "__main__":
    if "--controlled-provider-server" in sys.argv:
        run_controlled_provider_server()
    else:
        main()
