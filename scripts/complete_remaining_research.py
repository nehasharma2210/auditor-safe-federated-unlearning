#!/usr/bin/env python3
"""Run from repository root: python scripts/complete_remaining_research.py
Validates the existing event-1 salt candidate; never creates a replacement.
Also recomputes contribution inference from the event-level CSV.
"""
from pathlib import Path
import json,csv,sys,statistics
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"research_finalization"; OUT.mkdir(exist_ok=True)
def load(p):
    with p.open(encoding="utf-8") as f: return json.load(f)
def main():
    result={"event1_salt":{"status":"not_checked"},"contribution_inference":{}}
    try:
        sys.path.insert(0,str(ROOT))
        from certificates.protected_certificate import verify_client_commitment,open_metric_commitments
        sp=ROOT/"certificates/protected/salt_event_1_client_0.json"
        cp=ROOT/"certificates/protected/cert_event_1_client_0.json"
        bp=ROOT/"certificates/baseline/cert_event_1_client_0.json"
        salt=load(sp).get("salt_hex"); cert=load(cp); base=load(bp)
        if not isinstance(salt,str) or len(salt)!=64: raise ValueError("salt_hex missing or invalid")
        client_ok=verify_client_commitment(0,cert["client_commitment"],bytes.fromhex(salt))
        opened=open_metric_commitments(cert,base.get("verification_metrics",{}),salt)
        all_ok=bool(opened) and all(opened.values())
        result["event1_salt"]={"status":"verified" if client_ok and all_ok else "candidate_mismatch",
            "client_commitment_matches":client_ok,"metric_commitments_matching":sum(opened.values()),
            "metric_commitments_total":len(opened),"all_metric_commitments_match":all_ok,
            "salt_value_written_to_report":False}
    except Exception as e:
        result["event1_salt"]={"status":"not_verified","reason":str(e),"salt_value_written_to_report":False}
    cp=ROOT/"logs/auditor_privacy_master/contribution_model_access.csv"
    if not cp.exists(): cp=ROOT/"contribution_model_access.csv"
    try:
        with cp.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
        a=[float(r["top1_accuracy"]) for r in rows if r.get("top1_accuracy")]
        b=[float(r["top3_accuracy"]) for r in rows if r.get("top3_accuracy")]
        result["contribution_inference"]={"source":str(cp.relative_to(ROOT)),"n_events":len(rows),
            "mean_top1_accuracy":statistics.mean(a) if a else None,
            "mean_top3_accuracy":statistics.mean(b) if b else None}
    except Exception as e: result["contribution_inference"]={"status":"unavailable","reason":str(e)}
    (OUT/"remaining_audit_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("AUDIT COMPLETE")
    print("Event 1 salt:",result["event1_salt"]["status"])
    print("Contribution events:",result["contribution_inference"].get("n_events","N/A"))
    print("Output:",OUT)
if __name__=="__main__": main()
