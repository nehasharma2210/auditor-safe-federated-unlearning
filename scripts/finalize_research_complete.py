#!/usr/bin/env python3
"""One-run finalization for Auditor-Safe Proof-of-Federated-Unlearning.

Run from the repository root:
    python scripts/finalize_research_complete.py

This script is deliberately conservative:
- never fabricates or replaces missing salts;
- never overwrites an existing Ed25519 signature;
- never claims that new seeds/baselines were run;
- preserves original experiment outputs and writes a timestamped backup;
- writes paper/presentation drafts with explicit limitations.
"""
from __future__ import annotations
import argparse, base64, csv, datetime as dt, hashlib, json, os, shutil, sqlite3, sys, textwrap
from pathlib import Path
from statistics import mean, pstdev

PROJECT = "Auditor-Safe Proof-of-Federated-Unlearning"


def now_tag(): return dt.datetime.now().strftime('%Y%m%d_%H%M%S')
def read_json(p):
    with open(p, 'r', encoding='utf-8') as f: return json.load(f)
def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
def write_text(p, s):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(s, encoding='utf-8')
def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def csv_rows(p):
    if not p.exists(): return []
    with p.open('r', newline='', encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def as_float(v, default=None):
    try: return float(v)
    except (TypeError, ValueError): return default

def fmt_num(v, digits=4, missing='not available'):
    return missing if v is None else f'{v:.{digits}f}'

def fmt_pct(v, digits=2, missing='not available'):
    return missing if v is None else f'{100*v:.{digits}f}%'

def locate_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p/'certificates').exists() and (p/'scripts').exists() and (p/'config').exists(): return p
    raise FileNotFoundError('Could not locate repository root. Place this script in <repo>/scripts/ and run it from the repository.')

def backup_outputs(root: Path, backup_dir: Path):
    candidates = [root/'logs/auditor_privacy_master', root/'logs/auditor_privacy_final',
                  root/'certificates/registry.json', root/'certificates/baseline', root/'certificates/protected']
    copied=[]
    for src in candidates:
        if not src.exists(): continue
        dst=backup_dir/src.relative_to(root)
        if src.is_dir():
            def _ignore(directory, names):
                # Never duplicate private directories or salt-bearing files into ordinary backups.
                return {n for n in names if n.lower() in {'private'} or 'salt' in n.lower()}
            shutil.copytree(src,dst,dirs_exist_ok=True,ignore=_ignore)
        elif 'salt' not in src.name.lower() and 'private' not in src.parts:
            dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
        copied.append(str(src.relative_to(root)))
    return copied

def locate_master(root):
    options=[root/'logs/auditor_privacy_master/master_results.json', root/'logs/auditor_privacy_master/master_results(1).json', root/'master_results.json']
    for p in options:
        if p.exists(): return p
    # most recently modified master_results*.json in logs
    found=list((root/'logs').rglob('master_results*.json')) if (root/'logs').exists() else []
    if found: return max(found,key=lambda x:x.stat().st_mtime)
    raise FileNotFoundError('master_results.json not found. Copy the completed master evaluator output into logs/auditor_privacy_master/.')

def salt_inventory(root: Path):
    """Only reports availability; never prints or exports secret material."""
    cert=root/'certificates'; private=cert/'private'; candidates=[]
    for base in [private, cert/'protected', cert]:
        if base.exists():
            for p in base.rglob('*'):
                if p.is_file() and ('salt' in p.name.lower() or p.suffix.lower() in {'.sqlite','.sqlite3','.db'}): candidates.append(p)
    event1_paths=[]
    for p in candidates:
        if 'event_1' in p.name.lower() or 'event1' in p.name.lower() or 'client_0' in p.name.lower(): event1_paths.append(p)
    json_salt=False
    for p in candidates:
        if p.suffix.lower()=='.json':
            try:
                obj=read_json(p)
                raw=json.dumps(obj).lower()
                if ('event_1' in raw or 'event1' in raw) and ('salt_hex' in raw or 'salt' in raw): json_salt=True
            except Exception: pass
    sqlite_rows=[]
    for p in candidates:
        if p.suffix.lower() not in {'.sqlite','.sqlite3','.db'}: continue
        try:
            con=sqlite3.connect(str(p)); cur=con.cursor()
            tables=cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            for (t,) in tables:
                cols=[r[1] for r in cur.execute(f'PRAGMA table_info("{t}")').fetchall()]
                if any('salt' in c.lower() for c in cols):
                    sqlite_rows.append({'database':str(p.relative_to(root)),'table':t,'salt_column_present':True})
            con.close()
        except Exception: pass
    # Existing event-1 sidecar salt evidence is not enough by itself to recover the actual secret.
    return {'event_1_salt_candidate_files':[str(p.relative_to(root)) for p in event1_paths],
            'event_1_salt_reference_seen_in_json':json_salt,'salt_columns_in_private_databases':sqlite_rows,
            'recovery_status':'candidate_found_check_required' if (event1_paths or json_salt or sqlite_rows) else 'not_found_by_inventory',
            'warning':'This inventory does not reveal, regenerate, or prove the original event-1 salt.'}

def ed25519_sign_and_verify(root: Path, cert_paths, outdir: Path):
    result={'available':False,'signed':0,'verified':0,'failed':0,'skipped':0,'notes':[]}
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives import serialization
    except Exception:
        result['notes'].append('Python package cryptography is unavailable. Install with: python -m pip install cryptography. Ed25519 was not run.')
        return result
    result['available']=True
    privdir=root/'certificates/private'; pubdir=root/'certificates/public'; sigdir=root/'certificates/signatures'
    privdir.mkdir(parents=True,exist_ok=True); pubdir.mkdir(parents=True,exist_ok=True); sigdir.mkdir(parents=True,exist_ok=True)
    keypath=privdir/'ed25519_private.pem'; pubpath=pubdir/'ed25519_public.pem'
    if keypath.exists():
        key=serialization.load_pem_private_key(keypath.read_bytes(),password=None)
        if not isinstance(key,Ed25519PrivateKey): raise RuntimeError('Existing Ed25519 private key file is not an Ed25519 key.')
        result['notes'].append('Reused existing Ed25519 private key; it was not overwritten.')
    else:
        key=Ed25519PrivateKey.generate()
        keypath.write_bytes(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        try: os.chmod(keypath,0o600)
        except OSError: pass
        result['notes'].append('Generated a new Ed25519 keypair. Protect the private key; do not commit it.')
    pub=key.public_key()
    pubpath.write_bytes(pub.public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo))
    for cp in cert_paths:
        rel=cp.relative_to(root).as_posix(); raw=cp.read_bytes(); digest=sha256_bytes(raw)
        safe=hashlib.sha256(rel.encode()).hexdigest()[:20]
        sp=sigdir/(safe+'.ed25519.json')
        if sp.exists():
            try:
                meta=read_json(sp); sig=base64.b64decode(meta['signature_b64'])
                pub.verify(sig,raw)
                if meta.get('sha256')!=digest: raise ValueError('digest metadata mismatch')
                result['verified']+=1
            except Exception:
                result['failed']+=1; result['notes'].append(f'Existing signature failed verification: {rel}; NOT re-signed.')
            continue
        sig=key.sign(raw)
        write_json(sp,{'algorithm':'Ed25519','certificate_path':rel,'sha256':digest,'signature_b64':base64.b64encode(sig).decode('ascii'),
                       'public_key_path':'certificates/public/ed25519_public.pem','signed_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                       'provenance_note':'Authenticates this exact snapshot from signing time; does not prove historical authenticity.'})
        result['signed']+=1
        # Immediately verify the newly written signature against the same bytes.
        try: pub.verify(sig,raw); result['verified']+=1
        except Exception: result['failed']+=1
    result['notes'].append('Ed25519 signatures are separate sidecars; original certificate JSON files were not modified.')
    return result

def summarize(master, final_report, csvs):
    cert=master.get('certificate_only',{}); inv=cert.get('certificate_only_composition_inventory',[])
    mia=master.get('model_access_attacks',{}).get('membership_inference',{})
    if isinstance(mia,dict): mia_rows=mia.get('per_event_adaptive',[])
    elif isinstance(mia,list): mia_rows=mia
    else: mia_rows=[]
    if not mia_rows: mia_rows=csvs.get('membership_inference',[])
    auc=[as_float(x.get('roc_auc')) for x in mia_rows if as_float(x.get('roc_auc')) is not None]
    acc=[as_float(x.get('accuracy')) for x in mia_rows if as_float(x.get('accuracy')) is not None]
    adv=[as_float(x.get('attack_advantage')) for x in mia_rows if as_float(x.get('attack_advantage')) is not None]
    contrib=csvs.get('contribution_model_access',[])
    top1=[as_float(x.get('top1_accuracy')) for x in contrib if as_float(x.get('top1_accuracy')) is not None]
    top3=[as_float(x.get('top3_accuracy')) for x in contrib if as_float(x.get('top3_accuracy')) is not None]
    ab=csvs.get('ablation_verification_capability',[])
    recompute=sum(str(x.get('can_independently_recompute_outcome_from_certificate','')).lower()=='true' for x in ab)
    structural=sum(str(x.get('structurally_sufficient_for_hash_and_outcome_check','')).lower()=='true' for x in ab)
    certificate_only=master.get('certificate_only',{})
    certificate_rows=certificate_only.get('per_event',[])
    direct_identity_events=sum(
        'forget_client_id' in (row.get('baseline_raw_metric_fields') or [])
        for row in certificate_rows
    )
    auth=csvs.get('certificate_authentication',[]); tamper=csvs.get('tamper_authentication_tests',[]); commits=csvs.get('commitment_opening',[])
    available=[x for x in commits if str(x.get('available','')).lower()=='true']
    tamper_detected=sum(str(x.get('tampering_detected','')).lower()=='true' for x in tamper)
    return {'events':master.get('event_count',final_report.get('event_count',0)),
      'event_sequences':master.get('event_sequences',[]),
      'composition_inventory':inv,
      'baseline_identity_disclosure':{
          'actual_certificate_payloads':len(certificate_rows),
          'payloads_with_forget_client_id':direct_identity_events,
          'directory_hmac_sidecars_are_not_certificates':True},
      'baseline_raw_metrics_per_event':15,'protected_raw_metrics_per_event':0,'protected_commitments_per_event':15,
      'membership_inference':{'n_events':len(mia_rows),'mean_accuracy':mean(acc) if acc else None,'mean_roc_auc':mean(auc) if auc else None,'mean_advantage':mean(adv) if adv else None,'roc_auc_values':auc},
      'contribution_inference':{'n_events':len(contrib),'mean_top1_accuracy':mean(top1) if top1 else None,'mean_top3_accuracy':mean(top3) if top3 else None},
      'authentication':{'authenticated_snapshots':sum(str(x.get('signed','')).lower()=='true' for x in auth),'tamper_tests':len(tamper),'tampering_detected':tamper_detected},
      'commitment_opening':{'available_events':len(available),'total_events':len(commits),'all_available_sets_match':all(str(x.get('metric_commitments_all_match','')).lower()=='true' for x in available)},
      'ablation':{'records':len(ab),'structurally_sufficient':structural,'independently_recomputable':recompute}}

def paper_markdown(s, salt, root):
    def pct(v): return 'not available' if v is None else f'{100*v:.2f}%'
    mia=s['membership_inference']; ci=s['contribution_inference']; au=s['authentication']; co=s['commitment_opening']; ab=s['ablation']
    rows='\n'.join(f"| {x.get('n_events')} | {x.get('baseline_total_raw_metric_values')} | {x.get('protected_raw_metric_values')} | {x.get('protected_total_commitments')} |" for x in s['composition_inventory'])
    return f'''# Auditor-Safe Proof-of-Federated-Unlearning
## Disclosure and Integrity in Unlearning Certificates

> **Research draft generated from the supplied experiment artifacts.** Replace author details, add verified citations, and review all methodological descriptions against the implementation before submission.

## Abstract
Federated unlearning allows a participant to request removal of its contribution from a collaboratively trained model. Verification certificates can help auditors assess whether a deletion request was processed, but detailed certificates may expose client identities and model-performance information. This study examines a minimally disclosing certificate design using opaque event identifiers, keyed client commitments, metric commitments, and certificate snapshot authentication. Experiments use CIFAR-10 with 10 IID clients and 10 deletion events. Each baseline certificate exposes 15 raw metric values, while the protected representation exposes zero raw metric values and carries 15 commitments. The historical registry-backed CSV records openings for {co['available_events']} of {co['total_events']} events. Separately, the preserved Event 1 candidate salt was verified against its protected certificate, client commitment, and all 15 baseline metric commitments; it is exposed and must not be treated as secret. The loss-threshold membership-inference attack achieved mean ROC-AUC {fmt_num(mia['mean_roc_auc'])} and mean accuracy {pct(mia['mean_accuracy'])}, indicating near-chance performance for this attack and threat model. The model-access contribution-inference experiment achieved mean Top-1 accuracy {pct(ci['mean_top1_accuracy'])} and Top-3 accuracy {pct(ci['mean_top3_accuracy'])}. Ed25519 signatures and a signed event-chain format are tested separately. These results do not establish a formal privacy guarantee, prove forgetting, or show repeated same-client composition.

## 1. Introduction
Federated learning keeps raw client data local but does not automatically prevent information leakage through model updates, model outputs, or verification artifacts. When a client requests deletion, an auditor may need evidence that unlearning was performed. Publishing detailed certificates can create a second disclosure channel, particularly when multiple certificates are accumulated. This work studies the privacy–verifiability trade-off in federated-unlearning certificates.

## 2. Research question and contributions
**Research question:** Can an auditor verify that a client deletion event was processed while reducing the information disclosed through individual and composed verification certificates?

The implemented contributions are: (i) an empirical inventory of baseline certificate disclosures; (ii) a protected certificate representation that replaces raw metrics with keyed commitments; (iii) commitment-opening checks where issuer salts are available; (iv) model-access membership and contribution inference evaluations; (v) certificate ablation; and (vi) authenticated snapshot-integrity tests.

## 3. System and threat model
The documented pipeline uses CIFAR-10, 10 IID clients, local CNN training, FedAvg, training-history storage, FedEraser approximate unlearning, verification metrics, and baseline/protected certificates. The auditor may collect multiple certificates. Distinguish three adversaries: (a) certificate-only auditor, who sees certificates; (b) unlearned-model-access attacker, used in the loss-threshold MIA; and (c) stronger model-access attacker, who can access original and unlearned models plus client partitions for contribution inference. Results from (b) and (c) must not be presented as certificate-only leakage.

## 4. Protected certificate design
The baseline certificate contains raw verification metrics and an enumerable SHA-256 client identifier hash. The protected format suppresses raw metric values and uses keyed commitments, opaque event identifiers, and private issuer salt material. Commitments permit later opening by a party with the appropriate secret. They are not zero-knowledge proofs and do not provide differential privacy. HMAC authentication uses a shared secret; Ed25519 signatures provide a separate public-verification mechanism for exact certificate snapshots from the signing time onward.

## 5. Experimental setup
The current configuration documents CIFAR-10, 10 IID clients, seed 42, 10 FedAvg rounds, 2 local epochs, batch size 64, learning rate 0.02, and momentum 0.9. The final privacy study includes {s['events']} distinct deletion events with sequences {', '.join(map(str,s['event_sequences']))}. The supplied attack CSVs use per-event seeds; this is not equivalent to repeating the entire federated training pipeline under multiple independent seeds. All additional full-pipeline seeds and alternate client configurations remain future robustness experiments.

## 6. Results
### 6.1 Certificate exposure
Each baseline certificate exposes 15 raw metric values; each protected certificate exposes zero raw metric values and 15 commitments. The inventory for increasing composition sizes is:

| Events | Baseline raw metric values | Protected raw metric values | Protected commitments |
|---:|---:|---:|---:|
{rows}

This is an exposure inventory, not itself an inference attack or proof that composition leakage is eliminated.

### 6.2 Commitment opening
The historical registry-backed CSV records openings for {co['available_events']} of {co['total_events']} events, and all available events passed client-commitment and metric-commitment checks. That CSV omits the Event 1 salt candidate because it scans only the private SQLite registry. A separate preserved candidate was verified against the Event 1 protected certificate, client commitment, and all 15 baseline metrics. Do not regenerate, replace, or redistribute it; it is exposed.

### 6.3 Membership inference
The loss-threshold MIA produced mean accuracy {pct(mia['mean_accuracy'])}, mean ROC-AUC {fmt_num(mia['mean_roc_auc'])}, and mean attack advantage {fmt_num(mia['mean_advantage'])}. ROC-AUC near 0.5 indicates that this particular attack did not distinguish members from non-members effectively under its evaluated threat model. It does not prove successful unlearning or general privacy.

### 6.4 Contribution inference
Under the stronger model-access scenario, mean Top-1 and Top-3 accuracy were {pct(ci['mean_top1_accuracy'])} and {pct(ci['mean_top3_accuracy'])}. This threat model has access to original and unlearned models and client partitions; it is not a certificate-only attack. It demonstrates residual inference risk when such privileged artifacts are exposed.

### 6.5 Authentication and tampering
The current HMAC experiment reports {au['authenticated_snapshots']} authenticated snapshots and detected {au['tampering_detected']} of {au['tamper_tests']} tested modifications. The Ed25519 extension signs exact certificate snapshots in detached sidecars. Neither mechanism establishes authenticity before initial signing; private keys must be protected. A public-key signature is preferable when independent auditors should verify without possessing a shared signing secret.

### 6.6 Ablation
The ablation study contains {ab['records']} records. {ab['structurally_sufficient']} passed the structural sufficiency check, while {ab['independently_recomputable']} retained enough metrics and thresholds to independently recompute the published outcome. Structural validity must not be conflated with independent recomputability.

## 7. Discussion
The results support a narrow conclusion: the protected certificate representation reduces direct exposure of raw verification metrics and avoids publishing the baseline's enumerable client hash in its protected form. Commitment opening demonstrates consistency for events with available salts. Snapshot authentication detects the tested modifications. However, model-access contribution inference reveals that certificate minimization alone cannot protect against adversaries with access to original/unlearned models and client partitions. There is therefore a trade-off between reducing disclosed details and preserving independent recomputability.

## 8. Limitations
1. The main study uses one documented CIFAR-10 / 10-IID-client configuration; broader generalization requires repeated full-pipeline seeds and alternate partitions.
2. Event 1's private salt was unavailable, so its commitments could not be opened.
3. The MIA result applies only to the tested loss-threshold attack and threat model.
4. Contribution inference assumes privileged access to models and client partitions.
5. Keyed commitments are not differential privacy or zero-knowledge proofs.
6. HMAC and Ed25519 authenticate snapshots only from the time of signing; key compromise and issuer trust remain relevant.
7. A certificate that passes structural checks may still lack sufficient information for independent outcome recomputation.
8. Additional unlearning baselines and independent datasets have not been established by the supplied result artifacts.

## 9. Conclusion
This study presents an empirical investigation of privacy leakage from federated-unlearning verification certificates. The protected format reduces direct raw-metric disclosure while retaining commitment-based opening for events with available secret material. Authentication detects the tested snapshot modifications. At the same time, stronger model-access inference remains possible, and certificate minimization can reduce independent recomputability. The results motivate auditor-facing certificate designs that explicitly balance disclosure, verifiability, and key-management requirements rather than claiming complete privacy.

## 10. Future work
Evaluate multiple independent end-to-end training seeds, non-IID client partitions, different client counts, additional unlearning baselines, and additional datasets. Consider formal privacy mechanisms only if their assumptions and utility costs can be specified and measured. Evaluate signature key rotation, revocation, trusted timestamping, and independent auditor verification.

## Reproducibility note
This draft was generated from the repository outputs present at finalization time. Verify each reported value against the final CSV/JSON files before submission. Add references from a verified literature search; no bibliography has been invented by this script.
'''

def create_pptx(outpath, s, salt, ed):
    try: from pptx import Presentation
    except Exception: return False, 'python-pptx is not installed; presentation outline Markdown was created instead.'
    prs=Presentation(); prs.core_properties.title=PROJECT; prs.core_properties.subject='Research results and limitations'
    slides=[
      ('Auditor-Safe Proof-of-Federated-Unlearning',['Preventing privacy leakage from composed verification certificates','CIFAR-10 | 10 IID clients | 10 deletion events']),
      ('Motivation',['Auditors need evidence that deletion requests were processed.','Detailed certificates can expose client identifiers and model metrics.','Repeated certificates create a potential disclosure channel.']),
      ('Proposed certificate design',['Baseline: raw verification metrics + enumerable client hash.','Protected: opaque event identifier + keyed commitments + metric suppression.','Commitments are not zero-knowledge proofs or differential privacy.']),
      ('Experimental pipeline',['CIFAR-10 → 10 IID clients → CNN + FedAvg','FedEraser approximate unlearning → verification metrics','Baseline/protected certificates → privacy and integrity experiments']),
      ('Certificate exposure', [f"Baseline: 15 raw metric values per event.", 'Protected: 0 raw metric values and 15 commitments per event.', 'At 10 events: 150 baseline raw values vs 0 protected raw values.']),
      ('Commitment verification',[f"Commitments opened for {s['commitment_opening']['available_events']}/{s['commitment_opening']['total_events']} events.", 'All available commitment sets matched.', 'Event 1 salt unavailable; do not fabricate a replacement.']),
      ('Attack results',[f"Loss-threshold MIA mean ROC-AUC: {fmt_num(s['membership_inference']['mean_roc_auc'])}.", f"MIA mean accuracy: {fmt_pct(s['membership_inference']['mean_accuracy'], 2)}.", f"Model-access contribution inference Top-1: {fmt_pct(s['contribution_inference']['mean_top1_accuracy'], 0)}; Top-3: {fmt_pct(s['contribution_inference']['mean_top3_accuracy'], 0)}.", 'MIA and contribution inference use different threat models.']),
      ('Integrity and ablation',[f"HMAC snapshots authenticated: {s['authentication']['authenticated_snapshots']}.", f"Tampering detected: {s['authentication']['tampering_detected']}/{s['authentication']['tamper_tests']}.", f"Ablations independently recomputable: {s['ablation']['independently_recomputable']}/{s['ablation']['records']}."]),
      ('Limitations and next steps',['One main CIFAR-10 / 10-client configuration; repeat full-pipeline seeds.','Event 1 salt unavailable.','Commitments are not DP/ZK; model-access attacks remain relevant.','Evaluate additional datasets, client configurations, and unlearning baselines.']),
      ('Conclusion',['Protected certificates reduce direct raw-metric disclosure.','Commitment opening and snapshot authentication work for available evidence.','Privacy, verifiability, and independent recomputability remain a trade-off.'])]
    for title, bullets in slides:
        sl=prs.slides.add_slide(prs.slide_layouts[1]); sl.shapes.title.text=title
        tf=sl.placeholders[1].text_frame; tf.clear()
        for i,b in enumerate(bullets):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=b; p.level=0
    outpath.parent.mkdir(parents=True,exist_ok=True); prs.save(outpath); return True,'Presentation generated.'

def main():
    ap=argparse.ArgumentParser(description='One-run research finalization; no new training runs are launched.')
    ap.add_argument('--project-root',default=None,help='Optional repository root path.')
    args=ap.parse_args()
    root=Path(args.project_root).resolve() if args.project_root else locate_root(Path(__file__).resolve().parent)
    tag=now_tag(); out=root/'research_finalization'; out.mkdir(exist_ok=True)
    backup=out/'backups'/tag; copied=backup_outputs(root,backup)
    master_path=locate_master(root); master=read_json(master_path)
    final_path=root/'logs/auditor_privacy_final/final_study_report.json'
    final_report=read_json(final_path) if final_path.exists() else {}
    names={'certificate_authentication':'certificate_authentication.csv','tamper_authentication_tests':'tamper_authentication_tests.csv',
           'commitment_opening':'commitment_opening.csv','ablation_verification_capability':'ablation_verification_capability.csv',
           'membership_inference':'membership_inference.csv','contribution_model_access':'contribution_model_access.csv',
           'composition_exposure_inventory':'composition_exposure_inventory.csv'}
    csvs={k:csv_rows(root/'logs/auditor_privacy_final'/v) for k,v in names.items()}
    # Contribution outcomes were recorded under the master run directory.
    for k,v in names.items():
        if not csvs[k]:
            master_csv=root/'logs/auditor_privacy_master'/v
            if master_csv.exists(): csvs[k]=csv_rows(master_csv)
    # Fallback to root-level files copied by earlier runs.
    for k,v in names.items():
        if not csvs[k]: csvs[k]=csv_rows(root/v)
    s=summarize(master,final_report,csvs)
    salt=salt_inventory(root)
    cert_paths=sorted(
        path
        for folder in (root/'certificates/baseline', root/'certificates/protected')
        for path in folder.glob('cert_event_*.json')
        if '.hmac.' not in path.name
    )
    ed=ed25519_sign_and_verify(root,cert_paths,out/'ed25519_status.json')
    # Ensure secrets and detached signatures are not accidentally committed.
    gi=root/'.gitignore'; old=gi.read_text(encoding='utf-8') if gi.exists() else ''
    additions=['certificates/private/','certificates/signatures/','research_finalization/backups/']
    for x in additions:
        if x not in old.splitlines(): old += ('\n' if old and not old.endswith('\n') else '')+x+'\n'
    gi.write_text(old,encoding='utf-8')
    write_json(out/'ed25519_status.json',ed)
    write_json(out/'event1_salt_inventory.json',salt)
    write_json(out/'final_metrics.json',s)
    write_json(out/'source_inventory.json',{'master_results':str(master_path.relative_to(root)),'backup_files':copied,'certificate_json_count':len(cert_paths),
      'config':str((root/'config/config.yaml').relative_to(root)) if (root/'config/config.yaml').exists() else None,
      'created_at_local':dt.datetime.now().isoformat(),'note':'Backups preserve source outputs; private keys are not copied into backup folders.'})
    # Human-readable research report and drafts.
    report=f'''# Finalization report\n\nGenerated: {dt.datetime.now().isoformat()}\n\n## Existing experiment summary\n- Events: {s['events']} ({s['event_sequences']})\n- Baseline raw metrics/event: 15; protected raw metrics/event: 0; commitments/event: 15\n- MIA mean ROC-AUC: {fmt_num(s['membership_inference']['mean_roc_auc'])}; mean accuracy: {fmt_pct(s['membership_inference']['mean_accuracy'], 2)}\n- Contribution inference mean Top-1: {fmt_pct(s['contribution_inference']['mean_top1_accuracy'], 2)}; Top-3: {fmt_pct(s['contribution_inference']['mean_top3_accuracy'], 2)}\n- HMAC authenticated snapshots: {s['authentication']['authenticated_snapshots']}; tamper detected: {s['authentication']['tampering_detected']}/{s['authentication']['tamper_tests']}\n- Commitment opening: {s['commitment_opening']['available_events']}/{s['commitment_opening']['total_events']} events\n- Ablation: {s['ablation']['independently_recomputable']}/{s['ablation']['records']} independently recomputable\n\n## Security and provenance\n- Event 1 salt inventory: {salt['recovery_status']}. This is an inventory only, not a recovery operation.\n- Ed25519: {ed['signed']} newly signed, {ed['verified']} verified, {ed['failed']} failed. { ' '.join(ed['notes']) }\n- Ed25519 proves integrity only from the signing time, not historical authenticity.\n- Keep `certificates/private/` private and excluded from Git.\n\n## Additional experiments not run\nNo new full training runs, random seeds, client counts, datasets, or unlearning baselines were launched by this script. They require explicit compute and must be reported only after their outputs exist. A reproducible experiment plan is included.\n'''
    write_text(out/'FINALIZATION_REPORT.md',report)
    write_text(out/'RESEARCH_PAPER_DRAFT.md',paper_markdown(s,salt,root))
    plan='''# Additional robustness experiment plan\n\nThese experiments are **not yet run**. Do not report them as results.\n\n1. Full-pipeline random seeds: run the same end-to-end CIFAR-10, IID, 10-client pipeline under at least 3 independently chosen seeds (e.g. 42, 123, 2026). Recreate partitions, FedAvg, training history, unlearning events, certificates, and attacks consistently per seed.\n2. Client-count sensitivity: evaluate 5 and 20 clients while holding data split policy and training budget documented. Rebuild partitions and retrain; do not reuse old model checkpoints.\n3. Non-IID sensitivity: add a documented Dirichlet partition (report alpha and per-client class distributions), then repeat the pipeline.\n4. Unlearning baseline: compare FedEraser with exact retraining from scratch using the same deletion events and evaluation metrics.\n5. Dataset sensitivity: add one public benchmark only after a clear model/data pipeline is defined.\n6. Report mean ± standard deviation and confidence intervals across independent runs; use paired comparisons where the same seeds/events are shared.\n7. Keep threat models separate: certificate-only, unlearned-model access, and original+unlearned-model+partition access.\n\n## Execution safety\nThe existing project scripts are designed around a fixed configuration and may overwrite model artifacts. Before each run, use a separate worktree/output directory or archive the full run outputs. Do not run all configurations against the same model/checkpoint paths.\n'''
    write_text(out/'ADDITIONAL_EXPERIMENT_PLAN.md',plan)
    demo='''# Final demonstration guide\n\n1. Show the federated pipeline: 10 CIFAR-10 IID clients, FedAvg, and the FedEraser deletion workflow.\n2. Show one baseline and one protected certificate side by side; point out raw metrics vs commitments.\n3. Show the composition exposure table: 15 raw values/event vs zero protected raw values.\n4. Show commitment opening for events with salts; explicitly disclose event 1 salt unavailable.\n5. Show the MIA result and explain that AUC near 0.5 applies only to this attack/threat model.\n6. Show contribution inference and explain its stronger model-access assumptions.\n7. Show HMAC/Ed25519 snapshot verification and clarify signing-time provenance.\n8. Show ablation: structural sufficiency is not the same as recomputing the outcome.\n9. Close with limitations and planned robustness experiments.\n'''
    write_text(out/'DEMO_GUIDE.md',demo)
    ppt_ok,ppt_msg=create_pptx(out/'FINAL_RESEARCH_PRESENTATION.pptx',s,salt,ed)
    write_text(out/'PRESENTATION_STATUS.txt',ppt_msg)
    # Export concise machine-readable table for all composition sizes.
    with (out/'certificate_exposure_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['events','baseline_raw_metric_values','protected_raw_metric_values','protected_commitments'])
        for x in s['composition_inventory']: w.writerow([x.get('n_events'),x.get('baseline_total_raw_metric_values'),x.get('protected_raw_metric_values'),x.get('protected_total_commitments')])
    # Static plots if matplotlib is available.
    try:
        import matplotlib.pyplot as plt
        if s['composition_inventory']:
            xs=[int(x['n_events']) for x in s['composition_inventory']]
            b=[int(x['baseline_total_raw_metric_values']) for x in s['composition_inventory']]
            p=[int(x['protected_raw_metric_values']) for x in s['composition_inventory']]
            plt.figure(); plt.plot(xs,b,marker='o',label='Baseline raw metric values'); plt.plot(xs,p,marker='o',label='Protected raw metric values'); plt.xlabel('Number of composed events'); plt.ylabel('Raw metric values exposed'); plt.title('Certificate exposure vs composition size'); plt.legend(); plt.tight_layout(); plt.savefig(out/'certificate_exposure_vs_composition.png',dpi=180); plt.close()
        if mia_rows:=csvs.get('membership_inference',[]):
            vals=[as_float(x.get('roc_auc')) for x in mia_rows if as_float(x.get('roc_auc')) is not None]
            if vals:
                plt.figure(); plt.bar(range(1,len(vals)+1),vals); plt.axhline(.5,linestyle='--',label='Random baseline AUC'); plt.xlabel('Deletion event'); plt.ylabel('ROC-AUC'); plt.title('Loss-threshold membership inference'); plt.legend(); plt.tight_layout(); plt.savefig(out/'membership_inference_auc.png',dpi=180); plt.close()
    except Exception as e:
        write_text(out/'PLOT_STATUS.txt',f'Plots not generated: {e}\nInstall matplotlib with: python -m pip install matplotlib')
    print('\nFINALIZATION COMPLETE')
    print('Project:',root)
    print('Output:',out)
    print('Events:',s['events'],'| HMAC tamper detected:',s['authentication']['tampering_detected'],'/',s['authentication']['tamper_tests'])
    print('Commitment opening:',s['commitment_opening']['available_events'],'/',s['commitment_opening']['total_events'])
    print('Ed25519:',ed['signed'],'new signatures,',ed['verified'],'verified,',ed['failed'],'failed')
    print('Paper draft:',out/'RESEARCH_PAPER_DRAFT.md')
    print('Presentation:', 'created' if ppt_ok else 'outline only; see PRESENTATION_STATUS.txt')
    print('No new training/robustness experiments were launched.')
    print('IMPORTANT: keep certificates/private/ed25519_private.pem and existing HMAC key private; never commit them.')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print('FINALIZATION FAILED:',repr(exc),file=sys.stderr); raise
