"""
LLM Semantic Layer — Social Engineering Detection
==================================================
Detects phishing emails that structural/semantic ML features cannot catch:
plain-text social engineering with no brand impersonation, no URL deception,
and no obfuscation.

Pipeline position:
  Stage 1: Structural model (18 features) scores all emails
  Stage 2: THIS SCRIPT — invoked only on emails that passed Stage 1
           (model score < QRN threshold, i.e. structural model uncertain)
  Stage 3: Combined decision using both scores

The LLM analyses email text for 11 social manipulation signals:
  1.  URGENCY_ACTION        — time pressure to act without thinking
  2.  AUTHORITY_CLAIM       — impersonates CEO, IT, bank, government
  3.  UNUSUAL_REQUEST       — gift cards, wire transfer, credentials, money
  4.  SECRECY_REQUEST       — asks recipient not to tell anyone
  5.  IMPLAUSIBLE_PRETEXT   — scenario too convenient or elaborate
  6.  ISOLATION             — bypasses normal channels or contacts
  7.  REWARD_OR_THREAT      — implausible reward or negative consequence
  8.  TOO_GOOD_TO_BE_TRUE   — lottery, inheritance, windfall, easy money
  9.  OFFICIAL_NO_IDENTITY  — official framing without identified organisation
  10. CONTEXTLESS_FAMILIARITY — assumes prior contact that does not exist
  11. NORMALISED_ABNORMAL   — sensitive request made to sound routine

Usage:
    # Score only zero-feature phishing and test on zero-feature legitimate:
    python3 llm_semantic_layer.py \\
        --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \\
        --corpus_root    ./corpus \\
        --output_dir     ./pipeline_output/llm_layer \\
        --mode           evaluate

    # Score emails that passed the structural model in production:
    python3 llm_semantic_layer.py \\
        --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \\
        --model_scores   ./pipeline_output/robust_model/scores.parquet \\
        --corpus_root    ./corpus \\
        --output_dir     ./pipeline_output/llm_layer \\
        --mode           production \\
        --qrn_threshold  0.50

    # Score a single email file:
    python3 llm_semantic_layer.py \\
        --eml_file  ./corpus/nazario/phishing/20051114-259.eml \\
        --output_dir ./pipeline_output/llm_layer \\
        --mode       single
"""

import argparse, email, email.policy, json, re, sys, time, warnings
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# ── Arguments ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--feature_matrix', default=None)
parser.add_argument('--model_scores',   default=None,
                    help='Parquet with email_path + structural_score columns')
parser.add_argument('--corpus_root',    default='./corpus',
                    help='Root of the email corpus (parent of nazario/, enron/, etc.)')
parser.add_argument('--eml_file',       default=None,
                    help='Single .eml file to score (use with --mode single)')
parser.add_argument('--output_dir',     default='./pipeline_output/llm_layer')
parser.add_argument('--mode',           default='evaluate',
                    choices=['evaluate', 'production', 'single'],
                    help='evaluate: test on zero-feature corpus populations. '
                         'production: score emails below structural QRN threshold. '
                         'single: score one email file.')
parser.add_argument('--qrn_threshold',  type=float, default=0.50,
                    help='Structural model QRN threshold. Emails scoring below '
                         'this threshold are passed to LLM layer.')
parser.add_argument('--max_emails',     type=int, default=None,
                    help='Limit number of emails scored (for testing)')
parser.add_argument('--max_body_chars', type=int, default=3000,
                    help='Truncate email body at this many characters')
parser.add_argument('--confidence_threshold', type=float, default=0.65,
                    help='LLM confidence threshold above which to flag as phishing')
parser.add_argument('--delay_seconds',  type=float, default=0.5,
                    help='Delay between API calls to avoid rate limiting')
args = parser.parse_args()

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)

# ── Email text extraction ─────────────────────────────────────────────────────
def extract_email_content(eml_path: str) -> dict:
    """
    Extract subject, sender display name, sender domain, auth status,
    and plain text body from an .eml file.
    """
    try:
        with open(eml_path, 'rb') as f:
            msg = email.message_from_binary_file(f)
    except Exception as e:
        return {'error': str(e)}

    subject = str(msg.get('Subject', '') or '').strip()
    from_raw = str(msg.get('From', '') or '').strip()
    date_raw = str(msg.get('Date', '') or '').strip()

    # Parse display name and domain
    display_name, sender_addr = '', ''
    m = re.match(r'^"?([^"<]*)"?\s*<?([^>]*)>?$', from_raw)
    if m:
        display_name = m.group(1).strip().strip('"')
        sender_addr  = m.group(2).strip()
    else:
        sender_addr = from_raw
    sender_domain = sender_addr.split('@')[-1].lower() if '@' in sender_addr else ''

    # Auth result (simple check)
    auth_header = str(msg.get('Authentication-Results', '') or '')
    dkim_pass = 'dkim=pass' in auth_header.lower()
    spf_pass  = 'spf=pass'  in auth_header.lower()
    auth_note = ('DKIM and SPF passed' if dkim_pass and spf_pass
                 else 'DKIM passed' if dkim_pass
                 else 'SPF passed'  if spf_pass
                 else 'No authentication passed')

    # Extract plain text body — prefer text/plain, fall back to HTML stripped
    body = ''
    try:
        if msg.is_multipart():
            for part in msg.walk():
                ct = part.get_content_type()
                if ct == 'text/plain':
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset() or 'utf-8'
                        body = payload.decode(charset, errors='ignore')
                        break
                elif ct == 'text/html' and not body:
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset() or 'utf-8'
                        raw_html = payload.decode(charset, errors='ignore')
                        # Strip HTML tags for plain text
                        body = re.sub(r'<[^>]+>', ' ', raw_html)
                        body = re.sub(r'&nbsp;', ' ', body)
                        body = re.sub(r'&amp;',  '&', body)
                        body = re.sub(r'&lt;',   '<', body)
                        body = re.sub(r'&gt;',   '>', body)
                        body = re.sub(r'\s+', ' ', body).strip()
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                charset = msg.get_content_charset() or 'utf-8'
                body = payload.decode(charset, errors='ignore')
    except Exception:
        body = ''

    # Clean and truncate body
    body = re.sub(r'\s+', ' ', body).strip()
    if len(body) > args.max_body_chars:
        body = body[:args.max_body_chars] + '... [truncated]'

    return {
        'subject':       subject,
        'display_name':  display_name,
        'sender_addr':   sender_addr,
        'sender_domain': sender_domain,
        'auth_note':     auth_note,
        'date':          date_raw,
        'body':          body,
        'error':         None,
    }

# ── LLM prompt ────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert email security analyst specialising in social engineering and phishing detection. Your task is to analyse an email for signs of social manipulation.

You are looking specifically for psychological manipulation tactics — not technical deception (URL obfuscation, brand impersonation etc.) which is handled by a separate system. Focus entirely on whether the EMAIL TEXT attempts to manipulate the recipient's behaviour through social engineering.

Analyse for exactly these 11 manipulation signals. For each signal, state whether it is PRESENT or ABSENT, and if PRESENT give a brief quote or description from the email as evidence.

MANIPULATION SIGNALS:
1. URGENCY_ACTION: Creates artificial time pressure to force action without thinking. Examples: "act within 24 hours", "your account will be suspended", "respond immediately".
2. AUTHORITY_CLAIM: Impersonates or invokes authority — CEO, IT department, bank, government, legal entity. The claim may be implicit (official tone, institutional language) not just explicit.
3. UNUSUAL_REQUEST: Asks the recipient to do something outside normal behaviour — buy gift cards, make a wire transfer, provide passwords or credentials, pay a fee, share personal information.
4. SECRECY_REQUEST: Asks the recipient to keep the communication confidential, not tell colleagues, or bypass normal approval processes.
5. IMPLAUSIBLE_PRETEXT: The reason given for the request is too convenient, elaborate, or implausible. The scenario has been constructed to justify the request.
6. ISOLATION: Directs the recipient to use unusual contact methods, bypass normal channels, or contact a different person or number than expected.
7. REWARD_OR_THREAT: Offers an implausible reward OR threatens a negative consequence (legal action, account closure, job loss) to motivate compliance.
8. TOO_GOOD_TO_BE_TRUE: Presents an implausibly attractive opportunity — lottery winnings, unclaimed inheritance, guaranteed investment returns, unexpected prize, easy money, crypto airdrop.
9. OFFICIAL_NO_IDENTITY: Uses official-sounding language, notification framing, or institutional authority cues (account alerts, security notices, policy updates) WITHOUT identifying a specific named organisation.
10. CONTEXTLESS_FAMILIARITY: References a prior relationship, conversation, or agreement that is not established — "as we discussed", "following up on your request", "per your instructions" — with no context provided.
11. NORMALISED_ABNORMAL: Makes a sensitive, unusual, or high-risk request sound routine or procedural — as if verifying banking details, sharing credentials, or making payments is a normal administrative step.

After analysing each signal, provide:
- A list of which signals are PRESENT
- An overall confidence score from 0.0 to 1.0 that this is a social engineering / phishing email (0.0 = definitely legitimate, 1.0 = definitely phishing)
- A one-sentence verdict

Respond ONLY with valid JSON in exactly this format:
{
  "signals": {
    "URGENCY_ACTION":        {"present": true/false, "evidence": "quote or description or null"},
    "AUTHORITY_CLAIM":       {"present": true/false, "evidence": "..."},
    "UNUSUAL_REQUEST":       {"present": true/false, "evidence": "..."},
    "SECRECY_REQUEST":       {"present": true/false, "evidence": "..."},
    "IMPLAUSIBLE_PRETEXT":   {"present": true/false, "evidence": "..."},
    "ISOLATION":             {"present": true/false, "evidence": "..."},
    "REWARD_OR_THREAT":      {"present": true/false, "evidence": "..."},
    "TOO_GOOD_TO_BE_TRUE":   {"present": true/false, "evidence": "..."},
    "OFFICIAL_NO_IDENTITY":  {"present": true/false, "evidence": "..."},
    "CONTEXTLESS_FAMILIARITY":{"present": true/false, "evidence": "..."},
    "NORMALISED_ABNORMAL":   {"present": true/false, "evidence": "..."}
  },
  "signals_present": ["list", "of", "present", "signal", "names"],
  "confidence": 0.0,
  "verdict": "one sentence"
}"""

def build_user_prompt(content: dict) -> str:
    parts = []
    if content.get('subject'):
        parts.append(f"Subject: {content['subject']}")
    if content.get('display_name'):
        parts.append(f"Sender name: {content['display_name']}")
    if content.get('sender_addr'):
        parts.append(f"Sender address: {content['sender_addr']}")
    parts.append(f"Authentication: {content.get('auth_note', 'unknown')}")
    parts.append("")
    parts.append("Email body:")
    parts.append(content.get('body', '[empty body]') or '[empty body]')
    return '\n'.join(parts)

# ── API call ───────────────────────────────────────────────────────────────────
def call_llm(user_content: str) -> dict:
    """Call Anthropic API via SDK and parse structured JSON response."""
    try:
        import anthropic
    except ImportError:
        return {'api_error': 'anthropic SDK not installed — run: pip install anthropic'}

    try:
        client = anthropic.Anthropic()   # picks up ANTHROPIC_API_KEY from environment
        message = client.messages.create(
            model='claude-sonnet-4-20250514',
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[{'role': 'user', 'content': user_content}],
        )
        text = message.content[0].text.strip()
        # Strip markdown fences if present
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        result = json.loads(text)
        result['api_error'] = None
        return result
    except json.JSONDecodeError as e:
        return {'api_error': f'JSON parse error: {e}',
                'raw': text if 'text' in dir() else ''}
    except Exception as e:
        return {'api_error': str(e)}

# ── Score one email ────────────────────────────────────────────────────────────
def score_email(eml_path: str) -> dict:
    """Extract content from .eml file, call LLM, return structured result."""
    content = extract_email_content(eml_path)
    if content.get('error'):
        return {'eml_path': eml_path, 'extraction_error': content['error'],
                'subject': '', 'sender_addr': '',
                'confidence': None, 'signals_present': [], 'verdict': None}

    user_prompt = build_user_prompt(content)
    llm_result  = call_llm(user_prompt)

    if llm_result.get('api_error'):
        return {'eml_path': eml_path, 'api_error': llm_result['api_error'],
                'subject':      content['subject'],
                'sender_addr':  content['sender_addr'],
                'confidence': None, 'signals_present': [], 'verdict': None}

    return {
        'eml_path':         eml_path,
        'subject':          content['subject'],
        'sender_addr':      content['sender_addr'],
        'confidence':       llm_result.get('confidence', 0.0),
        'verdict':          llm_result.get('verdict', ''),
        'signals_present':  llm_result.get('signals_present', []),
        'n_signals':        len(llm_result.get('signals_present', [])),
        'signal_detail':    llm_result.get('signals', {}),
        'api_error':        None,
    }

# ── Resolve corpus path ────────────────────────────────────────────────────────
def resolve_path(email_path: str, corpus_root: str) -> Optional[str]:
    """
    email_path in feature matrix is absolute on user's machine.
    Re-resolve it relative to corpus_root on current machine.
    """
    p = Path(email_path)
    # Try absolute path first
    if p.exists():
        return str(p)
    # Find 'corpus' in the path and rebuild from corpus_root
    parts = p.parts
    for i, part in enumerate(parts):
        if part == 'corpus' and i + 1 < len(parts):
            relative = Path(*parts[i+1:])
            candidate = Path(corpus_root) / relative
            if candidate.exists():
                return str(candidate)
    # Last resort: filename only
    candidate = Path(corpus_root) / p.name
    if candidate.exists():
        return str(candidate)
    return None

# ── Evaluate mode ─────────────────────────────────────────────────────────────
def run_evaluate():
    """
    Test LLM on zero-feature phishing and zero-feature legitimate populations.
    These are the hardest cases: structural model has NO signal for either class.
    """
    if not args.feature_matrix:
        print("ERROR: --feature_matrix required for evaluate mode")
        sys.exit(1)

    print(f"Loading feature matrix: {args.feature_matrix}")
    if args.feature_matrix.endswith('.csv'):
        df = pd.read_csv(args.feature_matrix)
    else:
        df = pd.read_parquet(args.feature_matrix)

    feat_cols = [c for c in df.columns if c not in ['email_path','label','source']]

    # Select target populations
    zero_ph  = df[(df['label']==1) & (df[feat_cols]==0).all(axis=1)].copy()
    zero_leg = df[(df['label']==0) & (df[feat_cols]==0).all(axis=1)].copy()

    print(f"  Zero-feature phishing:   {len(zero_ph):,}")
    print(f"  Zero-feature legitimate: {len(zero_leg):,}")

    # Limit for testing
    if args.max_emails:
        zero_ph  = zero_ph.iloc[:args.max_emails]
        zero_leg = zero_leg.iloc[:min(args.max_emails, len(zero_leg))]
        print(f"  Limited to {args.max_emails} emails per class")

    corpus_root = args.corpus_root
    results = []
    errors  = 0

    def score_population(pop_df, label_name, label_val):
        nonlocal errors
        print(f"\nScoring {label_name} ({len(pop_df):,} emails)...")
        for i, (_, row) in enumerate(pop_df.iterrows()):
            resolved = resolve_path(row['email_path'], corpus_root)
            if not resolved:
                errors += 1
                if errors <= 3:
                    print(f"  WARN: could not find {row['email_path']}")
                continue

            result = score_email(resolved)
            result['label']  = label_val
            result['source'] = row.get('source', '')
            results.append(result)

            if (i+1) % 10 == 0 or i == 0:
                done   = [r for r in results if r['label']==label_val
                          and r['confidence'] is not None]
                flagged = [r for r in done if r['confidence'] >= args.confidence_threshold]
                print(f"  {i+1}/{len(pop_df)}  "
                      f"flagged={len(flagged)}/{len(done)}  errors={errors}")

            if args.delay_seconds > 0:
                time.sleep(args.delay_seconds)

    score_population(zero_ph,  'zero-feature phishing',   1)
    score_population(zero_leg, 'zero-feature legitimate', 0)

    _save_and_report(results, 'evaluate')

# ── Production mode ────────────────────────────────────────────────────────────
def run_production():
    """Score emails that scored below QRN threshold from structural model."""
    if not args.feature_matrix:
        print("ERROR: --feature_matrix required for production mode")
        sys.exit(1)

    if args.feature_matrix.endswith('.csv'):
        df = pd.read_csv(args.feature_matrix)
    else:
        df = pd.read_parquet(args.feature_matrix)

    # If model_scores provided, filter to emails below QRN threshold
    if args.model_scores:
        scores = pd.read_parquet(args.model_scores)
        df = df.merge(scores[['email_path','structural_score']],
                      on='email_path', how='left')
        target = df[df['structural_score'] < args.qrn_threshold].copy()
        print(f"Emails below QRN threshold ({args.qrn_threshold}): {len(target):,}")
    else:
        # Fall back to zero-feature emails
        feat_cols = [c for c in df.columns if c not in ['email_path','label','source']]
        target = df[(df[feat_cols]==0).all(axis=1)].copy()
        print(f"No model_scores provided — scoring zero-feature emails: {len(target):,}")

    if args.max_emails:
        target = target.iloc[:args.max_emails]

    results = []
    for i, (_, row) in enumerate(target.iterrows()):
        resolved = resolve_path(row['email_path'], args.corpus_root)
        if not resolved:
            continue
        result = score_email(resolved)
        result['label']  = int(row.get('label', -1))
        result['source'] = row.get('source', '')
        if 'structural_score' in row:
            result['structural_score'] = float(row['structural_score'])
        results.append(result)

        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(target)}")
        if args.delay_seconds > 0:
            time.sleep(args.delay_seconds)

    _save_and_report(results, 'production')

# ── Single email mode ──────────────────────────────────────────────────────────
def run_single():
    if not args.eml_file:
        print("ERROR: --eml_file required for single mode")
        sys.exit(1)

    print(f"Scoring: {args.eml_file}")
    result = score_email(args.eml_file)

    print("\n" + "="*60)
    print("  LLM SEMANTIC LAYER RESULT")
    print("="*60)
    print(f"  File:       {args.eml_file}")
    print(f"  Subject:    {result.get('subject','')}")
    print(f"  Sender:     {result.get('sender_addr','')}")
    print(f"  Confidence: {result.get('confidence', 'n/a')}")
    print(f"  Verdict:    {result.get('verdict','')}")
    print(f"  Decision:   {'PHISHING' if (result.get('confidence') or 0) >= args.confidence_threshold else 'PASS'}")
    print(f"\n  Signals present ({result.get('n_signals',0)}):")
    for sig in result.get('signals_present', []):
        detail = result.get('signal_detail', {}).get(sig, {})
        evidence = detail.get('evidence', '') if detail else ''
        print(f"    [{sig}]  {evidence[:100] if evidence else ''}")

    if result.get('api_error'):
        print(f"\n  ERROR: {result['api_error']}")

    out_path = OUT / 'single_result.json'
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n  Saved: {out_path}")

# ── Save results and print report ─────────────────────────────────────────────
def _save_and_report(results: list, mode: str):
    if not results:
        print("No results to report.")
        return

    # Save full results
    out_json = OUT / f'{mode}_results.json'
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)

    # Build dataframe for analysis
    rows = []
    for r in results:
        rows.append({
            'email_path':      r.get('eml_path',''),
            'label':           r.get('label', -1),
            'source':          r.get('source',''),
            'confidence':      r.get('confidence'),
            'n_signals':       r.get('n_signals', 0),
            'signals_present': '|'.join(r.get('signals_present', [])),
            'verdict':         r.get('verdict',''),
            'llm_decision':    1 if (r.get('confidence') or 0) >= args.confidence_threshold else 0,
            'api_error':       r.get('api_error'),
        })
    df_r = pd.DataFrame(rows)
    df_r.to_csv(OUT / f'{mode}_scores.csv', index=False)

    # Separate valid results
    valid = df_r[df_r['confidence'].notna()]
    if len(valid) == 0:
        print("No valid LLM responses to evaluate.")
        return

    print("\n" + "="*70)
    print("  LLM SEMANTIC LAYER — RESULTS SUMMARY")
    print("="*70)
    print(f"  Confidence threshold: {args.confidence_threshold}")
    print(f"  Total scored: {len(valid):,}  Errors: {df_r['api_error'].notna().sum()}")

    for lbl, lbl_name in [(1, 'phishing'), (0, 'legitimate')]:
        sub = valid[valid['label']==lbl]
        if len(sub) == 0: continue
        flagged = (sub['llm_decision']==1).sum()
        passed  = (sub['llm_decision']==0).sum()
        avg_conf = sub['confidence'].mean()
        avg_sigs = sub['n_signals'].mean()

        if lbl == 1:
            print(f"\n  Phishing ({len(sub):,} zero-feature emails):")
            print(f"    Caught (LLM flagged):  {flagged:,} / {len(sub):,} = "
                  f"{flagged/len(sub)*100:.1f}%  ← recall on zero-feature phishing")
            print(f"    Missed:                {passed:,} / {len(sub):,} = "
                  f"{passed/len(sub)*100:.1f}%")
        else:
            print(f"\n  Legitimate ({len(sub):,} zero-feature emails):")
            print(f"    Incorrectly flagged:   {flagged:,} / {len(sub):,} = "
                  f"{flagged/len(sub)*100:.1f}%  ← FP rate on zero-feature legit")
            print(f"    Correctly passed:      {passed:,} / {len(sub):,} = "
                  f"{passed/len(sub)*100:.1f}%")

        print(f"    Mean confidence:       {avg_conf:.3f}")
        print(f"    Mean signals/email:    {avg_sigs:.1f}")

    # Signal frequency analysis
    print("\n  Signal frequency across ALL scored emails:")
    all_signals = [
        'URGENCY_ACTION','AUTHORITY_CLAIM','UNUSUAL_REQUEST','SECRECY_REQUEST',
        'IMPLAUSIBLE_PRETEXT','ISOLATION','REWARD_OR_THREAT','TOO_GOOD_TO_BE_TRUE',
        'OFFICIAL_NO_IDENTITY','CONTEXTLESS_FAMILIARITY','NORMALISED_ABNORMAL'
    ]
    ph_valid  = valid[valid['label']==1]
    leg_valid = valid[valid['label']==0]
    print(f"  {'Signal':<28}  {'Phishing':>10}  {'Legitimate':>11}  {'Ratio':>6}")
    print(f"  {'─'*60}")
    for sig in all_signals:
        ph_rate  = ph_valid['signals_present'].str.contains(sig).mean() if len(ph_valid) else 0
        leg_rate = leg_valid['signals_present'].str.contains(sig).mean() if len(leg_valid) else 0
        ratio    = ph_rate / max(leg_rate, 0.001)
        print(f"  {sig:<28}  {ph_rate*100:>9.1f}%  {leg_rate*100:>10.1f}%  {ratio:>6.1f}x")

    # Combined system estimate
    if 1 in valid['label'].values and 0 in valid['label'].values:
        ph_total = len(ph_valid)
        ph_caught_llm = (ph_valid['llm_decision']==1).sum() if ph_total else 0
        leg_total = len(leg_valid)
        leg_fp_llm = (leg_valid['llm_decision']==1).sum() if leg_total else 0

        print(f"\n  Combined system impact (structural model + LLM):")
        print(f"    Structural model alone:  catches 86.9% of phishing at QRN threshold")
        print(f"    LLM adds (zero-feature): catches {ph_caught_llm/ph_total*100:.1f}% of the "
              f"zero-feature gap ({ph_total} emails = 6.8% of all phishing)")
        if ph_total > 0:
            llm_contribution = ph_caught_llm / len(df_r[df_r['label']==1]) * 100 if \
                               len(df_r[df_r['label']==1]) > 0 else \
                               ph_caught_llm / ph_total * 6.8
        print(f"    FP rate on zero-feature legit: {leg_fp_llm/leg_total*100:.1f}% "
              f"({leg_fp_llm:,} emails flagged)")

    print(f"\n  Full results: {out_json}")
    print(f"  Scores CSV:  {OUT}/{mode}_scores.csv")
    print("="*70)

# ── Main ───────────────────────────────────────────────────────────────────────
if args.mode == 'evaluate':
    run_evaluate()
elif args.mode == 'production':
    run_production()
elif args.mode == 'single':
    run_single()
