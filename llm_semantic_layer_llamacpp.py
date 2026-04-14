"""
LLM Semantic Layer — Social Engineering Detection (llama.cpp / Metal)
=====================================================================
Fastest local inference version using llama.cpp with Apple Metal GPU.
Uses GGUF quantized models — no transformers library needed for inference.

Expected speed on M4 Mac:  ~1-3s per email  (vs ~20s for transformers/MPS)
Full evaluation (893 emails): ~15-45 minutes

Detects phishing emails that structural/semantic ML features cannot catch:
plain-text social engineering with no brand impersonation, no URL deception,
and no obfuscation (the "zero-feature" phishing gap).

The LLM analyses email text for 11 social manipulation signals:
  1.  URGENCY_ACTION         — time pressure to act without thinking
  2.  AUTHORITY_CLAIM        — impersonates CEO, IT, bank, government
  3.  UNUSUAL_REQUEST        — gift cards, wire transfer, credentials
  4.  SECRECY_REQUEST        — asks recipient not to tell anyone
  5.  IMPLAUSIBLE_PRETEXT    — scenario too convenient or elaborate
  6.  ISOLATION              — bypasses normal channels or contacts
  7.  REWARD_OR_THREAT       — implausible reward or negative consequence
  8.  TOO_GOOD_TO_BE_TRUE    — lottery, inheritance, windfall, easy money
  9.  OFFICIAL_NO_IDENTITY   — official framing without named organisation
  10. CONTEXTLESS_FAMILIARITY — assumes prior contact that does not exist
  11. NORMALISED_ABNORMAL    — sensitive request made to sound routine

Usage:
    # Setup check (verify llama-cpp-python installed and model present):
    python3 llm_semantic_layer_llamacpp.py --mode setup_check

    # Single email test:
    python3 llm_semantic_layer_llamacpp.py \\
        --eml_file    ./corpus/nazario/phishing/20051114-259.eml \\
        --model_path  ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf \\
        --output_dir  ./pipeline_output/llm_layer_llamacpp \\
        --mode        single

    # Evaluate on zero-feature corpus populations:
    python3 llm_semantic_layer_llamacpp.py \\
        --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \\
        --corpus_root    ./corpus \\
        --model_path     ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf \\
        --output_dir     ./pipeline_output/llm_layer_llamacpp \\
        --mode           evaluate

# =============================================================================
#  SETUP GUIDE
# =============================================================================
#
#  STEP 1 — Install llama-cpp-python with Metal support
#  -----------------------------------------------------
#  CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
#
#  This compiles llama.cpp from source with Apple Metal GPU support.
#  Requires: Xcode Command Line Tools
#    xcode-select --install
#  Takes ~3-5 minutes to compile.
#
#
#  STEP 2 — Create models directory and download GGUF model
#  ---------------------------------------------------------
#  mkdir -p ./models
#
#  Download Qwen2.5-1.5B-Instruct Q4_K_M (~1.0 GB):
#
#  Option A — using huggingface_hub Python (recommended):
#    python3 << 'EOF'
#    from huggingface_hub import hf_hub_download
#    hf_hub_download(
#        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
#        filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
#        local_dir="./models",
#        token="hf_xxxxxxxx",   # optional but faster
#    )
#    print("Done")
#    EOF
#
#  Option B — direct curl download:
#    curl -L -o ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
#      "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
#
#
#  STEP 3 — Verify setup
#  ---------------------
#  python3 llm_semantic_layer_llamacpp.py --mode setup_check
#
#
#  STEP 4 — Test on a single email
#  --------------------------------
#  python3 llm_semantic_layer_llamacpp.py \\
#      --eml_file   ./corpus/nazario/phishing/20051114-259.eml \\
#      --model_path ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf \\
#      --output_dir ./pipeline_output/llm_layer_llamacpp \\
#      --mode       single
#
#  Expected output:
#    Model loaded in ~3s
#    Inference: ~1-3s
#    Decision: PHISHING
#
#
#  STEP 5 — Full evaluation
#  ------------------------
#  python3 llm_semantic_layer_llamacpp.py \\
#      --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \\
#      --corpus_root    ./corpus \\
#      --model_path     ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf \\
#      --output_dir     ./pipeline_output/llm_layer_llamacpp \\
#      --mode           evaluate
#
#  Estimated time: 893 emails × ~2s = ~30 minutes
# 
#  Run on 100 emails
#  python3 llm_semantic_layer_llamacpp.py \
#    --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \
#    --corpus_root    ./corpus \
#    --model_path     ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
#    --output_dir     ./pipeline_output/llm_layer_no_unusual \
#    --mode           evaluate \
#    --max_emails     100
#
# =============================================================================
"""

import argparse, email, json, re, sys, time, warnings
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# ── Arguments ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--feature_matrix',  default=None)
parser.add_argument('--model_scores',    default=None)
parser.add_argument('--corpus_root',     default='./corpus')
parser.add_argument('--eml_file',        default=None)
parser.add_argument('--model_path',      default='./models/qwen2.5-1.5b-instruct-q4_k_m.gguf',
                    help='Path to GGUF model file')
parser.add_argument('--output_dir',      default='./pipeline_output/llm_layer_llamacpp')
parser.add_argument('--mode',            default='evaluate',
                    choices=['evaluate', 'production', 'single', 'setup_check'])
parser.add_argument('--qrn_threshold',   type=float, default=0.50)
parser.add_argument('--max_emails',      type=int,   default=None)
parser.add_argument('--max_body_chars',  type=int,   default=2000)
parser.add_argument('--confidence_threshold', type=float, default=0.65)
parser.add_argument('--n_gpu_layers',    type=int,   default=-1,
                    help='-1 = all layers on Metal GPU (default). 0 = CPU only.')
parser.add_argument('--n_ctx',           type=int,   default=4096,
                    help='Context window size. 4096 is sufficient for email analysis.')
parser.add_argument('--setup_check',     action='store_true')
args = parser.parse_args()

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)

# ── Setup check ────────────────────────────────────────────────────────────────
def run_setup_check():
    print("\n" + "="*60)
    print("  LLAMA.CPP SETUP CHECK")
    print("="*60)

    # Check llama-cpp-python
    try:
        import llama_cpp
        print(f"  llama-cpp-python: ✓  ({llama_cpp.__version__})")
    except ImportError:
        print("  llama-cpp-python: ✗  NOT INSTALLED")
        print()
        print("  Install with Metal support:")
        print("    CMAKE_ARGS=\"-DGGML_METAL=on\" pip install llama-cpp-python \\")
        print("      --force-reinstall --no-cache-dir")
        print()

    # Check model file
    model_path = Path(args.model_path)
    if model_path.exists():
        size_gb = model_path.stat().st_size / 1e9
        print(f"  Model file:       ✓  {model_path} ({size_gb:.1f} GB)")
    else:
        print(f"  Model file:       ✗  NOT FOUND: {model_path}")
        print()
        print("  Download with:")
        print("    python3 -c \"")
        print("    from huggingface_hub import hf_hub_download")
        print("    hf_hub_download(")
        print("        repo_id='Qwen/Qwen2.5-1.5B-Instruct-GGUF',")
        print("        filename='qwen2.5-1.5b-instruct-q4_k_m.gguf',")
        print("        local_dir='./models',")
        print("    )\"")
        print()

    # Check Metal
    import platform
    is_apple_silicon = platform.processor() == 'arm' or 'arm' in platform.machine().lower()
    print(f"  Apple Silicon:    {'✓' if is_apple_silicon else '✗ (Metal not available)'}")
    print(f"  n_gpu_layers:     {args.n_gpu_layers} "
          f"({'all layers on GPU' if args.n_gpu_layers == -1 else 'CPU only' if args.n_gpu_layers == 0 else f'{args.n_gpu_layers} layers on GPU'})")

    print("="*60 + "\n")

if args.mode == 'setup_check' or args.setup_check:
    run_setup_check()
    sys.exit(0)

# ── Model loading ──────────────────────────────────────────────────────────────
_llm = None

def get_llm():
    global _llm
    if _llm is not None:
        return _llm

    try:
        from llama_cpp import Llama
    except ImportError:
        print("ERROR: llama-cpp-python not installed.")
        print("Run: CMAKE_ARGS=\"-DGGML_METAL=on\" pip install llama-cpp-python --force-reinstall --no-cache-dir")
        sys.exit(1)

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"ERROR: Model file not found: {model_path}")
        print("Run setup_check for download instructions:")
        print("  python3 llm_semantic_layer_llamacpp.py --mode setup_check")
        sys.exit(1)

    model_short = model_path.stem
    print(f"Loading {model_short}...")
    t0 = time.time()

    _llm = Llama(
        model_path=str(model_path),
        n_gpu_layers=args.n_gpu_layers,   # -1 = all layers on Metal
        n_ctx=args.n_ctx,                 # context window
        verbose=False,                    # suppress llama.cpp output
    )

    print(f"Model loaded in {time.time()-t0:.1f}s")
    return _llm

# ── Prompts (identical to transformers version) ────────────────────────────────
SYSTEM_PROMPT = """You are an expert email security analyst. Analyse emails for social engineering and manipulation tactics.

You are looking ONLY for psychological manipulation in the email text. Technical deception (URLs, attachments) is handled separately. Focus on whether the text manipulates the recipient's behaviour.

IMPORTANT: Analyse the EMAIL BODY TEXT ONLY for signals. The metadata section (subject, sender, authentication status) is provided as context but must NOT be used as evidence for any signal. Authentication status in particular is NOT evidence of OFFICIAL_NO_IDENTITY — that signal requires official-sounding language in the body text itself.

Check for these 11 signals. For each, decide PRESENT or ABSENT based on the email body:

1. URGENCY_ACTION: Artificial time pressure — "act within 24 hours", "account will be suspended"
2. AUTHORITY_CLAIM: Invokes authority — CEO, IT, bank, government, legal. May be implicit in tone.
3. SECRECY_REQUEST: Asks recipient to keep it confidential or bypass normal approval
4. IMPLAUSIBLE_PRETEXT: The reason given is too convenient or elaborate to be real
5. ISOLATION: Directs to unusual contact methods or bypasses normal channels
6. REWARD_OR_THREAT: Implausible reward OR threatens account closure, legal action, job loss
7. TOO_GOOD_TO_BE_TRUE: Lottery, inheritance, windfall, guaranteed returns, easy money
8. OFFICIAL_NO_IDENTITY: The EMAIL BODY uses official notification language (account alerts, security notices, policy updates, system notifications) but does not name a specific organisation. The signal is in the BODY TEXT, not in authentication headers.
9. CONTEXTLESS_FAMILIARITY: Claims prior contact that is not established — "as we discussed"
10. NORMALISED_ABNORMAL: Makes a sensitive or high-risk request sound routine and procedural

Respond with ONLY valid JSON. No other text before or after. Use exactly this format:
{
  "signals": {
    "URGENCY_ACTION":          {"present": true, "evidence": "quote or null"},
    "AUTHORITY_CLAIM":         {"present": false, "evidence": null},
    "SECRECY_REQUEST":         {"present": false, "evidence": null},
    "IMPLAUSIBLE_PRETEXT":     {"present": false, "evidence": null},
    "ISOLATION":               {"present": false, "evidence": null},
    "REWARD_OR_THREAT":        {"present": true, "evidence": "quote or null"},
    "TOO_GOOD_TO_BE_TRUE":     {"present": false, "evidence": null},
    "OFFICIAL_NO_IDENTITY":    {"present": true, "evidence": "quote or null"},
    "CONTEXTLESS_FAMILIARITY": {"present": false, "evidence": null},
    "NORMALISED_ABNORMAL":     {"present": false, "evidence": null}
  },
  "signals_present": ["URGENCY_ACTION", "REWARD_OR_THREAT", "OFFICIAL_NO_IDENTITY"],
  "confidence": 0.92,
  "verdict": "One sentence explanation"
}"""

FALLBACK_SYSTEM_PROMPT = """You are an email security analyst. Is this email a phishing or social engineering attempt?

Respond with ONLY valid JSON in this exact format, nothing else:
{"confidence": 0.0, "verdict": "one sentence", "signals_present": []}

confidence must be between 0.0 (definitely legitimate) and 1.0 (definitely phishing)."""

ALL_SIGNALS = [
    'URGENCY_ACTION', 'AUTHORITY_CLAIM', 'SECRECY_REQUEST',
    'IMPLAUSIBLE_PRETEXT', 'ISOLATION', 'REWARD_OR_THREAT', 'TOO_GOOD_TO_BE_TRUE',
    'OFFICIAL_NO_IDENTITY', 'CONTEXTLESS_FAMILIARITY', 'NORMALISED_ABNORMAL',
]

def build_user_prompt(content: dict) -> str:
    parts = []
    parts.append("=== EMAIL METADATA (context only — do NOT use as signal evidence) ===")
    if content.get('subject'):
        parts.append(f"Subject: {content['subject']}")
    if content.get('display_name'):
        parts.append(f"Sender display name: {content['display_name']}")
    if content.get('sender_addr'):
        parts.append(f"Sender address: {content['sender_addr']}")
    parts.append(f"Authentication status (for context only, NOT signal evidence): "
                 f"{content.get('auth_note', 'unknown')}")
    parts.append("")
    parts.append("=== EMAIL BODY (analyse this text for manipulation signals) ===")
    parts.append(content.get('body', '[empty body]') or '[empty body]')
    return '\n'.join(parts)

# ── Inference ──────────────────────────────────────────────────────────────────
def _parse_json_response(text: str) -> Optional[dict]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    cleaned = re.sub(r'^```(?:json)?\s*', '', text)
    cleaned = re.sub(r'\s*```\s*$', '', cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = text.find('{')
    end   = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1])
        except json.JSONDecodeError:
            pass
    return None

def _fallback_extract(text: str) -> dict:
    signals_found = [s for s in ALL_SIGNALS if s in text.upper()]
    conf_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
    confidence = float(conf_match.group(1)) if conf_match else (
        0.75 if len(signals_found) >= 3 else
        0.50 if len(signals_found) >= 1 else 0.20)
    verdict_match = re.search(r'"verdict"\s*:\s*"([^"]+)"', text)
    verdict = verdict_match.group(1) if verdict_match else (
        f"Fallback: {len(signals_found)} signals detected" if signals_found
        else "Fallback: no clear signals detected")
    return {
        'signals':         {s: {'present': s in signals_found, 'evidence': None}
                            for s in ALL_SIGNALS},
        'signals_present': signals_found,
        'confidence':      confidence,
        'verdict':         verdict,
        'parse_fallback':  True,
    }

def call_llm(user_content: str) -> dict:
    """
    Run llama.cpp inference with retry and fallback.
    Attempt 1: full 11-signal structured prompt
    Attempt 2: simplified binary prompt
    Attempt 3: regex fallback from raw text
    """
    llm = get_llm()

    messages_full = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user',   'content': user_content},
    ]

    # Attempt 1: full structured prompt
    try:
        response = llm.create_chat_completion(
            messages=messages_full,
            max_tokens=400,
            temperature=0.0,    # deterministic
            stop=None,
        )
        raw = response['choices'][0]['message']['content']
        result = _parse_json_response(raw)
        if result and 'confidence' in result:
            result['api_error']      = None
            result['parse_fallback'] = False
            result['raw_response']   = raw
            if 'signals' in result and not result.get('signals_present'):
                result['signals_present'] = [
                    s for s, v in result['signals'].items()
                    if isinstance(v, dict) and v.get('present')
                ]
            return result
    except Exception as e:
        raw = ''

    # Attempt 2: simplified fallback prompt
    messages_simple = [
        {'role': 'system', 'content': FALLBACK_SYSTEM_PROMPT},
        {'role': 'user',   'content': user_content},
    ]
    try:
        response2 = llm.create_chat_completion(
            messages=messages_simple,
            max_tokens=150,
            temperature=0.0,
        )
        raw2 = response2['choices'][0]['message']['content']
        result = _parse_json_response(raw2)
        if result and 'confidence' in result:
            result['api_error']      = None
            result['parse_fallback'] = True
            result.setdefault('signals', {})
            result.setdefault('signals_present', [])
            return result
    except Exception as e2:
        pass

    # Attempt 3: regex fallback
    try:
        return {**_fallback_extract(raw), 'api_error': None}
    except Exception as e3:
        return {'api_error': f'All attempts failed: {e3}',
                'confidence': None, 'signals_present': [], 'signals': {}}

# ── Email extraction (identical to transformers version) ───────────────────────
def extract_email_content(eml_path: str) -> dict:
    try:
        with open(eml_path, 'rb') as f:
            msg = email.message_from_binary_file(f)
    except Exception as e:
        return {'error': str(e)}

    subject  = str(msg.get('Subject', '') or '').strip()
    from_raw = str(msg.get('From',    '') or '').strip()
    date_raw = str(msg.get('Date',    '') or '').strip()

    display_name, sender_addr = '', ''
    m = re.match(r'^"?([^"<]*)"?\s*<?([^>]*)>?$', from_raw)
    if m:
        display_name = m.group(1).strip().strip('"')
        sender_addr  = m.group(2).strip()
    else:
        sender_addr = from_raw

    auth_header = str(msg.get('Authentication-Results', '') or '')
    dkim_pass   = 'dkim=pass' in auth_header.lower()
    spf_pass    = 'spf=pass'  in auth_header.lower()
    auth_note   = ('DKIM and SPF passed' if dkim_pass and spf_pass
                   else 'DKIM passed' if dkim_pass
                   else 'SPF passed'  if spf_pass
                   else 'No authentication passed')

    CHARSETS = ['utf-8', 'iso-8859-1', 'latin-1', 'windows-1252', 'ascii']

    def decode_payload(part):
        payload = part.get_payload(decode=True)
        if not payload:
            raw = part.get_payload(decode=False)
            return raw if isinstance(raw, str) and raw.strip() else ''
        charset = part.get_content_charset()
        for cs in ([charset] if charset else []) + CHARSETS:
            try:
                return payload.decode(cs, errors='strict')
            except (UnicodeDecodeError, LookupError):
                continue
        return payload.decode('utf-8', errors='ignore')

    def strip_html(html):
        text = re.sub(r'<style[^>]*>.*?</style>', ' ', html,
                      flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<script[^>]*>.*?</script>', ' ', text,
                      flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<[^>]+>', ' ', text)
        for ent, rep in [('&nbsp;',' '),('&amp;','&'),('&lt;','<'),
                         ('&gt;','>'),('&#39;',"'"),('&quot;','"')]:
            text = text.replace(ent, rep)
        text = re.sub(r'&#\d+;', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    body = ''
    html_fallback = ''
    try:
        if msg.is_multipart():
            for part in msg.walk():
                ct   = part.get_content_type()
                disp = str(part.get('Content-Disposition', ''))
                if 'attachment' in disp:
                    continue
                if ct == 'text/plain':
                    decoded = decode_payload(part)
                    if decoded.strip():
                        body = decoded
                        break
                elif ct == 'text/html' and not html_fallback:
                    decoded = decode_payload(part)
                    if decoded.strip():
                        html_fallback = strip_html(decoded)
        else:
            ct      = msg.get_content_type()
            decoded = decode_payload(msg)
            if ct == 'text/html':
                html_fallback = strip_html(decoded)
            else:
                body = decoded
        if not body.strip() and html_fallback.strip():
            body = html_fallback
    except Exception:
        body = ''

    body = re.sub(r'\s+', ' ', body).strip()
    if len(body) > args.max_body_chars:
        body = body[:args.max_body_chars] + '... [truncated]'

    body_is_empty = not body.strip()
    if body_is_empty and subject:
        body = f'[No body — subject line only: {subject}]'

    return {
        'subject':       subject,
        'display_name':  display_name,
        'sender_addr':   sender_addr,
        'sender_domain': sender_addr.split('@')[-1].lower() if '@' in sender_addr else '',
        'auth_note':     auth_note,
        'date':          date_raw,
        'body':          body,
        'body_is_empty': body_is_empty,
        'error':         None,
    }

def score_email(eml_path: str) -> dict:
    content = extract_email_content(eml_path)
    if content.get('error'):
        return {'eml_path': eml_path, 'extraction_error': content['error'],
                'subject': '', 'sender_addr': '',
                'confidence': None, 'signals_present': [], 'verdict': None}

    user_prompt = build_user_prompt(content)
    t0          = time.time()
    llm_result  = call_llm(user_prompt)
    elapsed     = time.time() - t0

    if llm_result.get('api_error'):
        return {'eml_path': eml_path, 'api_error': llm_result['api_error'],
                'subject': content['subject'], 'sender_addr': content['sender_addr'],
                'confidence': None, 'signals_present': [], 'verdict': None}

    return {
        'eml_path':          eml_path,
        'subject':           content['subject'],
        'sender_addr':       content['sender_addr'],
        'confidence':        llm_result.get('confidence', 0.0),
        'verdict':           llm_result.get('verdict', ''),
        'signals_present':   llm_result.get('signals_present', []),
        'n_signals':         len(llm_result.get('signals_present', [])),
        'signal_detail':     llm_result.get('signals', {}),
        'parse_fallback':    llm_result.get('parse_fallback', False),
        'inference_seconds': round(elapsed, 2),
        'api_error':         None,
    }

def resolve_path(email_path: str, corpus_root: str) -> Optional[str]:
    p = Path(email_path)
    if p.exists(): return str(p)
    parts = p.parts
    for i, part in enumerate(parts):
        if part == 'corpus' and i + 1 < len(parts):
            candidate = Path(corpus_root) / Path(*parts[i+1:])
            if candidate.exists(): return str(candidate)
    candidate = Path(corpus_root) / p.name
    if candidate.exists(): return str(candidate)
    return None

# ── Single mode ────────────────────────────────────────────────────────────────
def run_single():
    if not args.eml_file:
        print("ERROR: --eml_file required"); sys.exit(1)
    print(f"\nScoring: {args.eml_file}")
    get_llm()
    result = score_email(args.eml_file)
    model_short = Path(args.model_path).stem

    print("\n" + "="*62)
    print(f"  LLM SEMANTIC LAYER RESULT  ({model_short})")
    print("="*62)
    print(f"  File:       {args.eml_file}")
    print(f"  Subject:    {result.get('subject','')}")
    print(f"  Sender:     {result.get('sender_addr','')}")
    print(f"  Confidence: {result.get('confidence','n/a')}")
    print(f"  Verdict:    {result.get('verdict','')}")
    decision = ('PHISHING' if (result.get('confidence') or 0) >= args.confidence_threshold
                else 'PASS')
    print(f"  Decision:   {decision}  (threshold={args.confidence_threshold})")
    print(f"  Inference:  {result.get('inference_seconds','?')}s")
    if result.get('parse_fallback'):
        print(f"  NOTE:       JSON parse fallback used")
    print(f"\n  Signals present ({result.get('n_signals',0)}):")
    for sig in result.get('signals_present', []):
        detail   = result.get('signal_detail', {}).get(sig, {})
        evidence = (detail.get('evidence') or '') if detail else ''
        print(f"    [{sig}]")
        if evidence:
            print(f"      Evidence: {str(evidence)[:120]}")
    if not result.get('signals_present'):
        print("    (none detected)")
    if result.get('api_error'):
        print(f"\n  ERROR: {result['api_error']}")

    out_path = OUT / 'single_result.json'
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n  Result saved: {out_path}")

# ── Evaluate mode ──────────────────────────────────────────────────────────────
def run_evaluate():
    if not args.feature_matrix:
        print("ERROR: --feature_matrix required"); sys.exit(1)

    if args.feature_matrix.endswith('.csv'):
        df = pd.read_csv(args.feature_matrix)
    else:
        df = pd.read_parquet(args.feature_matrix)

    feat_cols = [c for c in df.columns if c not in ['email_path','label','source']]
    zero_ph   = df[(df['label']==1) & (df[feat_cols]==0).all(axis=1)].copy()
    zero_leg  = df[(df['label']==0) & (df[feat_cols]==0).all(axis=1)].copy()

    print(f"\nTarget populations:")
    print(f"  Zero-feature phishing:   {len(zero_ph):,}")
    print(f"  Zero-feature legitimate: {len(zero_leg):,}")

    if args.max_emails:
        # Phishing: take all up to max (only 893 total, take them all)
        zero_ph = zero_ph.iloc[:args.max_emails]
        # Legitimate: stratified sample by source to avoid bias
        # (first N rows would be all SpamAssassin)
        n_leg      = min(args.max_emails, len(zero_leg))
        total_zleg = len(zero_leg)
        sampled_parts = []
        for src, grp in zero_leg.groupby('source'):
            n_src = min(len(grp), max(1, int(n_leg * len(grp) / total_zleg)))
            sampled_parts.append(grp.sample(n_src, random_state=42))
        zero_leg = (pd.concat(sampled_parts)
                      .sample(frac=1, random_state=42)
                      .reset_index(drop=True)
                      .iloc[:n_leg])
        src_counts = zero_leg['source'].value_counts().to_dict()
        print(f"  Phishing limited to {len(zero_ph):,}")
        print(f"  Legitimate sampled: {len(zero_leg):,} "
              f"(stratified by source: {src_counts})")

    get_llm()
    results, errors = [], 0

    def score_population(pop_df, label_name, label_val):
        nonlocal errors
        print(f"\nScoring {label_name} ({len(pop_df):,} emails)...")
        times = []
        for i, (_, row) in enumerate(pop_df.iterrows()):
            resolved = resolve_path(row['email_path'], args.corpus_root)
            if not resolved:
                errors += 1
                continue
            result = score_email(resolved)
            result['label']  = label_val
            result['source'] = row.get('source', '')
            results.append(result)
            if result.get('inference_seconds'):
                times.append(result['inference_seconds'])
            if (i+1) % 10 == 0 or i == 0:
                done    = [r for r in results if r['label']==label_val
                           and r['confidence'] is not None]
                flagged = [r for r in done
                           if (r['confidence'] or 0) >= args.confidence_threshold]
                avg_t   = f"{np.mean(times):.1f}s/email" if times else ""
                eta_min = f"  ETA ~{int(len(pop_df)*np.mean(times)/60)}min" if times else ""
                print(f"  {i+1:>4}/{len(pop_df)}  "
                      f"flagged={len(flagged)}/{len(done)}  "
                      f"errors={errors}  {avg_t}{eta_min}")

    score_population(zero_ph,  'zero-feature phishing',   1)
    score_population(zero_leg, 'zero-feature legitimate', 0)
    _save_and_report(results, 'evaluate')

# ── Production mode ────────────────────────────────────────────────────────────
def run_production():
    if not args.feature_matrix:
        print("ERROR: --feature_matrix required"); sys.exit(1)

    if args.feature_matrix.endswith('.csv'):
        df = pd.read_csv(args.feature_matrix)
    else:
        df = pd.read_parquet(args.feature_matrix)

    if args.model_scores:
        scores = pd.read_parquet(args.model_scores)
        df = df.merge(scores[['email_path','structural_score']], on='email_path', how='left')
        target = df[df['structural_score'] < args.qrn_threshold].copy()
    else:
        feat_cols = [c for c in df.columns if c not in ['email_path','label','source']]
        target = df[(df[feat_cols]==0).all(axis=1)].copy()

    if args.max_emails:
        target = target.iloc[:args.max_emails]

    get_llm()
    results = []
    for i, (_, row) in enumerate(target.iterrows()):
        resolved = resolve_path(row['email_path'], args.corpus_root)
        if not resolved: continue
        result = score_email(resolved)
        result['label']  = int(row.get('label', -1))
        result['source'] = row.get('source', '')
        results.append(result)
        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(target)}")
    _save_and_report(results, 'production')

# ── Save and report ────────────────────────────────────────────────────────────
def _save_and_report(results: list, mode: str):
    if not results:
        print("No results."); return

    model_short = Path(args.model_path).stem
    out_json = OUT / f'{mode}_results.json'
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)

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
            'parse_fallback':  r.get('parse_fallback', False),
            'inference_s':     r.get('inference_seconds'),
            'api_error':       r.get('api_error'),
        })
    df_r = pd.DataFrame(rows)
    df_r.to_csv(OUT / f'{mode}_scores.csv', index=False)

    valid = df_r[df_r['confidence'].notna()]
    if len(valid) == 0:
        print("No valid results."); return

    print("\n" + "="*70)
    print(f"  LLM SEMANTIC LAYER — RESULTS SUMMARY  ({model_short})")
    print("="*70)
    print(f"  Threshold:   {args.confidence_threshold}")
    print(f"  Scored:      {len(valid):,}  Errors: {df_r['api_error'].notna().sum()}")
    print(f"  Fallback:    {valid['parse_fallback'].mean()*100:.1f}% of responses used fallback parser")
    if valid['inference_s'].notna().any():
        avg_t   = valid['inference_s'].mean()
        total_m = valid['inference_s'].sum() / 60
        print(f"  Speed:       {avg_t:.1f}s/email  (total {total_m:.1f} min)")

    for lbl, lbl_name in [(1,'phishing'), (0,'legitimate')]:
        sub = valid[valid['label']==lbl]
        if len(sub) == 0: continue
        flagged = (sub['llm_decision']==1).sum()
        print(f"\n  {lbl_name.capitalize()} ({len(sub):,} zero-feature emails):")
        if lbl == 1:
            print(f"    Caught (LLM flagged):  "
                  f"{flagged:,} / {len(sub):,} = {flagged/len(sub)*100:.1f}%"
                  f"  ← recall on zero-feature phishing")
            print(f"    Missed:                "
                  f"{len(sub)-flagged:,} / {len(sub):,} = {(len(sub)-flagged)/len(sub)*100:.1f}%")
        else:
            print(f"    Incorrectly flagged:   "
                  f"{flagged:,} / {len(sub):,} = {flagged/len(sub)*100:.1f}%"
                  f"  ← FP rate on zero-feature legit")
            print(f"    Correctly passed:      "
                  f"{len(sub)-flagged:,} / {len(sub):,} = {(len(sub)-flagged)/len(sub)*100:.1f}%")
        print(f"    Mean confidence:       {sub['confidence'].mean():.3f}")
        print(f"    Mean signals/email:    {sub['n_signals'].mean():.1f}")

    print("\n  Signal frequency:")
    ph_v  = valid[valid['label']==1]
    leg_v = valid[valid['label']==0]
    print(f"  {'Signal':<28}  {'Phishing':>10}  {'Legitimate':>11}  {'Ratio':>6}")
    print(f"  {'─'*58}")
    for sig in ALL_SIGNALS:
        pr = ph_v['signals_present'].str.contains(sig).mean() if len(ph_v) else 0
        lr = leg_v['signals_present'].str.contains(sig).mean() if len(leg_v) else 0
        r  = pr / max(lr, 0.001)
        print(f"  {sig:<28}  {pr*100:>9.1f}%  {lr*100:>10.1f}%  {r:>6.1f}x")

    print(f"\n  Full results: {out_json}")
    print(f"  Scores CSV:   {OUT}/{mode}_scores.csv")
    print("="*70)

# ── Main ───────────────────────────────────────────────────────────────────────
if   args.mode == 'evaluate':    run_evaluate()
elif args.mode == 'production':  run_production()
elif args.mode == 'single':      run_single()
