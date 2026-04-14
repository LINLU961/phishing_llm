"""
LLM Semantic Layer — Social Engineering Detection (Phi-3.5-mini)
==============================================================
Local inference version using microsoft/Phi-3.5-mini-instruct.
No API key required. Model runs on your machine.

Detects phishing emails that structural/semantic ML features cannot catch:
plain-text social engineering with no brand impersonation, no URL deception,
and no obfuscation (the "zero-feature" phishing gap).

Pipeline position:
  Stage 1: Structural model (18 features) scores all emails
  Stage 2: THIS SCRIPT — invoked only on emails below QRN threshold
  Stage 3: Combined decision using both scores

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

Differences from llm_semantic_layer.py (Anthropic API version):
  - No API key required — runs fully offline
  - Model loaded once at startup, reused across all emails (~30s load time)
  - Slower per-email (~1-5s CPU / ~0.3s GPU) vs ~1s API call
  - JSON parsing less reliable — robust retry and fallback logic included
  - Results are reproducible (temperature=0, deterministic)

Setup: see SETUP GUIDE at bottom of this file, or run:
    python3 llm_semantic_layer_phi4.py --setup_check

Usage:
    # Single email:
    python3 llm_semantic_layer_phi4.py \\
        --eml_file   ./corpus/nazario/phishing/20051114-259.eml \\
        --output_dir ./pipeline_output/llm_layer_phi4 \\
        --mode       single

    # Evaluate on zero-feature corpus populations:
    python3 llm_semantic_layer_phi4.py \\
        --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \\
        --corpus_root    ./corpus \\
        --output_dir     ./pipeline_output/llm_layer_phi4 \\
        --mode           evaluate \\
        --max_emails     50

    # Use CPU explicitly (if no GPU):
    python3 llm_semantic_layer_phi4.py \\
        --eml_file ./corpus/nazario/phishing/20051114-259.eml \\
        --output_dir ./pipeline_output/llm_layer_phi4 \\
        --mode single --device cpu
"""

import argparse, email, json, re, sys, time, warnings
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# ── Arguments ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--feature_matrix', default=None)
parser.add_argument('--model_scores',   default=None)
parser.add_argument('--corpus_root',    default='./corpus')
parser.add_argument('--eml_file',       default=None)
parser.add_argument('--output_dir',     default='./pipeline_output/llm_layer_phi4')
parser.add_argument('--mode',           default='evaluate',
                    choices=['evaluate', 'production', 'single', 'setup_check'])
parser.add_argument('--qrn_threshold',  type=float, default=0.50)
parser.add_argument('--max_emails',     type=int,   default=None)
parser.add_argument('--max_body_chars', type=int,   default=2000,
                    help='Smaller than Claude version — Phi-4-mini context is 128k '
                         'but shorter inputs are faster and sufficient.')
parser.add_argument('--confidence_threshold', type=float, default=0.65)
parser.add_argument('--device',         default='auto',
                    choices=['auto', 'cpu', 'cuda', 'mps'],
                    help='auto: uses GPU if available, else CPU. '
                         'mps: Apple Silicon GPU.')
parser.add_argument('--model_name',     default='microsoft/Phi-3.5-mini-instruct',
                    help='HuggingFace model ID. Default: Phi-4-mini-instruct.')
parser.add_argument('--setup_check',    action='store_true',
                    help='Check dependencies and model availability, then exit.')
args = parser.parse_args()

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)

# ── Setup check ───────────────────────────────────────────────────────────────
def run_setup_check():
    print("\n" + "="*60)
    print("  PHI-4-MINI SETUP CHECK")
    print("="*60)

    checks = []

    # Python packages
    for pkg, min_ver in [('transformers','4.40'), ('torch','2.0'), ('accelerate','0.26')]:
        try:
            mod = __import__(pkg)
            ver = mod.__version__
            ok  = tuple(int(x) for x in ver.split('.')[:2]) >= \
                  tuple(int(x) for x in min_ver.split('.'))
            checks.append((pkg, ver, '✓' if ok else f'✗ need >= {min_ver}'))
        except ImportError:
            checks.append((pkg, 'NOT INSTALLED',
                           f'✗  run: pip install {pkg}'))

    for name, ver, status in checks:
        print(f"  {name:<15} {ver:<15} {status}")

    # Device availability
    try:
        import torch
        print(f"\n  Device availability:")
        print(f"    CUDA available:  {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"    GPU:             {torch.cuda.get_device_name(0)}")
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"    VRAM:            {vram:.1f} GB  "
                  f"({'sufficient' if vram >= 4 else 'marginal — may need CPU'})")
        print(f"    MPS available:   "
              f"{torch.backends.mps.is_available() if hasattr(torch.backends,'mps') else False}"
              f"  (Apple Silicon)")
    except Exception as e:
        print(f"  torch check failed: {e}")

    # Model cache
    cache = Path.home() / '.cache' / 'huggingface' / 'hub'
    model_dir_name = 'models--microsoft--Phi-3.5-mini-instruct'
    model_cached = (cache / model_dir_name).exists()
    print(f"\n  Model cache ({cache}):")
    print(f"    Phi-4-mini cached: {'✓ YES' if model_cached else '✗ NOT YET — will download ~7.6 GB on first run'}")

    print(f"\n  Recommendation:")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"    Run with --device cuda  (fastest, ~0.3s/email)")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print(f"    Run with --device mps   (Apple Silicon GPU)")
            print(f"    If inference is slow (>30s), try --device cpu instead")
            print(f"    (MPS fallback overhead can make CPU faster for some ops)")
        else:
            print(f"    Run with --device cpu   (~2-5s/email, slower but works)")
            print(f"    For 893 zero-feature emails: ~30-75 min on CPU")
    except Exception:
        pass

    print("="*60 + "\n")

if args.mode == 'setup_check' or args.setup_check:
    run_setup_check()
    sys.exit(0)

# ── Model loading (done once at startup) ──────────────────────────────────────
_pipeline = None

def get_pipeline():
    """
    Load Phi-4-mini-instruct pipeline once and cache it.
    Downloads model on first call (~7.6 GB), loads from cache on subsequent runs.

    Uses AutoModelForCausalLM + AutoTokenizer directly (no trust_remote_code)
    to avoid version conflicts between transformers releases and HuggingFace's
    custom model code for Phi-4-mini.
    """
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
    except ImportError as e:
        print(f"ERROR: {e}")
        print("Run: pip install transformers torch accelerate")
        sys.exit(1)

    # Resolve device
    device_arg = args.device
    if device_arg == 'auto':
        if torch.cuda.is_available():
            device_arg = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device_arg = 'mps'
        else:
            device_arg = 'cpu'

    print(f"Loading {args.model_name} on {device_arg}...")
    print("(First run downloads ~7.6 GB — subsequent runs load from cache)")
    t0 = time.time()

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            trust_remote_code=False,
        )
        # dtype selection:
        #   bfloat16 on MPS — best Apple Silicon support, fewer CPU fallbacks
        #   float16  on CUDA — standard GPU dtype
        #   float32  on CPU  — required for CPU inference
        if device_arg == 'mps':
            torch_dtype = torch.bfloat16
        elif device_arg == 'cuda':
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=torch_dtype,
            trust_remote_code=False,
        )
        # Explicitly move model to device for MPS
        # (device_map='auto' can split layers across CPU/MPS causing slowness)
        if device_arg in ('mps', 'cpu'):
            model = model.to(device_arg)
        elif device_arg == 'cuda':
            model = model.cuda()

        # Store model and tokenizer separately — use generate() directly
        # instead of pipeline() for better MPS performance
        _pipeline = {'model': model, 'tokenizer': tokenizer,
                     'device': device_arg}

    except Exception as e:
        print(f"\nERROR: Could not load model: {e}")
        print()
        print("Most likely cause: stale cached model code in:")
        print("  ~/.cache/huggingface/modules/transformers_modules/")
        print()
        print("Fix:")
        print("  rm -rf ~/.cache/huggingface/modules/transformers_modules/")
        print("  Then re-run this script.")
        sys.exit(1)

    print(f"Model loaded in {time.time()-t0:.1f}s")
    return _pipeline

# ── Prompts ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert email security analyst. Analyse emails for social engineering and manipulation tactics.

You are looking ONLY for psychological manipulation in the email text. Technical deception (URLs, attachments) is handled separately. Focus on whether the text manipulates the recipient's behaviour.

Check for these 11 signals. For each, decide PRESENT or ABSENT:

1. URGENCY_ACTION: Artificial time pressure — "act within 24 hours", "account will be suspended"
2. AUTHORITY_CLAIM: Invokes authority — CEO, IT, bank, government, legal. May be implicit in tone.
3. UNUSUAL_REQUEST: Asks for gift cards, wire transfer, passwords, fees, personal information
4. SECRECY_REQUEST: Asks recipient to keep it confidential or bypass normal approval
5. IMPLAUSIBLE_PRETEXT: The reason given is too convenient or elaborate to be real
6. ISOLATION: Directs to unusual contact methods or bypasses normal channels
7. REWARD_OR_THREAT: Implausible reward OR threatens account closure, legal action, job loss
8. TOO_GOOD_TO_BE_TRUE: Lottery, inheritance, windfall, guaranteed returns, easy money
9. OFFICIAL_NO_IDENTITY: The EMAIL BODY uses official notification language (account alerts, security notices, policy updates, system notifications) but does not name a specific organisation. The signal is in the BODY TEXT, not in authentication headers.
10. CONTEXTLESS_FAMILIARITY: Claims prior contact that is not established — "as we discussed"
11. NORMALISED_ABNORMAL: Makes a sensitive or high-risk request sound routine and procedural

Respond with ONLY valid JSON. No other text before or after. Use exactly this format:
{
  "signals": {
    "URGENCY_ACTION":          {"present": true, "evidence": "quote or null"},
    "AUTHORITY_CLAIM":         {"present": false, "evidence": null},
    "UNUSUAL_REQUEST":         {"present": true, "evidence": "quote or null"},
    "SECRECY_REQUEST":         {"present": false, "evidence": null},
    "IMPLAUSIBLE_PRETEXT":     {"present": false, "evidence": null},
    "ISOLATION":               {"present": false, "evidence": null},
    "REWARD_OR_THREAT":        {"present": true, "evidence": "quote or null"},
    "TOO_GOOD_TO_BE_TRUE":     {"present": false, "evidence": null},
    "OFFICIAL_NO_IDENTITY":    {"present": true, "evidence": "quote or null"},
    "CONTEXTLESS_FAMILIARITY": {"present": false, "evidence": null},
    "NORMALISED_ABNORMAL":     {"present": false, "evidence": null}
  },
  "signals_present": ["URGENCY_ACTION", "UNUSUAL_REQUEST", "REWARD_OR_THREAT", "OFFICIAL_NO_IDENTITY"],
  "confidence": 0.92,
  "verdict": "One sentence explanation"
}"""

FALLBACK_SYSTEM_PROMPT = """You are an email security analyst. Is this email a phishing or social engineering attempt?

Respond with ONLY valid JSON in this exact format, nothing else:
{"confidence": 0.0, "verdict": "one sentence", "signals_present": []}

confidence must be between 0.0 (definitely legitimate) and 1.0 (definitely phishing)."""

def build_user_prompt(content: dict) -> str:
    parts = []
    parts.append("=== EMAIL METADATA (context only — do NOT use as signal evidence) ===")
    if content.get('subject'):
        parts.append(f"Subject: {content['subject']}")
    if content.get('display_name'):
        parts.append(f"Sender display name: {content['display_name']}")
    if content.get('sender_addr'):
        parts.append(f"Sender address: {content['sender_addr']}")
    # Auth note is context only — explicitly labelled to prevent model
    # from using it as evidence for OFFICIAL_NO_IDENTITY or other signals.
    # Signals must be detected from the email body text only.
    parts.append(f"Authentication status (for context only, NOT signal evidence): "
                 f"{content.get('auth_note', 'unknown')}")
    parts.append("")
    parts.append("=== EMAIL BODY (analyse this text for manipulation signals) ===")
    parts.append(content.get('body', '[empty body]') or '[empty body]')
    return '\n'.join(parts)

# ── Inference ─────────────────────────────────────────────────────────────────
ALL_SIGNALS = [
    'URGENCY_ACTION', 'AUTHORITY_CLAIM', 'UNUSUAL_REQUEST', 'SECRECY_REQUEST',
    'IMPLAUSIBLE_PRETEXT', 'ISOLATION', 'REWARD_OR_THREAT', 'TOO_GOOD_TO_BE_TRUE',
    'OFFICIAL_NO_IDENTITY', 'CONTEXTLESS_FAMILIARITY', 'NORMALISED_ABNORMAL',
]

def _run_inference(messages: list, max_new_tokens: int = 400) -> str:
    """
    Run inference using model.generate() directly for better MPS performance.
    Using generate() instead of pipeline() avoids device placement issues
    that cause slow CPU fallbacks on Apple Silicon.
    """
    state = get_pipeline()
    model     = state['model']
    tokenizer = state['tokenizer']
    device    = state['device']

    # Apply chat template to convert messages to a single string
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Tokenize and move to device explicitly
    inputs = tokenizer(text, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}

    input_len = inputs['input_ids'].shape[1]

    # Generate — all tensors already on device
    # Note: do_sample=False requires temperature=None in newer transformers
    import torch
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs['input_ids'],
            attention_mask=inputs.get('attention_mask'),
            max_new_tokens=max_new_tokens,
            do_sample=False,          # deterministic — no temperature needed
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    # Decode only the newly generated tokens (exclude prompt)
    new_ids = output_ids[0][input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)

def _parse_json_response(text: str) -> Optional[dict]:
    """
    Parse JSON from model output. Handles:
    - Clean JSON response
    - JSON wrapped in markdown fences
    - JSON embedded in prose
    """
    text = text.strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences
    cleaned = re.sub(r'^```(?:json)?\s*', '', text)
    cleaned = re.sub(r'\s*```\s*$', '', cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Find JSON block between first { and last }
    start = text.find('{')
    end   = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1])
        except json.JSONDecodeError:
            pass

    return None

def _fallback_extract(text: str) -> dict:
    """
    Last-resort extraction when JSON parsing fails completely.
    Looks for signal names and a confidence number in the raw text.
    """
    signals_found = [s for s in ALL_SIGNALS if s in text.upper()]

    conf_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
    confidence = float(conf_match.group(1)) if conf_match else (
        0.75 if len(signals_found) >= 3 else
        0.50 if len(signals_found) >= 1 else
        0.20
    )

    verdict_match = re.search(r'"verdict"\s*:\s*"([^"]+)"', text)
    verdict = verdict_match.group(1) if verdict_match else (
        f"Fallback: {len(signals_found)} signals detected in text" if signals_found
        else "Fallback: no clear signals detected"
    )

    return {
        'signals':        {s: {'present': s in signals_found, 'evidence': None}
                          for s in ALL_SIGNALS},
        'signals_present': signals_found,
        'confidence':      confidence,
        'verdict':         verdict,
        'parse_fallback':  True,
    }

def call_llm(user_content: str) -> dict:
    """
    Run Phi-4-mini inference with retry and fallback logic.

    Attempt 1: Full 11-signal structured prompt
    Attempt 2: Simplified binary prompt (if JSON parse fails)
    Attempt 3: Regex fallback extraction from raw text
    """
    messages_full = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user',   'content': user_content},
    ]

    # Attempt 1: full structured prompt
    try:
        raw = _run_inference(messages_full, max_new_tokens=400)
        result = _parse_json_response(raw)
        if result and 'confidence' in result:
            result['api_error']     = None
            result['parse_fallback'] = False
            result['raw_response']  = raw
            # Ensure signals_present is populated
            if 'signals' in result and not result.get('signals_present'):
                result['signals_present'] = [
                    s for s, v in result['signals'].items()
                    if isinstance(v, dict) and v.get('present')
                ]
            return result
    except Exception as e:
        pass

    # Attempt 2: simplified fallback prompt
    messages_simple = [
        {'role': 'system', 'content': FALLBACK_SYSTEM_PROMPT},
        {'role': 'user',   'content': user_content},
    ]
    try:
        raw2 = _run_inference(messages_simple, max_new_tokens=200)
        result = _parse_json_response(raw2)
        if result and 'confidence' in result:
            result['api_error']     = None
            result['parse_fallback'] = True
            result.setdefault('signals', {})
            result.setdefault('signals_present', [])
            return result
    except Exception as e:
        pass

    # Attempt 3: regex fallback from first attempt's raw output
    try:
        return {**_fallback_extract(raw), 'api_error': None}
    except Exception as e:
        return {'api_error': f'All inference attempts failed: {e}',
                'confidence': None, 'signals_present': [], 'signals': {}}

# ── Email text extraction (identical to Anthropic version) ────────────────────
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

    body = ''
    html_fallback = ''
    CHARSETS = ['utf-8', 'latin-1', 'windows-1252', 'ascii']

    def decode_payload(part):
        """Decode a message part trying multiple charsets."""
        payload = part.get_payload(decode=True)
        if not payload:
            # Try string payload (already decoded, e.g. quoted-printable)
            raw = part.get_payload(decode=False)
            if isinstance(raw, str) and raw.strip():
                return raw
            return ''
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
        text = re.sub(r'&nbsp;', ' ', text)
        text = re.sub(r'&amp;',  '&', text)
        text = re.sub(r'&lt;',   '<', text)
        text = re.sub(r'&gt;',   '>', text)
        text = re.sub(r'&#\d+;', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    try:
        if msg.is_multipart():
            for part in msg.walk():
                ct = part.get_content_type()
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
            ct = msg.get_content_type()
            decoded = decode_payload(msg)
            if ct == 'text/html':
                html_fallback = strip_html(decoded)
            else:
                body = decoded

        # Use HTML fallback if no plain text found
        if not body.strip() and html_fallback.strip():
            body = html_fallback

    except Exception:
        body = ''

    body = re.sub(r'\s+', ' ', body).strip()
    if len(body) > args.max_body_chars:
        body = body[:args.max_body_chars] + '... [truncated]'

    # If body is empty but subject exists, use subject as the analysable content.
    # Some phishing emails (especially old romance/advance-fee scams) carry the
    # entire message in the subject line with a blank body.
    body_is_empty = not body.strip()
    if body_is_empty and subject:
        body = f'[No body — subject line only: {subject}]'

    return {
        'subject':        subject,
        'display_name':   display_name,
        'sender_addr':    sender_addr,
        'sender_domain':  sender_addr.split('@')[-1].lower() if '@' in sender_addr else '',
        'auth_note':      auth_note,
        'date':           date_raw,
        'body':           body,
        'body_is_empty':  body_is_empty,
        'error':          None,
    }

def score_email(eml_path: str) -> dict:
    content = extract_email_content(eml_path)
    if content.get('error'):
        return {'eml_path': eml_path, 'extraction_error': content['error'],
                'subject': '', 'sender_addr': '',
                'confidence': None, 'signals_present': [], 'verdict': None}

    user_prompt = build_user_prompt(content)
    t0 = time.time()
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

# ── Evaluation mode ───────────────────────────────────────────────────────────
def run_evaluate():
    if not args.feature_matrix:
        print("ERROR: --feature_matrix required for evaluate mode"); sys.exit(1)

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
        zero_ph  = zero_ph.iloc[:args.max_emails]
        zero_leg = zero_leg.iloc[:min(args.max_emails, len(zero_leg))]
        print(f"  Limited to {args.max_emails} each")

    # Load model before starting (shows load time once)
    get_pipeline()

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
                print(f"  {i+1:>4}/{len(pop_df)}  "
                      f"flagged={len(flagged)}/{len(done)}  "
                      f"errors={errors}  {avg_t}")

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
        print(f"Emails below QRN threshold: {len(target):,}")
    else:
        feat_cols = [c for c in df.columns if c not in ['email_path','label','source']]
        target = df[(df[feat_cols]==0).all(axis=1)].copy()
        print(f"Scoring zero-feature emails: {len(target):,}")

    if args.max_emails:
        target = target.iloc[:args.max_emails]

    get_pipeline()
    results = []
    for i, (_, row) in enumerate(target.iterrows()):
        resolved = resolve_path(row['email_path'], args.corpus_root)
        if not resolved: continue
        result = score_email(resolved)
        result['label']  = int(row.get('label', -1))
        result['source'] = row.get('source', '')
        if 'structural_score' in row:
            result['structural_score'] = float(row['structural_score'])
        results.append(result)
        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(target)}")
    _save_and_report(results, 'production')

# ── Single email mode ──────────────────────────────────────────────────────────
def run_single():
    if not args.eml_file:
        print("ERROR: --eml_file required for single mode"); sys.exit(1)

    print(f"\nScoring: {args.eml_file}")
    get_pipeline()
    result = score_email(args.eml_file)

    model_short = args.model_name.split('/')[-1]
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
    print(f"  Decision:   {decision}  "
          f"(threshold={args.confidence_threshold})")
    print(f"  Inference:  {result.get('inference_seconds','?')}s")
    if result.get('parse_fallback'):
        print(f"  NOTE:       JSON parse fallback used — full signal detail unavailable")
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

# ── Save and report ────────────────────────────────────────────────────────────
def _save_and_report(results: list, mode: str):
    if not results:
        print("No results."); return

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
        print("No valid results to report."); return

    fallback_pct = valid['parse_fallback'].mean() * 100

    print("\n" + "="*70)
    print("  LLM SEMANTIC LAYER — RESULTS SUMMARY  (Phi-3.5-mini)")
    print("="*70)
    model_short = args.model_name.split('/')[-1]
    print(f"  Model:      {model_short}")
    print(f"  Threshold:  {args.confidence_threshold}")
    print(f"  Scored:     {len(valid):,}  Errors: {df_r['api_error'].notna().sum()}")
    print(f"  JSON fallback used: {fallback_pct:.1f}% of responses")
    if valid['inference_s'].notna().any():
        avg_t = valid['inference_s'].mean()
        print(f"  Mean inference time: {avg_t:.1f}s/email")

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

    # Signal frequency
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
if   args.mode == 'evaluate':   run_evaluate()
elif args.mode == 'production':  run_production()
elif args.mode == 'single':      run_single()


# =============================================================================
#
#  SETUP GUIDE
#  -----------
#
#  STEP 1 — Install Python dependencies
#  -------------------------------------
#  pip install transformers torch accelerate
#
#  torch installation options:
#    CPU only (simpler, slower):
#      pip install torch --index-url https://download.pytorch.org/whl/cpu
#
#    GPU (NVIDIA CUDA — much faster):
#      pip install torch --index-url https://download.pytorch.org/whl/cu121
#
#    Apple Silicon (MPS — fast on M1/M2/M3 Mac):
#      pip install torch   # standard install includes MPS support
#
#
#  STEP 2 — First run (model download)
#  ------------------------------------
#  The model microsoft/Phi-3.5-mini-instruct downloads automatically on first run.
#  Download size: ~7.6 GB
#  Saved to: ~/.cache/huggingface/hub/
#  Subsequent runs load from cache (~30s on CPU, ~5s on GPU)
#
#  To pre-download before running the script:
#    python3 -c "
#    from transformers import pipeline
#    pipeline('text-generation', model='microsoft/Phi-3.5-mini-instruct',
#             torch_dtype='auto', device_map='auto', trust_remote_code=True)
#    print('Model ready')
#    "
#
#
#  STEP 3 — Check your setup
#  --------------------------
#  python3 llm_semantic_layer_phi4.py --mode setup_check
#
#  This shows: installed package versions, GPU availability,
#  whether model is cached, and recommended --device flag.
#
#
#  STEP 4 — Test on a single email
#  --------------------------------
#  python3 llm_semantic_layer_phi4.py \
#      --eml_file   ./corpus/nazario/phishing/20051114-259.eml \
#      --output_dir ./pipeline_output/llm_layer_phi4 \
#      --mode       single
#
#  Expected output:
#    Model loaded in Xs
#    LLM SEMANTIC LAYER RESULT  (Phi-3.5-mini)
#    Subject:    please give me a kiss
#    Confidence: 0.82
#    Decision:   PHISHING
#    Signals present: [CONTEXTLESS_FAMILIARITY, ...]
#
#
#  STEP 5 — Run evaluation on zero-feature corpus
#  -----------------------------------------------
#  Start with a small sample to verify before the full run:
#
#    python3 llm_semantic_layer_phi4.py \
#        --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \
#        --corpus_root    ./corpus \
#        --output_dir     ./pipeline_output/llm_layer_phi4 \
#        --mode           evaluate \
#        --max_emails     50
#
#  Full evaluation (893 phishing + up to 893 legitimate):
#
#    python3 llm_semantic_layer_phi4.py \
#        --feature_matrix ./pipeline_output/layer3/feature_matrix.parquet \
#        --corpus_root    ./corpus \
#        --output_dir     ./pipeline_output/llm_layer_phi4 \
#        --mode           evaluate
#
#  Estimated time:
#    CPU (no GPU):   ~2-5s/email → 30-75 min for 893 emails
#    Apple MPS:      ~0.5s/email → ~7 min
#    NVIDIA GPU:     ~0.3s/email → ~4 min
#
#
#  HARDWARE REQUIREMENTS
#  ----------------------
#  Minimum:   8 GB RAM, no GPU (CPU inference, slow)
#  Recommended: 16 GB RAM + any GPU with 4+ GB VRAM
#  macOS M1/M2/M3: 16 GB unified memory (uses MPS, fast)
#
#
#  DEVICE FLAGS
#  -------------
#  --device auto   (default) uses GPU if available, else CPU
#  --device cpu    forces CPU (use if GPU causes memory errors)
#  --device cuda   forces NVIDIA GPU
#  --device mps    forces Apple Silicon GPU
#
#
#  COMPARING WITH ANTHROPIC API VERSION
#  --------------------------------------
#  Same prompt, same 11 signals, same output format.
#  To compare results side by side after running both:
#
#    python3 -c "
#    import pandas as pd
#    phi4    = pd.read_csv('./pipeline_output/llm_layer_phi4/evaluate_scores.csv')
#    claude  = pd.read_csv('./pipeline_output/llm_layer/evaluate_scores.csv')
#    merged  = phi4.merge(claude, on='email_path', suffixes=('_phi4','_claude'))
#    agree   = (merged['llm_decision_phi4'] == merged['llm_decision_claude']).mean()
#    print(f'Agreement: {agree*100:.1f}%')
#    print(merged[['email_path','confidence_phi4','confidence_claude',
#                  'signals_present_phi4','signals_present_claude']].head(10))
#    "
#
# =============================================================================
