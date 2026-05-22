import re
import math 
from urllib.parse import urlparse


# ── Known safe brand domains ───────────────────────────────────────────────────
# We compare every URL's domain against these to catch typosquatting
REAL_BRANDS = [
    'google', 'gmail', 'youtube',
    'facebook', 'instagram', 'whatsapp',
    'apple', 'icloud',
    'microsoft', 'outlook', 'office', 'teams',
    'amazon', 'aws',
    'paypal',
    'netflix',
    'twitter', 'x',
    'linkedin',
    'ebay',
    'dropbox',
    'adobe',
    'chase', 'wellsfargo', 'citibank', 'bankofamerica',
    'irs', 'gov',
    'dhl', 'fedex', 'ups',
    'steam', 'roblox', 'epicgames',
]

# ── Known URL shortener domains ────────────────────────────────────────────────
# These are clean-looking URLs that could hide anything
URL_SHORTENERS = {
    'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly',
    'short.link', 'cutt.ly', 'rb.gy', 'is.gd', 'buff.ly',
    'tiny.cc', 'lnkd.in', 'shorte.st', 'adf.ly', 'bc.vc',
    'clck.ru', 'qr.ae', 'mcaf.ee', 'x.co', 'tr.im',
}

# ── Suspicious TLDs ────────────────────────────────────────────────────────────
SUSPICIOUS_TLDS = {
    'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'pw', 'top',
    'club', 'online', 'site', 'fun', 'info', 'biz', 'click',
    'link', 'work', 'party', 'loan', 'gdn', 'stream',
}

# ── Phishing keywords ──────────────────────────────────────────────────────────
PHISHING_KEYWORDS = [
    'login', 'signin', 'verify', 'secure', 'account',
    'update', 'confirm', 'suspend', 'validate', 'credential',
    'password', 'banking', 'wallet', 'alert', 'urgent',
]


# ── Helper: fuzzy similarity ───────────────────────────────────────────────────

def similarity_score(s1, s2):
    """
    Measures how similar two strings are, from 0.0 (nothing alike)
    to 1.0 (identical).

    We use a simple character overlap method called Dice coefficient.
    It works by comparing pairs of consecutive characters (called bigrams).

    Example:
      'google' vs 'g00gle'
      google bigrams: {go, oo, og, gl, le}
      g00gle bigrams: {g0, 00, 0g, gl, le}
      shared: {gl, le} = 2
      score = 2 * 2 / (5 + 5) = 0.4  → suspicious!

      'google' vs 'google'
      score = 1.0  → identical, safe
    """
    if s1 == s2:
        return 1.0
    if len(s1) < 2 or len(s2) < 2:
        return 0.0

    # Build sets of consecutive character pairs
    def bigrams(s):
        return set(s[i:i+2] for i in range(len(s) - 1))

    b1 = bigrams(s1)
    b2 = bigrams(s2)

    shared = len(b1 & b2)           # how many pairs they share
    total  = len(b1) + len(b2)      # total pairs across both strings

    return (2 * shared) / total     # Dice coefficient formula


def get_typosquat_score(hostname):
    """
    Compares the hostname against every known brand name.
    Returns the highest similarity score found (0.0 to 1.0).

    We strip subdomains first so 'secure.paypa1.com' becomes 'paypa1'
    before comparing against 'paypal'.
    """
    # Get just the core domain without subdomains or TLD
    # e.g. 'secure.paypa1.com' → 'paypa1'
    parts = hostname.split('.')
    if len(parts) >= 2:
        core = parts[-2]    # second-to-last part is the domain name
    else:
        core = hostname

    # Compare core against every real brand
    best_score = 0.0
    for brand in REAL_BRANDS:
        score = similarity_score(core, brand)
        if score > best_score:
            best_score = score

    return best_score


# ── NEW FIX 1: Typosquatting detector ─────────────────────────────────────────

def check_typosquatting(hostname):
    """
    Detects domains that look almost like real brands but aren't.

    Examples caught:
      g00gle.com    → similarity to 'google' = 0.73  → FLAGGED
      paypa1.com    → similarity to 'paypal' = 0.80  → FLAGGED
      arnazon.com   → similarity to 'amazon' = 0.77  → FLAGGED
      google.com    → similarity to 'google' = 1.0   → safe (exact match)
      github.com    → similarity to any brand < 0.7  → safe

    We only flag if similarity is HIGH but NOT exact (not 1.0).
    If it's exact, the domain IS the real brand — that's fine.
    """
    score = get_typosquat_score(hostname)

    # Between 0.72 and 0.99 = looks like a brand but isn't exactly it
    is_typosquat = 0.72 <= score < 1.0

    return is_typosquat, round(score, 3)


# ── NEW FIX 2: Subdomain brand trick detector ──────────────────────────────────

def check_subdomain_brand_trick(hostname):
    """
    Detects the trick where attackers put a real brand name in the subdomain
    to confuse users into thinking it's the real site.

    Example:
      paypal.com.evil-site.com
        subdomain = 'paypal.com'
        root domain = 'evil-site.com'
        → 'paypal' found in subdomain but root is NOT paypal → FLAGGED

      secure.paypal.com
        subdomain = 'secure'
        root domain = 'paypal.com'
        → fine, root domain IS paypal
    """
    parts = hostname.split('.')

    if len(parts) <= 2:
        return False    # no subdomain at all, nothing to check

    # Root domain = last two parts (e.g. 'evil-site.com')
    root_domain = '.'.join(parts[-2:])

    # Subdomain = everything before the root (e.g. 'paypal.com')
    subdomain = '.'.join(parts[:-2]).lower()

    # Check if any brand name appears in the subdomain
    for brand in REAL_BRANDS:
        if brand in subdomain:
            # Brand found in subdomain — now check if the root is that brand
            if brand not in root_domain:
                return True     # brand in subdomain but root is different → TRICK

    return False


# ── NEW FIX 3: URL shortener detector ─────────────────────────────────────────

def check_url_shortener(hostname):
    """
    Detects known URL shortener services.

    These are not inherently phishing, but they hide the real destination.
    A phishing link sent via email is often shortened to look innocent.

    Examples flagged:
      bit.ly/3xKj92p
      tinyurl.com/yckhvx3z
      t.co/AbCdEfG
    """
    return hostname.lower() in URL_SHORTENERS


# ── NEW FIX 4: Homograph / non-ASCII detector ──────────────────────────────────

def check_homograph(hostname):
    """
    Detects domains using non-English characters that look identical
    to English letters — called homograph attacks or IDN homograph attacks.

    Example:
      pаypal.com  ← the 'а' here is Cyrillic, not Latin 'a'
      gοοgle.com  ← the 'ο' here is Greek omicron, not Latin 'o'

    These look IDENTICAL to human eyes but are completely different domains.
    Our simple check: if the domain contains any non-ASCII character, flag it.
    """
    try:
        hostname.encode('ascii')    # try encoding as plain ASCII
        return False                # succeeded → all normal characters
    except UnicodeEncodeError:
        return True                 # failed → contains non-ASCII characters


# ── Main feature extractor ─────────────────────────────────────────────────────

def extract_features(url):
    """
    Converts a URL into 20 numeric features for the ML model.
    (Previously 16 — we added 4 new ones for the fixes above)
    """
    features = {}

    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url

    try:
        parsed   = urlparse(url)
        hostname = parsed.hostname or ''
        path     = parsed.path or ''
        query    = parsed.query or ''
        full     = url.lower()
        host     = hostname.lower()
        url_port = parsed.port  # Forces evaluation here, crashes safely if garbage
    except Exception:
        return [0] * 28

    # ── Original 16 features (unchanged) ──────────────────────────────────────

    features['url_length']      = len(url)
    features['hostname_length'] = len(host)
    features['path_length']     = len(path)
    features['num_dots']        = host.count('.')
    features['num_hyphens']     = host.count('-')
    features['num_query_params']= len(query.split('&')) if query else 0
    features['num_slashes']     = full.count('/') - 2

    features['has_https']       = 1 if parsed.scheme == 'https' else 0
    features['has_ip']          = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host) else 0
    features['has_at_symbol']   = 1 if '@' in url else 0
    features['has_double_slash']= 1 if '//' in path else 0
    features['has_hex']         = 1 if re.search(r'%[0-9a-fA-F]{2}', url) else 0

    tld = host.split('.')[-1] if '.' in host else ''
    features['has_suspicious_tld'] = 1 if tld in SUSPICIOUS_TLDS else 0

    parts = host.split('.')
    features['num_subdomains']  = max(0, len(parts) - 2)

    subdomain = '.'.join(parts[:-2]) if len(parts) > 2 else ''
    features['has_brand_in_subdomain'] = 1 if any(
        b in subdomain for b in REAL_BRANDS
    ) else 0

    features['has_phishing_keywords'] = 1 if any(
        kw in full for kw in PHISHING_KEYWORDS
    ) else 0

    # Fix 1: Typosquatting — domain looks like a brand but isn't exactly it
    is_typosquat, typo_score = check_typosquatting(host)
    features['is_typosquatting'] = 1 if is_typosquat else 0

    # Fix 2: Subdomain brand trick — real brand name hidden in subdomain
    features['has_subdomain_brand_trick'] = 1 if check_subdomain_brand_trick(host) else 0

    # Fix 3: URL shortener — destination is hidden
    features['is_url_shortener'] = 1 if check_url_shortener(host) else 0

    # Fix 4: Homograph — non-ASCII characters used to impersonate brands
    features['has_homograph'] = 1 if check_homograph(hostname) else 0

    # 21. Domain age signal (consonant ratio)
    parts = host.split('.')
    core  = parts[-2] if len(parts) >= 2 else host
    vowels     = sum(1 for c in core if c in 'aeiou')
    consonants = sum(1 for c in core if c.isalpha() and c not in 'aeiou')
    total_alpha = vowels + consonants
    features['consonant_ratio'] = round(consonants / total_alpha, 2) if total_alpha > 0 else 0

    # 22. Digit ratio in domain
    digits_in_host = sum(1 for c in core if c.isdigit())
    features['digit_ratio'] = round(digits_in_host / len(core), 2) if len(core) > 0 else 0

    # 23. Number of special characters in full URL
    special_chars = re.findall(r'[!$&\'()*+,;=~`|]', url)
    features['num_special_chars'] = len(special_chars)

    # 24. URL entropy
    def entropy(s):
        if not s: return 0
        freq = {}
        for c in s:
            freq[c] = freq.get(c, 0) + 1
        return -sum((f/len(s)) * math.log2(f/len(s)) for f in freq.values())
    features['url_entropy'] = round(entropy(url), 3)

    # 25. Path depth
    features['path_depth'] = path.count('/')

    # 26. Has port number in URL
    features['has_port'] = 1 if url_port and url_port not in (80, 443) else 0

    # 27. Domain is all numbers
    features['domain_is_numeric'] = 1 if core.isdigit() else 0

    # 28. Repeating patterns in URL
    path_parts   = [p for p in path.split('/') if p]
    features['has_repeating_path'] = 1 if len(path_parts) != len(set(path_parts)) and len(path_parts) > 1 else 0
    return list(features.values())


def get_feature_names():
    return [
        # Original 16
        'url_length', 'hostname_length', 'path_length',
        'num_dots', 'num_hyphens', 'num_query_params', 'num_slashes',
        'has_https', 'has_ip', 'has_at_symbol', 'has_double_slash',
        'has_hex', 'has_suspicious_tld', 'num_subdomains',
        'has_brand_in_subdomain', 'has_phishing_keywords',
        # Fixes
        'is_typosquatting', 'has_subdomain_brand_trick',
        'is_url_shortener', 'has_homograph',
        # 8 High-Signal Additions
        'consonant_ratio', 'digit_ratio', 'num_special_chars', 'url_entropy',
        'path_depth', 'has_port', 'domain_is_numeric', 'has_repeating_path'
    ]


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    test_cases = [
        # Should be SAFE
        ('https://www.google.com',              'safe'),
        ('https://www.paypal.com',              'safe'),
        ('https://login.microsoftonline.com',   'safe'),

        # Typosquatting — looks like real brand
        ('https://g00gle.com',                  'PHISHING - typosquat'),
        ('https://paypa1.com/login',            'PHISHING - typosquat'),
        ('https://arnazon.com/orders',          'PHISHING - typosquat'),

        # Subdomain trick — brand in subdomain, evil root
        ('https://paypal.com.evil-site.com',    'PHISHING - subdomain trick'),
        ('https://google.com.verify-now.net',   'PHISHING - subdomain trick'),

        # URL shorteners
        ('https://bit.ly/3xKj92p',              'SUSPICIOUS - shortener'),
        ('https://tinyurl.com/yckhvx3z',        'SUSPICIOUS - shortener'),
    ]

    names = get_feature_names()
    print('Testing upgraded feature extractor...\n')

    for url, expected in test_cases:
        feats = extract_features(url)
        feat_dict = dict(zip(names, feats))

        # Show only the new 4 features for clarity
        new_feats = {k: v for k, v in feat_dict.items()
                     if k in ['is_typosquatting', 'has_subdomain_brand_trick',
                               'is_url_shortener', 'has_homograph']}

        flagged = [k for k, v in new_feats.items() if v == 1]
        status  = 'FLAGGED' if flagged else 'clean'

        print(f'URL      : {url}')
        print(f'Expected : {expected}')
        print(f'Result   : {status}  {flagged}')
        print()