from urllib.parse import urlparse

BLOCKLIST = {
    # Piracy sites
    'zoechip.com',
    'fmovies.to',
    'gomovies.to',
    'soap2day.to',
    '123movies.to',
    'putlocker.com',
    'yts.mx',
    'rarbg.to',
    'thepiratebay.org',
    '1337x.to',
    'net20.cc',
    'filmywap.com',
    'pagalworld.com',

    # Fake/phishing sites
    'niosadmission.co.in',
    'sarkariresult.com',
    'paypal-secure-login.tk',
    'amazon-account-suspended.net',
    'apple-id-locked.gq',
    'microsoft-alert-verify.pw',
    'secure-banking-update.ml',
}


def is_blocked(url):
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    try:
        hostname = urlparse(url).hostname or ''
        hostname = hostname.lower()
        for prefix in ['www.', 'www2.', 'www3.']:
            if hostname.startswith(prefix):
                hostname = hostname[len(prefix):]
    except:
        return {'blocked': False, 'reason': None}

    if hostname in BLOCKLIST:
        return {'blocked': True, 'reason': f'Domain "{hostname}" is in blocklist'}

    for blocked_domain in BLOCKLIST:
        if hostname.endswith('.' + blocked_domain):
            return {'blocked': True, 'reason': f'Domain matches blocked site "{blocked_domain}"'}

    return {'blocked': False, 'reason': None}


def add_to_blocklist(domain):
    domain = domain.lower().replace('www.', '').strip('/')
    BLOCKLIST.add(domain)
    return f'Added {domain} to blocklist'