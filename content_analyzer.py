import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from datetime import datetime

BRANDS = [
    'paypal', 'google', 'apple', 'microsoft', 'amazon',
    'netflix', 'facebook', 'instagram', 'twitter', 'chase',
    'wellsfargo', 'citibank', 'ebay', 'dhl', 'fedex',
    'instagram', 'whatsapp', 'linkedin', 'dropbox', 'adobe',
]

def analyze_content(url):
    """
    Visits the URL, downloads the page, and looks for
    phishing signals in the actual content.
    Returns a risk score (0-100) and list of reasons.
    """
    signals  = []
    score    = 0

    try:
        # Fetch the page (timeout after 5 seconds)
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0'}
        resp    = requests.get(url, timeout=5, headers=headers,
                               allow_redirects=True, verify=False)
        html    = resp.text
        soup    = BeautifulSoup(html, 'html.parser')

        hostname = urlparse(url).hostname or ''
        hostname = hostname.lower().replace('www.', '')

        # ── Signal 1: Page title contains a brand but domain doesn't ──
        title = soup.title.string.lower() if soup.title else ''
        for brand in BRANDS:
            if brand in title and brand not in hostname:
                signals.append(f'Page title mentions "{brand}" but domain is "{hostname}"')
                score += 40
                break

        # ── Signal 2: Login form present ──────────────────────────────
        has_password = soup.find('input', {'type': 'password'})
        has_form     = soup.find('form')
        if has_password and has_form:
            # Login form on a non-brand domain is suspicious
            is_known_brand = any(b in hostname for b in BRANDS)
            if not is_known_brand:
                signals.append('Login form found on unknown domain')
                score += 25

        # ── Signal 3: Loads resources from real brand domains ─────────
        all_src = [tag.get('src','') + tag.get('href','')
                   for tag in soup.find_all(['img','script','link'])]
        for src in all_src:
            for brand in BRANDS:
                if brand + '.com' in src and brand not in hostname:
                    signals.append(f'Loads assets from {brand}.com but hosted elsewhere')
                    score += 35
                    break

        # ── Signal 4: Copyright mentions a different brand ─────────────
        text = soup.get_text().lower()
        for brand in BRANDS:
            if f'© {brand}' in text or f'copyright {brand}' in text:
                if brand not in hostname:
                    signals.append(f'Page claims © {brand} copyright but domain is different')
                    score += 45
                    break

        # ── Signal 5: Suspicious meta tags ────────────────────────────
        for meta in soup.find_all('meta'):
            content = (meta.get('content') or '').lower()
            for brand in BRANDS:
                if brand in content and brand not in hostname:
                    signals.append(f'Meta tag references "{brand}"')
                    score += 15
                    break

        # ── Signal 6: Page is nearly empty (placeholder/redirect) ─────
        visible_text = soup.get_text(strip=True)
        if len(visible_text) < 200:
            signals.append('Page has very little content')
            score += 15

        # ── Signal 7: Too many external redirects ─────────────────────
        if len(resp.history) > 2:
            signals.append(f'Went through {len(resp.history)} redirects')
            score += 20

    except requests.exceptions.SSLError:
        signals.append('SSL certificate error')
        score += 30
    except requests.exceptions.ConnectionError:
        signals.append('Could not connect to server')
        score += 20
    except requests.exceptions.Timeout:
        signals.append('Page took too long to respond')
        score += 10
    except Exception as e:
        signals.append(f'Error fetching page: {str(e)}')

    return {
        'content_score':   min(score, 100),
        'signals':         signals,
        'is_suspicious':   score >= 30,
    }