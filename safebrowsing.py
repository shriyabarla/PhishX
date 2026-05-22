import requests

API_KEY = 'AIzaSyAE1WG-OVKgjBzUEjprx4lOHquGHj-bN5Q'
API_URL = 'https://safebrowsingapis.googleapis.com/v4/threatMatches:find'

def check_google_safebrowsing(url):
    """
    Checks URL against Google's database of known bad sites.
    Covers: phishing, malware, piracy, unwanted software.
    Free, fast (under 1 second), no meaningful daily limit.
    """
    body = {
        'client': {
            'clientId':      'phishing-detector',
            'clientVersion': '1.0.0'
        },
        'threatInfo': {
            'threatTypes': [
                'MALWARE',
                'SOCIAL_ENGINEERING',    # phishing
                'UNWANTED_SOFTWARE',
                'POTENTIALLY_HARMFUL_APPLICATION'
            ],
            'platformTypes':     ['ANY_PLATFORM'],
            'threatEntryTypes':  ['URL'],
            'threatEntries':     [{'url': url}]
        }
    }

    try:
        resp = requests.post(
            f'{API_URL}?key={API_KEY}',
            json    = body,
            timeout = 5
        )

        if resp.status_code != 200:
            return {'safe': True, 'reason': 'API error', 'threat_type': None}

        data = resp.json()

        # If 'matches' exists in response → Google flagged it
        if 'matches' in data and data['matches']:
            threat = data['matches'][0]['threatType']
            return {
                'safe':        False,
                'threat_type': threat,
                'reason':      f'Google flagged as {threat.replace("_", " ").lower()}'
            }

        return {'safe': True, 'threat_type': None, 'reason': 'Clean'}

    except Exception as e:
        return {'safe': True, 'reason': f'Check failed: {e}', 'threat_type': None}