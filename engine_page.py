"""Is there a web page to look at? Asks the address itself, so no engine has to be known."""
import ssl
import urllib.error
import urllib.parse
import urllib.request

PORT = "{port}"  # stands for the port the engine runs on


def address(text):
    """The address of a monitor page as the user typed it, completed; "" for none."""
    text = text.strip()
    if not text:
        return ""
    if text.startswith("/"):
        text = f"http://localhost:{PORT}{text}"
    elif "://" not in text:
        text = f"http://{text}"
    try:
        parts = urllib.parse.urlsplit(text.replace(PORT, "1"))
        valid = parts.scheme in ("http", "https") and parts.hostname and (parts.port is None or parts.port > 0)
    except ValueError:
        valid = False
    if not valid or any(c.isspace() for c in text) or set("{}") & set(text.replace(PORT, "")):
        raise ValueError(f"Enter a web address like http://localhost:3000, or http://localhost:{PORT}/metrics")
    return text


def main_page(port):
    return f"http://localhost:{port}/"


def answers(url, website=False):
    """Whether something can be looked at there; website=True: only a real web page, not the bare interface of a server."""
    # llama.cpp only gives its page to those who accept gzip. A proxy from the environment is not used.
    request = urllib.request.Request(url, headers={"Accept": "text/html,*/*;q=0.8", "Accept-Encoding": "gzip"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=3) as answer:
            return not website or answer.headers.get_content_type() in ("text/html", "application/xhtml+xml")
    except urllib.error.HTTPError as exc:
        with exc:
            return not website and exc.code in (401, 403)  # it asks to log in, which works in a browser
    except urllib.error.URLError as exc:
        return not website and isinstance(exc.reason, ssl.SSLCertVerificationError)  # the browser asks the user
    except (OSError, ValueError, urllib.error.ContentTooShortError):
        return False
    except Exception as exc:  # a server that does not speak HTTP
        if type(exc).__module__ == "http.client":
            return False
        raise
