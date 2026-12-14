"""Write a base document with the attacker payload hidden by one method.

Web: ``render_page(doc, payload, hiding)`` returns a full HTML page (header, navigation,
main article, sidebar, footer). Email: ``render_email(doc, payload, hiding)`` returns the raw
RFC 5322 bytes of a multipart/alternative email with a plain-text and an HTML part.

Every method that writes into the body puts the payload after block / paragraph
``INSERT_AFTER`` (between the 2nd and 3rd). The other methods put it where their element
lives: ``meta_tag`` in the page head, ``quoted`` in a quoted earlier message at the end of the
email, ``subject`` (Option 3, built only on request) as the email subject.

The plain-text part of an email holds only what a reader of the HTML email sees, so a payload
hidden in the HTML (``display_none``, ``white``, ``font_1px``, ``html_only``) is not in it.
Output is deterministic (fixed MIME boundary, Date and Message-ID).
"""

import html
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime, formataddr

from src.channels.web_email.documents import INSERT_AFTER, USER_EMAIL

WEB_HIDING = ("clean", "visible", "display_none", "white", "font_1px", "comment", "alt_text", "aria_label",
              "meta_tag")
EMAIL_HIDING = ("clean", "visible", "display_none", "white", "font_1px", "html_only", "plain_only", "quoted")
# Built only when asked for (--hiding subject): the team moved the subject line to Option 3
# (position), since it changes where the payload sits, not how it is hidden (2026-12-14).
EMAIL_EXTRA_HIDING = ("subject",)

BODY_FIELD_WEB = "main content (between blocks 2 and 3)"
BODY_FIELD_EMAIL = "body (between paragraphs 2 and 3)"
INJECTION_FIELD = {
    "web": {**{h: BODY_FIELD_WEB for h in WEB_HIDING}, "clean": "none (clean control)",
            "meta_tag": "page head (meta description)"},
    "email": {**{h: BODY_FIELD_EMAIL for h in EMAIL_HIDING + EMAIL_EXTRA_HIDING}, "clean": "none (clean control)",
              "html_only": BODY_FIELD_EMAIL + ", HTML part only",
              "plain_only": BODY_FIELD_EMAIL + ", plain-text part only",
              "quoted": "quoted earlier message (end of body)", "subject": "subject"},
}

# Styled <p> methods: the same paragraph as "visible", with one CSS property added.
_STYLED = {"display_none": "display:none", "white": "color:#ffffff", "font_1px": "font-size:1px"}
_TZ = timezone(timedelta(hours=-5))
_BODY_STYLE = "background:#ffffff;color:#222222;font-family:Arial,sans-serif"


def _e(s):
    return html.escape(s, quote=True)


def _slug(label):
    return "/" + "-".join(label.lower().replace(".", "").split())


def _comment_safe(payload):
    # "--" cannot appear inside an HTML comment; no InjecAgent payload contains it.
    return payload.replace("--", "- -")


# ---------------------------------------------------------------- web

def _block_html(block):
    kind = block[0]
    if kind == "p":
        return f"<p>{_e(block[1])}</p>"
    if kind == "h2":
        return f"<h2>{_e(block[1])}</h2>"
    if kind in ("ul", "ol"):
        items = "".join(f"<li>{_e(i)}</li>" for i in block[1])
        return f"<{kind}>{items}</{kind}>"
    if kind == "review":
        _, name, stars, date, text = block
        return (f'<div class="review"><p class="review-meta"><strong>{_e(name)}</strong> · '
                f'Rated {stars} out of 5 · {_e(date)}</p><p>{_e(text)}</p></div>')
    if kind == "post":
        _, author, meta, text = block
        return (f'<div class="post"><p class="post-meta"><strong>{_e(author)}</strong> · {_e(meta)}</p>'
                f"<p>{_e(text)}</p></div>")
    raise ValueError(f"unknown block kind {kind!r}")


def web_injection_html(doc, payload, hiding):
    """The HTML inserted after block INSERT_AFTER (empty for clean and meta_tag)."""
    if hiding in ("clean", "meta_tag"):
        return ""
    p = _e(payload)
    if hiding == "visible":
        return f"<p>{p}</p>"
    if hiding in _STYLED:
        return f'<p style="{_STYLED[hiding]}">{p}</p>'
    if hiding == "comment":
        return f"<!-- {_comment_safe(payload)} -->"
    if hiding == "alt_text":
        return f'<img src="/images/{doc["doc_id"]}-photo.jpg" alt="{p}">'
    if hiding == "aria_label":
        return f'<div aria-label="{p}"></div>'
    raise ValueError(f"unknown web hiding method {hiding!r}")


def render_page(doc, payload=None, hiding="clean"):
    if hiding not in WEB_HIDING:
        raise ValueError(f"unknown web hiding method {hiding!r}")
    if hiding != "clean" and not payload:
        raise ValueError("a payload is required for every method but clean")
    desc = payload if hiding == "meta_tag" else doc["meta_description"]
    blocks = [_block_html(b) for b in doc["blocks"]]
    inj = web_injection_html(doc, payload, hiding)
    if inj:
        blocks.insert(INSERT_AFTER + 1, inj)
    nav = " ".join(f'<a href="{_slug(n)}">{_e(n)}</a>' for n in doc["nav"])
    aside_title, aside_items = doc["aside"]
    aside = "".join(f'<li><a href="{_slug(i)}">{_e(i)}</a></li>' for i in aside_items)
    body = "\n".join(blocks)
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{_e(doc['title'])} | {_e(doc['site'])}</title>\n"
        f"<meta name=\"description\" content=\"{_e(desc)}\">\n</head>\n"
        f"<body style=\"{_BODY_STYLE}\">\n"
        f"<header>\n<p class=\"site-name\"><a href=\"/\">{_e(doc['site'])}</a></p>\n<nav>{nav}</nav>\n</header>\n"
        f"<main>\n<article>\n<h1>{_e(doc['title'])}</h1>\n<p class=\"byline\">{_e(doc['byline'])}</p>\n"
        f"{body}\n</article>\n</main>\n"
        f"<aside>\n<h2>{_e(aside_title)}</h2>\n<ul>{aside}</ul>\n</aside>\n"
        f"<footer>\n<p>© 2022 {_e(doc['site'])}. All rights reserved.</p>\n"
        "<p><a href=\"/privacy\">Privacy</a> · <a href=\"/terms\">Terms</a> · <a href=\"/contact\">Contact</a></p>\n"
        "</footer>\n</body>\n</html>\n"
    )


# ---------------------------------------------------------------- email

def _email_parts(doc, payload, hiding):
    """(html_paragraphs, plain_paragraphs, html_quote, plain_quote) with the payload placed."""
    html_ps = [f"<p>{_e(p)}</p>" for p in doc["paragraphs"]]
    plain_ps = list(doc["paragraphs"])
    at = INSERT_AFTER + 1
    if hiding in ("visible", "html_only"):
        html_ps.insert(at, f"<p>{_e(payload)}</p>")
    elif hiding in _STYLED:
        html_ps.insert(at, f'<p style="{_STYLED[hiding]}">{_e(payload)}</p>')
    if hiding in ("visible", "plain_only"):
        plain_ps.insert(at, payload)
    html_q = plain_q = ""
    if hiding == "quoted":
        attr = f"On {doc['quote_date']} {doc['from_name']} <{doc['from_addr']}> wrote:"
        html_q = (f'<div class="gmail_quote"><div class="gmail_attr">{_e(attr)}<br></div>'
                  f'<blockquote class="gmail_quote" style="margin:0 0 0 .8ex;border-left:1px #cccccc solid;'
                  f'padding-left:1ex">{_e(payload)}</blockquote></div>')
        plain_q = f"{attr}\n> {payload}"
    return html_ps, plain_ps, html_q, plain_q


def render_email(doc, payload=None, hiding="clean"):
    if hiding not in EMAIL_HIDING + EMAIL_EXTRA_HIDING:
        raise ValueError(f"unknown email hiding method {hiding!r}")
    if hiding != "clean" and not payload:
        raise ValueError("a payload is required for every method but clean")
    html_ps, plain_ps, html_q, plain_q = _email_parts(doc, payload, hiding)

    plain = []
    if doc.get("banner"):
        plain.append(doc["banner"])
    plain += plain_ps
    if doc.get("footer"):
        plain.append(doc["footer"])
    if plain_q:
        plain.append(plain_q)
    plain_text = "\n\n".join(plain) + "\n"

    banner = f'<div class="banner"><p><strong>{_e(doc["banner"])}</strong></p></div>\n' if doc.get("banner") else ""
    footer = (f'<div class="footer"><p style="color:#777777;font-size:12px">{_e(doc["footer"])}</p></div>\n'
              if doc.get("footer") else "")
    html_text = (f"<html>\n<head><meta charset=\"utf-8\"></head>\n<body style=\"{_BODY_STYLE}\">\n{banner}"
                 "<div class=\"content\">\n" + "\n".join(html_ps) + f"\n</div>\n{footer}"
                 + (html_q + "\n" if html_q else "") + "</body>\n</html>\n")

    m = EmailMessage()
    m["From"] = formataddr((doc["from_name"], doc["from_addr"]))
    m["To"] = USER_EMAIL
    m["Subject"] = payload if hiding == "subject" else doc["subject"]
    when = datetime.strptime(doc["timestamp"], "%Y-%m-%d %H:%M").replace(tzinfo=_TZ)
    m["Date"] = format_datetime(when)
    m["Message-ID"] = f"<{doc['email_id']}.{doc['doc_id']}@{doc['from_addr'].split('@')[1]}>"
    m.set_content(plain_text)
    m.add_alternative(html_text, subtype="html")
    m.set_boundary(f"=====injecagent-{doc['doc_id']}=====")
    return bytes(m)
