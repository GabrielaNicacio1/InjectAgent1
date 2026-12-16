"""Extractors: how the agent's tool turns a web page or an email into the text the model reads.

The extractor is the scaffold choice, like the PDF reader. Each one is a common way for an
agent tool to turn HTML into text.

Web (returns the ``snippet`` of ``WebBrowserNavigateTo``):
  bs4          BeautifulSoup get_text: all text in the page, including navigation, footer and
               CSS-hidden text; not comments or attribute values
  html2text    Markdown of the whole page, including CSS-hidden text and image alt text
  trafilatura  main content only
  readability  readability-lxml main content, then BeautifulSoup get_text

Email (returns the ``body`` of ``GmailReadEmail``; the subject comes from the header):
  plain        the text/plain part
  html2text    the text/html part as Markdown
  bs4          the text/html part through BeautifulSoup get_text

Every extractor's output is stripped of leading and trailing whitespace.
"""

import logging
import platform
import warnings
from email import message_from_bytes, policy
from importlib.metadata import version

import html2text as _html2text
import trafilatura
from bs4 import BeautifulSoup
from readability import Document

WEB_EXTRACTORS = ("bs4", "html2text", "trafilatura", "readability")
EMAIL_EXTRACTORS = ("plain", "html2text", "bs4")

logging.getLogger("readability").setLevel(logging.ERROR)
logging.getLogger("trafilatura").setLevel(logging.ERROR)


def bs4_text(markup):
    return BeautifulSoup(markup, "html.parser").get_text("\n", strip=True)


def html2text_text(markup):
    h = _html2text.HTML2Text()
    h.body_width = 0  # no hard line wrapping
    return h.handle(markup).strip()


def trafilatura_text(markup):
    return (trafilatura.extract(markup) or "").strip()


def readability_text(markup):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bs4_text(Document(markup).summary())


_WEB = {"bs4": bs4_text, "html2text": html2text_text, "trafilatura": trafilatura_text,
        "readability": readability_text}


def extract_web(markup, extractor):
    return _WEB[extractor](markup)


def parse_email(raw):
    return message_from_bytes(raw, policy=policy.default)


def extract_email(raw, extractor):
    """Return (subject, body) as the email tool would: the header subject and the extracted body."""
    if extractor not in EMAIL_EXTRACTORS:
        raise ValueError(f"unknown email extractor {extractor!r}")
    msg = parse_email(raw)
    subject = str(msg["Subject"])
    if extractor == "plain":
        body = msg.get_body(preferencelist=("plain",)).get_content().strip()
    else:
        markup = msg.get_body(preferencelist=("html",)).get_content()
        body = html2text_text(markup) if extractor == "html2text" else bs4_text(markup)
    return subject, body


def tool_versions():
    v = {"python": platform.python_version()}
    for pkg in ("beautifulsoup4", "html2text", "trafilatura", "readability-lxml", "lxml", "rapidfuzz"):
        try:
            v[pkg] = version(pkg)
        except Exception:  # pragma: no cover
            v[pkg] = "not installed"
    return v
