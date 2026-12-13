"""Deterministic analytical text extraction, not an HTML security sanitizer.

At most two entity-decoding passes support escaped and double-escaped feeds.
Recognizable escaped HTML is treated as markup, including literal code examples.
Unknown unpaired angle-bracket words are retained conservatively as literal text.
"""

import html
import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser

NORMALIZATION_VERSION = 2
_URL = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_SPACE = re.compile(r"[^\S\n]+")
_CLOSING_TAG = re.compile(r"</([a-zA-Z][\w:-]*)\s*>")
_HTML_TAGS = frozenset(
    "a abbr address area article aside audio b base bdi bdo blockquote body br "
    "button canvas caption cite code col colgroup data datalist dd del details "
    "dfn dialog div dl dt em embed fieldset figcaption figure footer form h1 h2 "
    "h3 h4 h5 h6 head header hgroup hr html i iframe img input ins kbd label "
    "legend li link main map mark menu meta meter nav noscript object ol "
    "optgroup option output p picture pre progress q rp rt ruby s samp script "
    "search section select slot small source span strike strong style sub "
    "summary sup table tbody td template textarea tfoot th thead time title "
    "tr track tt u ul var video wbr font center".split()
)
_BLOCKS = frozenset(
    "address article aside blockquote br caption dd details div dl dt fieldset "
    "figcaption figure footer form h1 h2 h3 h4 h5 h6 header hgroup hr li main "
    "menu nav ol p pre section table tbody td tfoot th thead tr ul".split()
)
_HIDDEN = frozenset({"script", "style", "template"})
_BOOLEAN_ATTRIBUTES = frozenset(
    "allowfullscreen async autofocus autoplay checked controls default defer disabled "
    "formnovalidate hidden inert ismap itemscope loop multiple muted nomodule "
    "novalidate open playsinline readonly required reversed selected".split()
)
_FOOTER_LABELS = frozenset(
    {"privacy policy", "terms of service", "cookie policy", "california privacy notice"}
)
_PODCAST_FOOTER = re.compile(
    r"See Privacy Policy at\s+and California Privacy Notice at\s*\.?", re.IGNORECASE
)


@dataclass(frozen=True)
class CleanedText:
    text: str
    html_encountered: bool = False
    embedded_url_encountered: bool = False
    boilerplate_removed: bool = False


def _line(text: str) -> str:
    text = _SPACE.sub(" ", text).strip()
    return re.sub(r" +([,.;:!?，。！？；：)\]}])", r"\1", text)


class _TextReader(HTMLParser):
    def __init__(self, text: str):
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.hidden: list[str] = []
        self.anchor_start: int | None = None
        self.footer_links: set[str] = set()
        self.html_encountered = False
        self.paired_tags = {name.lower() for name in _CLOSING_TAG.findall(text)}

    def _is_markup(self, tag: str) -> bool:
        return tag in _HTML_TAGS or tag in self.paired_tags

    def handle_starttag(self, tag, attrs):
        if tag in _HIDDEN:
            self.hidden.append(tag)
        if self.hidden:
            self.html_encountered = True
            return
        ambiguous_comparison = (
            attrs
            and tag not in self.paired_tags
            and all(
                value is None and name not in _BOOLEAN_ATTRIBUTES
                for name, value in attrs
            )
        )
        if not self._is_markup(tag) or ambiguous_comparison:
            self.parts.append(self.get_starttag_text())
            return
        self.html_encountered = True
        self.parts.append("\n" if tag in _BLOCKS else " ")
        if tag == "a" and any(name == "href" and value for name, value in attrs):
            self.anchor_start = len(self.parts)

    def handle_startendtag(self, tag, attrs):
        if not self.hidden and not self._is_markup(tag):
            self.parts.append(self.get_starttag_text())
            return
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.hidden:
            if tag in _HIDDEN and tag in self.hidden:
                # A matching close also terminates malformed nested hidden tags.
                position = len(self.hidden) - 1
                while self.hidden[position] != tag:
                    position -= 1
                del self.hidden[position:]
                if not self.hidden:
                    self.parts.append(" ")
            return
        if not self._is_markup(tag):
            self.parts.append(f"</{tag}>")
            return
        self.html_encountered = True
        if tag == "a" and self.anchor_start is not None:
            label = _line("".join(self.parts[self.anchor_start :])).casefold()
            if label in _FOOTER_LABELS:
                self.footer_links.add(label)
            self.anchor_start = None
        self.parts.append("\n" if tag in _BLOCKS else " ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    def handle_entityref(self, name):
        self.handle_data(f"&{name};")

    def handle_charref(self, name):
        self.handle_data(f"&#{name};")

    def handle_comment(self, data):
        self.html_encountered = True
        if not self.hidden:
            self.parts.append(" ")

    def handle_decl(self, decl):
        self.html_encountered = True

    def close(self):
        # HTMLParser otherwise re-emits an unterminated comment as visible data
        # at EOF. Keep that buffered comment hidden, just like a closed comment.
        if self.rawdata.startswith("<!--"):
            self.html_encountered = True
            return
        super().close()


def _without_url(match: re.Match) -> str:
    url = match.group()
    stack: list[str] = []
    for index, character in enumerate(url):
        if character in "([{":
            stack.append(character)
        elif character in ")]}":
            if not stack or stack[-1] != {")": "(", "]": "[", "}": "{"}[character]:
                return " " + url[index:]
            stack.pop()
    # Keep prose punctuation, even when adjacent to a URL with no space.
    trimmed = url.rstrip(".,;:!?，。！？；：")
    return " " + url[len(trimmed) :]


def _marked_sections(text: str) -> str:
    """Unwrap CDATA; render unknown marked declarations as literal angle text.

    HTMLParser raises AssertionError for some unknown <![...]> declarations.
    A forward-only scan avoids both that failure and repeated regex backtracking.
    """
    parts = []
    position = 0
    while (start := text.find("<![", position)) >= 0:
        parts.append(text[position:start])
        if text.startswith("<![CDATA[", start):
            end = text.find("]]>", start + 9)
            if end < 0:
                parts.append(text[start + 9 :])
                position = len(text)
                break
            parts.append(text[start + 9 : end])
            position = end + 3
        else:
            parts.append("< ![")
            position = start + 3
    parts.append(text[position:])
    return "".join(parts).replace("<![", "< ![")


def clean_text(value: object, *, remove_boilerplate: bool = True) -> CleanedText:
    """Clean a string without coercing other objects or performing network I/O.

    Removal rules: (1) a whole-line bundle of two or more distinct footer labels
    separated by | or ·, each backed by an actual HTML link; (2) the exact podcast
    footer 'See Privacy Policy at URL and California Privacy Notice at URL.'
    with two visible HTTP(S) URLs. Titles can disable these footer rules.
    """
    if not isinstance(value, str) or not value.strip():
        return CleanedText("")
    text = value
    for _ in range(2):
        if "&" not in text:
            break
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    reader = None
    if "<" in text:
        reader = _TextReader(text)
        reader.feed(_marked_sections(text) if "<![" in text else text)
        reader.close()
        visible = "".join(reader.parts)
    else:
        visible = text
    visible = (
        unicodedata.normalize("NFC", visible).replace("\r\n", "\n").replace("\r", "\n")
    )
    lines = []
    removed = False
    for original_line in visible.split("\n"):
        line = _line(_URL.sub(_without_url, original_line))
        labels = [label.strip().casefold() for label in re.split(r"[|·]", line)]
        linked_footer = (
            reader is not None
            and len(set(labels)) >= 2
            and set(labels) <= reader.footer_links
        )
        podcast_footer = (
            len(_URL.findall(original_line)) == 2
            and _PODCAST_FOOTER.fullmatch(line) is not None
        )
        if remove_boilerplate and (linked_footer or podcast_footer):
            removed = True
            continue
        if line:
            lines.append(line)
    return CleanedText(
        text="\n".join(lines),
        html_encountered=reader is not None
        and (reader.html_encountered or "<![" in text),
        embedded_url_encountered=_URL.search(text) is not None,
        boilerplate_removed=removed,
    )
