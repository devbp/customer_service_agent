"""Find every page of a website and read its text, for the knowledge base.

    loader = WebsiteLoader("https://help.example.com/docs/")
    urls = loader.discover()          # step 1: list the pages (shown to the admin first)
    pages = loader.load(urls)         # step 2: download each page's text -> Documents

Which pages count as "the website":
- same host as the start link, and under the start link's folder: starting at
  https://example.com/docs/ takes /docs/... but not /blog/...
- HTML pages only (no images, PDFs, zips ...), and only those robots.txt allows.

discover() uses the site's sitemap.xml when it has one (fast: no page downloads) and
otherwise follows links from the start page, breadth first, up to max_pages.

Zendesk help centres (links like https://help.example.com/hc/en-gb/sections/123-Shipping)
are read through Zendesk's public Help Center API instead: their HTML pages are often
behind a bot check, and the articles live outside the link's folder. The link decides
which articles: an article link -> that article, a section or category -> its articles,
/hc/<locale> -> every article in that language.
"""

import hashlib
import re
import ssl
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
import truststore
from bs4 import BeautifulSoup
from langchain_core.documents import Document

DEFAULT_MAX_PAGES = 200
USER_AGENT = "SupportKB/1.0 (knowledge-base crawler)"
# Links to these are files, not pages.
SKIP_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".zip", ".gz", ".mp4",
    ".mp3", ".css", ".js", ".json", ".xml", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
)
# Page parts that are navigation or code, not content.
NOISE_TAGS = ["script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe"]
# Elements that start a new line of text.
BLOCK_TAGS = [
    "p", "div", "section", "article", "main", "li", "ul", "ol", "dl", "dt", "dd", "table", "tr",
    "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "hr",
]
# Answers that mean "you may not download this" (bot protection, rate limits).
BLOCKED_STATUSES = (401, 403, 429, 503)
# Zendesk help-centre links: /hc[/locale][/sections|categories|articles/<id>-slug]
ZENDESK_PATH = re.compile(
    r"^/hc(?:/(?P<locale>[a-z]{2}(?:-[a-z0-9]+)?)(?=/|$))?(?:/(?P<kind>sections|categories|articles)/(?P<id>\d+))?",
    re.IGNORECASE,
)


class WebsiteLoader:
    """Discovers the pages of one website and turns them into Documents (one per page)."""

    def __init__(self, start_url: str, max_pages: int = DEFAULT_MAX_PAGES, delay: float = 0.2, timeout: float = 15):
        start_url = start_url.strip()
        if "://" not in start_url:
            start_url = "https://" + start_url
        parsed = urlparse(start_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Not a web address: {start_url}")
        self.start_url = self._normalize(start_url)
        self.host = parsed.netloc.lower()
        # Folder of the start link: /docs/page.html -> /docs/
        path = parsed.path or "/"
        self.path_prefix = path if path.endswith("/") else path.rsplit("/", 1)[0] + "/"
        self.max_pages = max_pages
        self.delay = delay
        self.client = httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
            # The OS certificate store, as elsewhere in this project (works behind proxies).
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        )
        self._html: dict[str, str] = {}  # pages already downloaded while discovering
        self._articles: dict[str, tuple[str, str]] = {}  # Zendesk: url -> (title, body HTML)
        self.zendesk = ZENDESK_PATH.match(parsed.path or "")
        self.blocked = 0  # downloads the site refused (e.g. a bot check)
        self._robots = self._load_robots()

    @property
    def name(self) -> str:
        """Short name for the site, e.g. 'help.example.com/docs'."""
        if self.zendesk:  # the section/category itself, so two sections stay two sources
            return (self.host + urlparse(self.start_url).path).rstrip("/")
        return (self.host + self.path_prefix).rstrip("/")

    # --- URL helpers ---

    @staticmethod
    def _normalize(url: str) -> str:
        url, _fragment = urldefrag(url)
        parsed = urlparse(url)
        return parsed._replace(netloc=parsed.netloc.lower(), path=parsed.path or "/").geturl()

    def in_scope(self, url: str) -> bool:
        parsed = urlparse(url)
        return (
            parsed.scheme in ("http", "https")
            and parsed.netloc.lower() == self.host
            and (parsed.path or "/").startswith(self.path_prefix)
            and not parsed.path.lower().endswith(SKIP_EXTENSIONS)
            and self._robots.can_fetch(USER_AGENT, url)
        )

    def _load_robots(self) -> RobotFileParser:
        robots = RobotFileParser()
        try:
            response = self.client.get(f"{urlparse(self.start_url).scheme}://{self.host}/robots.txt")
            robots.parse(response.text.splitlines() if response.status_code == 200 else [])
        except httpx.HTTPError:
            robots.parse([])  # no robots.txt: everything allowed
        return robots

    def _get(self, url: str) -> httpx.Response | None:
        try:
            response = self.client.get(url)
        except httpx.HTTPError:
            return None
        time.sleep(self.delay)  # be polite to the server
        if response.status_code in BLOCKED_STATUSES:
            self.blocked += 1
        return response if response.status_code == 200 else None

    # --- Step 1: discover the pages ---

    def discover(self, progress: Callable[[int, str], None] | None = None) -> list[str]:
        """URLs of the site's pages (at most max_pages). progress(count, url) is called as
        pages are found, for a progress display."""
        self.blocked = 0
        if self.zendesk:
            urls = self._from_zendesk(progress)
            if urls is not None:  # None: no Help Center API there, read it as a normal site
                return urls
        urls = self._from_sitemaps()
        if urls:
            if self.start_url not in urls:
                urls.insert(0, self.start_url)  # sitemaps sometimes leave out the start page
            return urls[: self.max_pages]
        return self._crawl(progress)

    def _from_zendesk(self, progress: Callable[[int, str], None] | None) -> list[str] | None:
        """Article URLs from Zendesk's public Help Center API, keeping each article's text
        for load(). None when the site has no such API."""
        locale, kind, item_id = self.zendesk.group("locale", "kind", "id")
        base = f"{urlparse(self.start_url).scheme}://{self.host}/api/v2/help_center/"
        if locale:
            base += f"{locale.lower()}/"
        if kind == "articles":
            next_url = f"{base}articles/{item_id}.json"
        elif kind:  # sections or categories
            next_url = f"{base}{kind.lower()}/{item_id}/articles.json?per_page=100"
        else:
            next_url = f"{base}articles.json?per_page=100"

        found: list[str] = []
        first = True
        while next_url and len(found) < self.max_pages:
            response = self._get(next_url)
            if response is None or "json" not in response.headers.get("content-type", ""):
                return None if first else found
            first = False
            data = response.json()
            articles = data.get("articles") or ([data["article"]] if data.get("article") else [])
            for article in articles:
                url = self._normalize(article.get("html_url") or "")
                if article.get("draft") or not url or url in self._articles:
                    continue
                if not self._robots.can_fetch(USER_AGENT, url):
                    continue
                self._articles[url] = (article.get("title") or "", article.get("body") or "")
                found.append(url)
                if progress:
                    progress(len(found), url)
                if len(found) >= self.max_pages:
                    break
            next_url = data.get("next_page")
        return found

    def _from_sitemaps(self) -> list[str]:
        root = f"{urlparse(self.start_url).scheme}://{self.host}"
        to_read = list(self._robots.site_maps() or []) or [f"{root}/sitemap.xml"]
        seen_maps: set[str] = set()
        found: list[str] = []
        while to_read and len(seen_maps) < 20 and len(found) < self.max_pages:
            sitemap_url = to_read.pop(0)
            if sitemap_url in seen_maps:
                continue
            seen_maps.add(sitemap_url)
            response = self._get(sitemap_url)
            if response is None:
                continue
            try:
                tree = ET.fromstring(response.content)
            except ET.ParseError:
                continue
            for element in tree.iter():
                if not element.tag.endswith("loc") or not element.text:
                    continue
                loc = self._normalize(element.text.strip())
                if tree.tag.endswith("sitemapindex"):
                    to_read.append(loc)  # a sitemap of sitemaps
                elif self.in_scope(loc) and loc not in found:
                    found.append(loc)
        return found

    def _crawl(self, progress: Callable[[int, str], None] | None) -> list[str]:
        """Follow links breadth first from the start page; keeps the HTML for load()."""
        queue, seen, pages = [self.start_url], {self.start_url}, []
        contents: set[str] = set()  # /docs/ and /docs/index.html are often the same page
        while queue and len(pages) < self.max_pages:
            url = queue.pop(0)
            response = self._get(url)
            if response is None or "html" not in response.headers.get("content-type", ""):
                continue
            final_url = self._normalize(str(response.url))  # after redirects
            if final_url != url and (final_url in self._html or not self.in_scope(final_url)):
                continue
            digest = hashlib.sha256(response.content).hexdigest()
            if digest in contents:
                continue
            contents.add(digest)
            self._html[final_url] = response.text
            pages.append(final_url)
            if progress:
                progress(len(pages), final_url)
            for link in BeautifulSoup(response.text, "html.parser").find_all("a", href=True):
                target = self._normalize(urljoin(final_url, link["href"]))
                if target not in seen and self.in_scope(target):
                    seen.add(target)
                    queue.append(target)
        return pages

    # --- Step 2: read the pages ---

    @staticmethod
    def extract_text(html: str) -> tuple[str, str]:
        """(title, readable text) of an HTML page, without menus, headers, footers or scripts."""
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else ""
        for tag in soup(NOISE_TAGS):
            tag.decompose()
        body = soup.find("main") or soup.find("article") or soup.body or soup
        # Line breaks only after block elements, so links and bold text stay in their sentence.
        for tag in body.find_all("br"):
            tag.replace_with("\n")
        for tag in body.find_all(BLOCK_TAGS):
            tag.append("\n")
        lines = (" ".join(line.split()) for line in body.get_text().splitlines())
        return title, "\n".join(line for line in lines if line)

    def load(self, urls: list[str], progress: Callable[[int, str], None] | None = None) -> list[Document]:
        """One Document per page that has text. metadata: url, title.
        progress(done, url) is called after each page."""
        docs, texts = [], set()
        self.blocked = 0
        for done, url in enumerate(urls, start=1):
            if url in self._articles:  # Zendesk article: text came with the API answer
                title, body = self._articles[url]
                text = self.extract_text(body)[1]
                if text and text not in texts:
                    texts.add(text)
                    docs.append(Document(page_content=text, metadata={"url": url, "title": title}))
                if progress:
                    progress(done, url)
                continue
            html = self._html.get(url)
            if html is None:
                response = self._get(url)
                if response is not None and "html" in response.headers.get("content-type", ""):
                    html = response.text
            if html:
                title, text = self.extract_text(html)
                if text and text not in texts:  # skip duplicate pages
                    texts.add(text)
                    docs.append(Document(page_content=text, metadata={"url": url, "title": title}))
            if progress:
                progress(done, url)
        return docs

    def close(self) -> None:
        self.client.close()
