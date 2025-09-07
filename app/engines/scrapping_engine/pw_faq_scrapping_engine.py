import logging
from logging_config import logger
from playwright.async_api import async_playwright
import aiohttp
from urllib.parse import urlparse
import re
from typing import Optional, Tuple, Dict


class PWFAQScrappingEngine:
    def __init__(self):
        self.logger = logger if logger is not None else logging.getLogger('ElxChatbot_Logger')
        self.selectors_to_remove = [
            "header", "footer", "nav", "aside", "dialog",
            ".modal", ".navbar", ".popup", ".subscribe",
            ".cookie", ".banner", ".overlay", "#header", "#footer", "#nav",
            ".advertisement", ".ads", ".social-media", ".share-buttons"
        ]

    def _analyze_content_legitimacy(self, text: str, html: str = "") -> Dict[str, any]:
        """
        Intelligently analyze if content is legitimate or blocked.
        Returns analysis with confidence scores.
        """
        text_lower = text.lower()
        html_lower = html.lower() if html else ""

        # Calculate content metrics
        word_count = len(text.split())
        char_count = len(text.strip())
        line_count = len([line for line in text.split('\n') if line.strip()])

        # Blocking indicators with confidence weights
        blocking_indicators = {
            # Strong blocking signals (high confidence)
            'password_protection': {
                'patterns': [
                    r'enter\s+store\s+using\s+password',
                    r'this\s+store\s+is\s+password\s+protected',
                    r'password\s+required\s+to\s+access',
                    r'enter\s+password\s+to\s+continue'
                ],
                'weight': 0.9
            },
            'access_denied': {
                'patterns': [
                    r'^access\s+denied$',
                    r'403\s+forbidden',
                    r'401\s+unauthorized',
                    r'you\s+don\'?t\s+have\s+permission'
                ],
                'weight': 0.9
            },
            'captcha_verification': {
                'patterns': [
                    r'please\s+complete\s+the\s+captcha\s+to\s+continue',
                    r'verify\s+you\s+are\s+not\s+a\s+robot',
                    r'security\s+verification\s+required',
                    r'prove\s+you\s+are\s+human'
                ],
                'weight': 0.85
            },
            'cloudflare_protection': {
                'patterns': [
                    r'checking\s+your\s+browser\s+before\s+accessing',
                    r'enable\s+javascript\s+and\s+cookies\s+to\s+continue',
                    r'please\s+wait\s+while\s+we\s+verify'
                ],
                'weight': 0.8
            },
            'rate_limiting': {
                'patterns': [
                    r'too\s+many\s+requests',
                    r'rate\s+limit\s+exceeded',
                    r'please\s+wait\s+and\s+try\s+again\s+later'
                ],
                'weight': 0.7
            }
        }

        # Calculate blocking score
        blocking_score = 0.0
        detected_blocks = []

        for block_type, config in blocking_indicators.items():
            for pattern in config['patterns']:
                if re.search(pattern, text_lower):
                    blocking_score += config['weight']
                    detected_blocks.append(block_type)
                    break  # Only count each block type once

        # Legitimacy indicators (positive signals)
        legitimacy_score = 0.0

        # Content quantity indicators
        if word_count > 100:
            legitimacy_score += 0.3
        if word_count > 500:
            legitimacy_score += 0.2
        if line_count > 10:
            legitimacy_score += 0.2

        # Content diversity indicators
        sentences = re.split(r'[.!?]+', text)
        avg_sentence_length = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
        if avg_sentence_length > 5:  # Well-formed sentences
            legitimacy_score += 0.3

        # Check for structured content
        if any(indicator in text_lower for indicator in [
            'about', 'contact', 'help', 'faq', 'support', 'product', 'service',
            'price', 'description', 'features', 'benefits', 'how to', 'guide'
        ]):
            legitimacy_score += 0.4

        # Check for navigation/menu content vs actual content
        short_phrases = [phrase.strip() for phrase in text.split('\n') if len(phrase.strip()) < 50]
        if len(short_phrases) / max(line_count, 1) > 0.8:  # Mostly short phrases = likely menu
            legitimacy_score -= 0.3

        # HTML structure analysis if available
        if html:
            # Presence of content-rich elements
            content_elements = ['article', 'main', 'section', 'div class="content"', 'div class="post"']
            if any(element in html_lower for element in content_elements):
                legitimacy_score += 0.2

            # Check for forms (could indicate interactive content)
            if '<form' in html_lower and 'password' not in html_lower:
                legitimacy_score += 0.1

        # Final decision logic
        is_legitimate = True
        confidence = 0.5
        reason = "content_appears_legitimate"

        if blocking_score > 0.7:
            is_legitimate = False
            confidence = min(0.9, blocking_score)
            reason = f"blocked_content_detected: {', '.join(detected_blocks)}"
        elif blocking_score > 0.4 and legitimacy_score < 0.3:
            is_legitimate = False
            confidence = 0.6
            reason = "likely_blocked_insufficient_legitimate_content"
        elif legitimacy_score < 0.2 and word_count < 50:
            is_legitimate = False
            confidence = 0.7
            reason = "insufficient_content"
        else:
            confidence = min(0.9, legitimacy_score + (1 - blocking_score))

        return {
            'is_legitimate': is_legitimate,
            'confidence': confidence,
            'reason': reason,
            'blocking_score': blocking_score,
            'legitimacy_score': legitimacy_score,
            'word_count': word_count,
            'detected_blocks': detected_blocks
        }

    def _extract_meaningful_content(self, text: str) -> str:
        """
        Clean and extract only meaningful content from text.
        """
        if not text:
            return ""

        lines = text.split('\n')
        meaningful_lines = []

        # Filter out common noise
        noise_patterns = [
            r'^(home|about|contact|login|register|search)$',
            r'^\s*menu\s*$',
            r'^\s*navigation\s*$',
            r'^(facebook|twitter|instagram|youtube|linkedin)$',
            r'^\s*cookies?\s*$',
            r'^\s*privacy\s*$',
            r'^\s*terms\s*$',
            r'^\s*\d+\s*$',  # Just numbers
            r'^\s*[^\w\s]*\s*$',  # Just symbols
        ]

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Skip noise
            is_noise = any(re.match(pattern, line.lower()) for pattern in noise_patterns)
            if is_noise:
                continue

            # Keep substantial lines
            if len(line) > 3 and len(line.split()) > 1:
                meaningful_lines.append(line)

        return '\n'.join(meaningful_lines)

    async def fetch_clean_text(self, url: str) -> Optional[str]:
        """
        Intelligently extracts cleaned text content from a URL with automatic legitimacy detection.
        """
        try:
            # Step 1: Quick pre-check with aiohttp
            async with aiohttp.ClientSession() as session:
                try:
                    headers = {
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
                    }

                    async with session.get(url, timeout=15, headers=headers) as response:
                        if response.status == 404:
                            self.logger.warning(f"[Pre-check] Page not found: {url}")
                            return None

                        if response.status >= 500:
                            self.logger.warning(f"[Pre-check] Server error {response.status}: {url}")
                            return None

                        # Get initial content for quick analysis
                        initial_content = await response.text()
                        initial_analysis = self._analyze_content_legitimacy(initial_content[:2000])

                        # If highly confident it's blocked, skip Playwright
                        if not initial_analysis['is_legitimate'] and initial_analysis['confidence'] > 0.8:
                            self.logger.warning(
                                f"[Pre-check] High confidence blocking detected: {url} - {initial_analysis['reason']}")
                            return None

                except Exception as e:
                    self.logger.info(f"[Pre-check] HTTP request failed, trying with Playwright: {url}")
                    # Continue to Playwright

            # Step 2: Full extraction with Playwright
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                try:
                    context = await browser.new_context(
                        user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                        viewport={'width': 1920, 'height': 1080}
                    )
                    page = await context.new_page()

                    # Navigate with retry logic
                    response = await page.goto(url, timeout=30000, wait_until='domcontentloaded')

                    if response and response.status >= 400:
                        self.logger.warning(f"[Playwright] HTTP {response.status} for {url}")
                        if response.status == 404:
                            return None

                    # Wait for dynamic content
                    try:
                        await page.wait_for_timeout(2000)
                        # Try to wait for main content to load
                        await page.wait_for_selector('body', timeout=5000)
                    except:
                        pass  # Continue anyway

                    # Get both HTML and text for analysis
                    page_html = await page.content()

                    # Enhanced content extraction
                    js_script = f'''() => {{
                        // Remove unwanted elements
                        const selectorsToRemove = {self.selectors_to_remove};
                        selectorsToRemove.forEach(selector => {{
                            try {{
                                document.querySelectorAll(selector).forEach(el => el.remove());
                            }} catch(e) {{
                                // Ignore selector errors
                            }}
                        }});

                        // Try to find main content areas
                        const contentSelectors = [
                            'main', 'article', '.content', '.post', '.entry-content',
                            '#content', '#main', '.main-content', '[role="main"]'
                        ];

                        let mainContent = null;
                        for (const selector of contentSelectors) {{
                            const element = document.querySelector(selector);
                            if (element && element.innerText.trim().length > 100) {{
                                mainContent = element;
                                break;
                            }}
                        }}

                        // If no main content found, use body
                        const sourceElement = mainContent || document.body;

                        // Get text with basic formatting preservation
                        const getTextContent = (element) => {{
                            let text = '';
                            const walker = document.createTreeWalker(
                                element,
                                NodeFilter.SHOW_TEXT,
                                {{
                                    acceptNode: function(node) {{
                                        const parent = node.parentNode;
                                        if (!parent) return NodeFilter.FILTER_REJECT;

                                        // Skip script and style
                                        if (parent.tagName === 'SCRIPT' || parent.tagName === 'STYLE') {{
                                            return NodeFilter.FILTER_REJECT;
                                        }}

                                        // Skip hidden elements
                                        try {{
                                            const style = window.getComputedStyle(parent);
                                            if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {{
                                                return NodeFilter.FILTER_REJECT;
                                            }}
                                        }} catch(e) {{
                                            // Continue if getComputedStyle fails
                                        }}

                                        return NodeFilter.FILTER_ACCEPT;
                                    }}
                                }}
                            );

                            let node;
                            while (node = walker.nextNode()) {{
                                const nodeText = node.textContent.trim();
                                if (nodeText.length > 0) {{
                                    text += nodeText + ' ';
                                }}
                            }}

                            return text.trim();
                        }};

                        return getTextContent(sourceElement);
                    }}'''

                    extracted_text = await page.evaluate(js_script)

                    # Intelligent content analysis
                    analysis = self._analyze_content_legitimacy(extracted_text, page_html)

                    self.logger.debug(f"[Content Analysis] URL: {url}")
                    self.logger.debug(
                        f"[Content Analysis] Legitimate: {analysis['is_legitimate']} (confidence: {analysis['confidence']:.2f})")
                    self.logger.debug(f"[Content Analysis] Reason: {analysis['reason']}")
                    self.logger.debug(f"[Content Analysis] Word count: {analysis['word_count']}")

                    if not analysis['is_legitimate']:
                        if analysis['confidence'] > 0.6:
                            self.logger.warning(f"[Playwright] Content rejected: {url} - {analysis['reason']}")
                            return None
                        else:
                            self.logger.info(f"[Playwright] Low confidence rejection, proceeding: {url}")

                    # Extract and clean meaningful content
                    meaningful_content = self._extract_meaningful_content(extracted_text)

                    if not meaningful_content or len(meaningful_content.strip()) < 50:
                        self.logger.warning(f"[Playwright] Insufficient meaningful content: {url}")
                        return None

                    self.logger.info(f"[Success] Extracted {len(meaningful_content)} characters from {url}")
                    return meaningful_content.strip()

                finally:
                    await browser.close()

        except Exception as e:
            self.logger.error(f"[Extraction Error] Failed to extract from {url}: {str(e)}", exc_info=True)
            return None

    async def analyze_url_content(self, url: str) -> Dict:
        """
        Processes the given URL and returns text content with intelligent analysis metadata.
        """
        try:
            if not url.startswith(('http://', 'https://')):
                raise ValueError("URL must start with http:// or https://")

            text_content = await self.fetch_clean_text(url)

            if not text_content:
                return {
                    "url": url,
                    "text_content": None,
                    "status": "failure",
                    "error_message": "No legitimate content could be extracted (blocked, protected, or insufficient content)."
                }

            return {
                "url": url,
                "text_content": text_content,
                "status": "success",
                "content_length": len(text_content),
                "word_count": len(text_content.split()),
                "extraction_method": "intelligent_auto_detection"
            }

        except ValueError as ve:
            self.logger.warning(f"[Validation Error] {ve}")
            return {
                "url": url,
                "text_content": None,
                "status": "error",
                "error_message": str(ve)
            }

        except Exception as e:
            self.logger.error(f"[Process Error] Failed to analyze {url}: {str(e)}", exc_info=True)
            return {
                "url": url,
                "text_content": None,
                "status": "error",
                "error_message": str(e)
            }