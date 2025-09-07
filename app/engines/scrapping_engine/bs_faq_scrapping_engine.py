import json
import logging
import pandas as pd
import requests
from bs4 import BeautifulSoup
from typing import Type, List, Dict, Union
import re

from logging_config import logger


class BSFAQScrappingEngine:
    def __init__(self):
        self.logger = logger if not logger is None else logging.getLogger('ElxChatbot_Logger')
        self.relevant_tags = [
            'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li',
            'tr', 'th', 'td', 'dl', 'dt', 'dd', 'article'
        ]
        self.question_patterns = [
            r"^Who.*\?$",
            r"^What.*\?$",
            r"^Where.*\?$",
            r"^When.*\?$",
            r"^Why.*\?$",
            r"^How.*\?$",
            r"^.*\?$"  # Any sentence ending with question mark
        ]
        self.combined_pattern = re.compile("|".join(self.question_patterns))

    def scrape_website(self, url):
        """
                Scrapes content from the given URL.

                Args:
                    url (str): The URL to scrape

                Returns:
                    List[str]: List of extracted content
                """
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')

            # Find main content area
            main_content = (
                    soup.find('main') or
                    soup.find('article') or
                    soup.find('div', {'class': ['content', 'main', 'article']}) or
                    soup.body
            )

            if not main_content:
                return []

            content = []
            for element in main_content.find_all(self.relevant_tags, recursive=True):
                # Skip nested elements to avoid duplication
                if element.parent and element.parent.name in self.relevant_tags:
                    continue

                text = element.get_text(strip=True)
                if text:  # Only append non-empty strings
                    content.append(text)

            return content

        except Exception as e:
            print(f"Error scraping {url}: {str(e)}")
            return []

    def extract_qa_pairs(self, content: List[str]) -> List[Dict[str, str]]:
        """
        Extracts Q&A pairs from content using multiple methods.

        Args:
            content (List[str]): List of scraped content.

        Returns:
            List[Dict[str, str]]: List of Q&A pairs.
        """
        try:
            qa_pairs = []
            matched_indices = set()  # Tracks indices of lines processed as Q&A

            # Method 1: Extract explicit Q&A pairs
            content_text = "\n".join(content)
            explicit_qa = re.findall(r"Q:\s*(.*?)\n(.*?)(?=\nQ:|\Z)", content_text, re.DOTALL)
            for q, a in explicit_qa:
                qa_pairs.append({
                    "question": q.strip(),
                    "answer": a.strip()
                })

            # Method 2: Find implicit Q&A pairs (based on patterns)
            if not explicit_qa:  # Only process implicit pairs if no explicit Q&A found
                for i, line in enumerate(content):
                    if self.combined_pattern.match(line):  # Check if line matches a question pattern
                        matched_indices.add(i)
                        answer = []
                        j = i + 1
                        while j < len(content) and not self.combined_pattern.match(content[j]):
                            if content[j].strip():
                                answer.append(content[j].strip())
                                matched_indices.add(j)
                            j += 1
                        qa_pairs.append({
                            "question": line.strip(),
                            "answer": " ".join(answer).strip()
                        })

            # Method 3: Add all unmatched content as a single answer
            unmatched_data = [
                line.strip() for i, line in enumerate(content)
                if i not in matched_indices and line.strip()
            ]
            if unmatched_data:
                qa_pairs.append({
                    "question": "",
                    "answer": " ".join(unmatched_data)
                })

            return qa_pairs
        except Exception as e:
            self.logger.error(f"Error scraping : {str(e)}")
            return []

    def scrape_and_process(self, url: str, output_format: str = 'json') -> Union[str, List[Dict[str, str]]]:
        """
        Main method to scrape website and extract Q&A pairs.

        Args:
            url (str): The URL to scrape
            output_format (str): Desired output format ('json' or 'dict')

        Returns:
            Union[str, List[Dict[str, str]]]: Processed Q&A pairs in requested format
        """
        content = self.scrape_website(url)
        print(f"**** this is the contexnt \n {content}")
        qa_pairs = self.extract_qa_pairs(content)

        print(f"**** qa pairs: {qa_pairs}")
        if output_format.lower() == 'json':
            return json.dumps(qa_pairs, indent=2)
        return qa_pairs

    def __convert_json_to_dataframe(self, json_data):
        self.logger.info(f"Converting json data to dataframe")
        try:
            df = pd.DataFrame(json_data)
            return df
        except Exception as e:
            self.logger.error(f"Exception while converting json data to dataframe: {e}")

    def __clean_data(self, data: str):
        self.logger.info(f"Cleaning data")
        try:
            return ""
        except Exception as e:
            self.logger.error(f"Exception while cleaning data: {e}")
            return ""
