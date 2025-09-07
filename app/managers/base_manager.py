import re
import unicodedata
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


class BaseManager:
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))

            # Ensure additional required NLTK downloads
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')

        self.lemmatizer = WordNetLemmatizer()

    def expand_synonyms(self, text: str) -> str:
        """Expands text with synonyms to improve search relevance."""
        words = text.split()
        expanded_text = []

        for word in words:
            synonyms = set()
            for syn in wordnet.synsets(word):
                for lemma in syn.lemmas():
                    synonyms.add(lemma.name().replace('_', ' '))

            best_synonym = min(synonyms, key=len) if synonyms else word
            expanded_text.append(best_synonym)

        return ' '.join(expanded_text)

    def remove_html_tags(self, text: str) -> str:
        """Removes HTML tags from a text using BeautifulSoup."""
        if not isinstance(text, str):
            return str(text)

        text = text.strip()
        soup = BeautifulSoup(text, "lxml")
        return soup.get_text(strip=True) if soup else ""

    def normalize_text(self, text: str) -> str:
        """Lowercases, removes accents, special characters, and extra spaces."""
        if not isinstance(text, str):
            return str(text)

        text = text.lower()
        text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def remove_stop_words(self, text: str) -> str:
        """Removes stopwords while ensuring keywords are retained."""
        if not isinstance(text, str):
            return str(text)

        words = word_tokenize(text)
        filtered_words = [self.lemmatizer.lemmatize(word) for word in words if word.lower() not in self.stop_words]
        return ' '.join(filtered_words)

    def safe_get(self, row, key, default_type:any=str):
        """
        Safely get a value from a dictionary with the appropriate type-based default.

        Args:
            row (dict): Source dictionary containing a data
            key (str): The dictionary key to look up
            default_type (type): Python type to use for default value if the key is missing
                Supported types: str, int, float, bool, list, dict

        Returns:
            Value of the appropriate type or type-specific default if missing
        """
        value = row.get(key)

        # If value exists, return it
        if value is not None:
            return value

        # Value is missing, return the type-appropriate default
        if default_type == str:
            return ""
        elif default_type == "float_str":
            return "0.0"
        elif default_type == "float_range_str":
            return "0.0-0.0"
        elif default_type == int:
            return 0
        elif default_type == float:
            return 0.0
        elif default_type == bool:
            return False
        elif default_type == list:
            return []
        elif default_type == dict:
            return {}
        else:
            # For unsupported types, return None or a reasonable default
            return None