import re
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import PyPDF2
import docx
import string

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt_tab', quiet=True)

class text_extraction:
    @staticmethod
    def extract_text(file_path, file_extension):
        """Extract text from PDF, DOCX, or TXT files"""
        if file_extension == 'pdf':
            return text_extraction._extract_from_pdf(file_path)
        elif file_extension == 'docx':
            return text_extraction._extract_from_docx(file_path)
        elif file_extension == 'txt':
            return text_extraction._extract_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
    
    @staticmethod
    def _extract_from_pdf(file_path):
        """Extract text from PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text.strip()
        except Exception as e:
            raise Exception(f"Error extracting PDF text: {str(e)}")
    
    @staticmethod
    def _extract_from_docx(file_path):
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text.strip()
        except Exception as e:
            raise Exception(f"Error extracting DOCX text: {str(e)}")
    
    @staticmethod
    def _extract_from_txt(file_path):
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except UnicodeDecodeError:
            # Try different encoding
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read().strip()

class preprocessing:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    @staticmethod
    def clean_text(text):
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\;\:\-\$\%\(\)]', '', text)
        
        # Remove multiple newlines
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text.strip()
    
    @staticmethod
    def get_sentences(text):
        """Split text into sentences"""
        try:
            sentences = sent_tokenize(text)
            return [s.strip() for s in sentences if len(s.strip()) > 10]
        except:
            # Fallback to simple splitting
            sentences = re.split(r'[.!?]+', text)
            return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    @staticmethod
    def preprocess_for_summary(text):
        """Advanced preprocessing for summarization"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()

class summarizer:
    @staticmethod
    def summarize(text, sentences, num_sentences=5):
        """Extractive summarization using frequency-based approach"""
        if not sentences or len(sentences) == 0:
            return "No content to summarize."
        
        # For very short texts, return the original
        if len(sentences) <= num_sentences:
            return " ".join(sentences)
        
        # Preprocess text for word frequency
        clean_text = preprocessing.preprocess_for_summary(text)
        
        # Calculate word frequencies
        word_frequencies = {}
        for word in clean_text.split():
            if word not in word_frequencies:
                word_frequencies[word] = 1
            else:
                word_frequencies[word] += 1
        
        # Normalize frequencies
        if word_frequencies:
            max_frequency = max(word_frequencies.values())
            for word in word_frequencies.keys():
                word_frequencies[word] = word_frequencies[word] / max_frequency
        
        # Calculate sentence scores
        sentence_scores = {}
        for i, sentence in enumerate(sentences):
            sentence_clean = preprocessing.preprocess_for_summary(sentence)
            for word in sentence_clean.split():
                if word in word_frequencies:
                    if i not in sentence_scores:
                        sentence_scores[i] = word_frequencies[word]
                    else:
                        sentence_scores[i] += word_frequencies[word]
        
        # Get top sentences
        if not sentence_scores:
            # Fallback: return first few sentences
            return " ".join(sentences[:min(num_sentences, len(sentences))])
        
        top_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)[:num_sentences]
        top_sentences = sorted(top_sentences, key=lambda x: x[0])
        
        # Generate summary
        summary = " ".join([sentences[idx] for idx, _ in top_sentences])
        
        return summary

class risk_analysis:
    # Legal clause patterns
    CLAUSE_PATTERNS = {
        'liability': [
            r'(?i)liability',
            r'(?i)indemnification',
            r'(?i)hold harmless',
            r'(?i)damages'
        ],
        'termination': [
            r'(?i)termination',
            r'(?i)terminate',
            r'(?i)cancellation',
            r'(?i)cancel'
        ],
        'confidentiality': [
            r'(?i)confidential',
            r'(?i)non-disclosure',
            r'(?i)proprietary',
            r'(?i)trade secret'
        ],
        'payment': [
            r'(?i)payment',
            r'(?i)compensation',
            r'(?i)fee',
            r'(?i)invoice',
            r'\$\s*\d+(?:,\d{3})*(?:\.\d{2})?'
        ],
        'governing_law': [
            r'(?i)governing law',
            r'(?i)jurisdiction',
            r'(?i)venue',
            r'(?i)choice of law'
        ],
        'force_majeure': [
            r'(?i)force majeure',
            r'(?i)act of god',
            r'(?i)beyond reasonable control'
        ],
        'warranty': [
            r'(?i)warrant',
            r'(?i)guarantee',
            r'(?i)representation'
        ]
    }
    
    @staticmethod
    def detect_clauses(text):
        """Detect legal clauses in the document"""
        detected_clauses = {}
        
        for clause_type, patterns in risk_analysis.CLAUSE_PATTERNS.items():
            found = []
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    # Get surrounding context (50 chars before and after)
                    start = max(0, match.start() - 50)
                    end = min(len(text), match.end() + 50)
                    context = text[start:end].strip()
                    
                    # Clean up context
                    context = re.sub(r'\s+', ' ', context)
                    
                    found.append({
                        'matched_term': match.group(),
                        'context': f"...{context}..."
                    })
            
            if found:
                detected_clauses[clause_type] = found
        
        return detected_clauses
    
    @staticmethod
    def analyze_risk(clauses, text):
        """Analyze risk based on detected clauses"""
        risk_score = 0
        risk_factors = []
        
        # Check for missing important clauses
        important_clauses = ['liability', 'termination', 'confidentiality', 'payment']
        for clause in important_clauses:
            if clause not in clauses:
                risk_factors.append(f"Missing {clause} clause")
                risk_score += 2
        
        # Check for high-risk terms
        high_risk_patterns = [
            (r'(?i)unlimited liability', 'Unlimited liability clause present'),
            (r'(?i)no liability|not liable', 'Potential liability exclusion'),
            (r'(?i)indemnify.*all losses', 'Broad indemnification'),
            (r'(?i)penalty', 'Penalty clause present'),
            (r'(?i)interest.*\d+%', 'High interest rate detected')
        ]
        
        for pattern, factor in high_risk_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                risk_factors.append(factor)
                risk_score += 3
        
        # Check document length (very short documents might be incomplete)
        word_count = len(text.split())
        if word_count < 100:
            risk_factors.append("Document appears to be very short")
            risk_score += 1
        elif word_count > 10000:
            risk_factors.append("Document is very long - careful review recommended")
            risk_score += 1
        
        # Determine risk level
        if risk_score >= 8:
            risk_level = "High"
        elif risk_score >= 4:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return {
            'risk_level': risk_level,
            'risk_score': risk_score,
            'risk_factors': risk_factors[:5],  # Limit to top 5 factors
            'word_count': word_count
        }