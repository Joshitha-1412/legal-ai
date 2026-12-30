from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import PyPDF2
import docx
import tempfile
import json
from datetime import datetime
import difflib
import re
import webbrowser
import threading
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from llm_service import LLMService, GEMINI_MODELS
from ml_models import LegalMLEngine

app = Flask(__name__)
CORS(app)

# Configure Gemini API via environment variable (.env supported)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
llm_service = LLMService(gemini_api_key=GEMINI_API_KEY, default_model="gemini-helium")
ml_engine = LegalMLEngine()

# Available current models (legacy 1.5/2.5 models removed)
MODELS = {model_id: model_id for model_id in GEMINI_MODELS}

# Knowledge Graph storage
knowledge_graph = {
    "entities": {},
    "relations": []
}

class DocumentProcessor:
    @staticmethod
    def extract_text_from_pdf(file_path):
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            print(f"PDF extraction error: {e}")
        return text
    
    @staticmethod
    def extract_text_from_docx(file_path):
        text = ""
        try:
            doc = docx.Document(file_path)
            for paragraph in doc.paragraphs:
                if paragraph.text:
                    text += paragraph.text + "\n"
        except Exception as e:
            print(f"DOCX extraction error: {e}")
        return text
    
    @staticmethod
    def extract_text_from_txt(file_path):
        text = ""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    text = file.read()
            except Exception as e:
                print(f"TXT extraction error: {e}")
        return text

class ChatBot:
    def __init__(self):
        self.conversation_history = []
        
    def get_response(self, prompt, model_name="gemini-helium", context=""):
        full_prompt = f"""Context: {context if context else 'No specific context'}
            
Previous conversation: {self.conversation_history[-5:] if self.conversation_history else 'No previous conversation'}
            
User query: {prompt}
            
Please provide a helpful response considering the context and conversation history."""
        resp = llm_service.generate(full_prompt, model=model_name)
        text = resp.get("text") if resp.get("success") else ml_engine.extractive_summary(context or prompt)
        self.conversation_history.append({
            "user": prompt,
            "assistant": text,
            "model": resp.get("model"),
            "timestamp": datetime.now().isoformat()
        })
        return text
    
    def detect_semantic_errors(self, text, model_name="gemini-helium"):
        prompt = f"""Analyze the following text for semantic errors, logical inconsistencies, and contextual problems:

{text}

Please provide:
1. List of semantic errors found
2. Logical inconsistencies
3. Contextual problems
4. Suggestions for improvement
            
Format your response in a clear, structured way."""
        resp = llm_service.generate(prompt, model=model_name)
        if resp.get("success"):
            return resp["text"]
        risk = ml_engine.predict_risk(text)
        return json.dumps(risk, indent=2)
    
    def expand_content(self, text, expansion_type, model_name="gemini-helium"):
        expansion_prompts = {
            "elaborate": f"Elaborate on the following content with more details and examples:\n\n{text}",
            "examples": f"Add relevant examples to this content:\n\n{text}",
            "explain": f"Provide a detailed explanation of this content:\n\n{text}",
            "summarize": f"Create a comprehensive summary of this content:\n\n{text}"
        }
        prompt = expansion_prompts.get(expansion_type, expansion_prompts["elaborate"])
        resp = llm_service.generate(prompt, model=model_name)
        return resp["text"] if resp.get("success") else ml_engine.extractive_summary(text)
    
    def check_plagiarism(self, text, reference_texts, model_name="gemini-helium"):
        similarities = [difflib.SequenceMatcher(None, text, ref).ratio() for ref in reference_texts]
        max_similarity = max(similarities) if similarities else 0
        prompt = f"""Analyze the following text for originality:

Text: {text[:2000]}
Maximum similarity with references: {max_similarity * 100:.2f}%

Please provide:
1. Originality score (0-100)
2. Potential issues with originality
3. Suggestions for making the content more original"""
        resp = llm_service.generate(prompt, model=model_name)
        return {
            "similarity_score": max_similarity * 100,
            "analysis": resp["text"] if resp.get("success") else "ML similarity check completed."
        }
    
    def generate_structure(self, topic, structure_type, model_name="gemini-helium"):
        structure_prompts = {
            "essay": f"Create a detailed essay structure for topic: {topic}",
            "article": f"Create a comprehensive article structure for: {topic}",
            "report": f"Create a professional report structure for: {topic}",
            "presentation": f"Create a presentation outline for: {topic}"
        }
        prompt = structure_prompts.get(structure_type, structure_prompts["essay"])
        resp = llm_service.generate(prompt, model=model_name)
        return resp["text"] if resp.get("success") else f"Structure unavailable: {resp.get('error')}"
    
    def update_knowledge_graph(self, text, model_name="gemini-helium"):
        prompt = f"""Extract entities and relationships from the following text for a knowledge graph:

{text[:3000]}

Please identify:
1. Key entities (people, places, concepts, organizations)
2. Relationships between entities
3. Key facts and attributes

Format as JSON with 'entities' and 'relations' keys."""
        resp = llm_service.generate(prompt, model=model_name)
        if resp.get("success"):
            try:
                json_match = re.search(r'\{.*\}', resp["text"], re.DOTALL)
                if json_match:
                    new_data = json.loads(json_match.group())
                    if 'entities' in new_data:
                        knowledge_graph['entities'].update(new_data['entities'])
                    if 'relations' in new_data:
                        knowledge_graph['relations'].extend(new_data['relations'])
            except Exception:
                pass
        return knowledge_graph

# Initialize chatbot
chatbot = ChatBot()

@app.route('/')
def index():
    return send_file('data.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    prompt = data.get('prompt', '')
    model = data.get('model', 'gemini-helium')
    context = data.get('context', '')
    
    response = chatbot.get_response(prompt, model, context)
    return jsonify({"response": response})

@app.route('/api/process-document', methods=['POST'])
def process_document():
    try:
        # Get text input from form data
        text_input = request.form.get('text', '')
        action = request.form.get('action', 'analyze')
        model = request.form.get('model', 'gemini-helium')
        
        combined_text = text_input
        
        # Handle file if present
        if 'file' in request.files:
            file = request.files['file']
            if file.filename:
                # Save temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp_file:
                    file.save(tmp_file.name)
                    tmp_path = tmp_file.name
                
                try:
                    # Extract text based on file type
                    processor = DocumentProcessor()
                    file_text = ""
                    if file.filename.lower().endswith('.pdf'):
                        file_text = processor.extract_text_from_pdf(tmp_path)
                    elif file.filename.lower().endswith('.docx'):
                        file_text = processor.extract_text_from_docx(tmp_path)
                    elif file.filename.lower().endswith('.txt'):
                        file_text = processor.extract_text_from_txt(tmp_path)
                    
                    # Combine texts
                    if file_text:
                        if combined_text:
                            combined_text = f"{combined_text}\n\n--- File Content: {file.filename} ---\n\n{file_text}"
                        else:
                            combined_text = file_text
                finally:
                    # Clean up temporary file
                    try:
                        os.unlink(tmp_path)
                    except:
                        pass
        
        if not combined_text:
            return jsonify({"error": "No text or file content provided"}), 400
        
        # Process based on action
        result = None
        if action == 'analyze' or action == 'semantic':
            result = chatbot.detect_semantic_errors(combined_text, model)
        elif action == 'expand':
            expansion_type = request.form.get('expansion_type', 'elaborate')
            result = chatbot.expand_content(combined_text, expansion_type, model)
        elif action == 'plagiarism':
            result = chatbot.check_plagiarism(combined_text, [], model)
        elif action == 'knowledge-graph' or action == 'knowledge':
            result = chatbot.update_knowledge_graph(combined_text, model)
        elif action == 'structure':
            result = chatbot.generate_structure(combined_text[:100], 'essay', model)
        else:
            result = combined_text
        
        return jsonify({
            "result": result if isinstance(result, str) else json.dumps(result),
            "action": action,
            "text_length": len(combined_text)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    return jsonify({
        "models": list(MODELS.keys()),
        "llm": llm_service.get_available_models(),
        "ml": ml_engine.get_status()
    })

def open_browser():
    """Open the browser after a short delay"""
    time.sleep(1.5)
    webbrowser.open('http://localhost:8080')

if __name__ == '__main__':
    PORT = 8080
    
    print("=" * 50)
    print("🚀 AI Assistant Starting...")
    print("=" * 50)
    print(f"\n📡 Server started at: http://localhost:{PORT}")
    print("🌐 Opening browser automatically...")
    print("⚡ Press CTRL+C to stop the server\n")
    
    # Open browser in a separate thread
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Run the Flask app
    app.run(debug=True, port=PORT, use_reloader=False)