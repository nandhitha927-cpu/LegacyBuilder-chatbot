import os
from flask import Flask, request, jsonify, render_template_string
from pypdf import PdfReader
import chromadb
import ollama

app = Flask(__name__)

# 1. Initialize ChromaDB (Persistent storage on your machine)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="career_docs")

# 2. Function to Extract PDF text and save it to ChromaDB
def ingest_pdfs():
    # Check if we already processed documents to avoid duplication
    if collection.count() > 0:
        print(f"🧬 Database already populated with {collection.count()} chunks.")
        return

    pdf_folder = "./documents"
    if not os.path.exists(pdf_folder):
        os.makedirs(pdf_folder)
        print(f"📁 Created '{pdf_folder}' folder. Put your career PDFs inside it and restart!")
        return

    print("📄 Processing PDFs...")
    chunk_id = 0
    
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(pdf_folder, filename)
            reader = PdfReader(path)
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if not text.strip():
                    continue
                
                # Simple Chunking: Split page into ~1000 character pieces
                chunks = [text[i:i+1000] for i in range(0, len(text), 800)]
                
                for chunk in chunks:
                    # Generate vector embedding using Ollama
                    response = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
                    embedding = response["embedding"]
                    
                    # Store text chunk, its embedding, and metadata in ChromaDB
                    collection.add(
                        embeddings=[embedding],
                        documents=[chunk],
                        metadatas=[{"source": filename, "page": page_num + 1}],
                        ids=[f"chunk_{chunk_id}"]
                    )
                    chunk_id += 1
                    
    print(f"✅ Successfully loaded {chunk_id} chunks into ChromaDB!")

# 3. Frontend HTML Template (Embedded for zero-file friction)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Career Navigator</title>
    <style>
        body { font-family: 'Segoe UI', Arial, sans-serif; background: #f4f6f9; margin: 0; display: flex; justify-content: center; align-items: center; height: 100vh; }
        .chat-container { width: 500px; height: 600px; background: white; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); display: flex; flex-direction: column; overflow: hidden; }
        .header { background: #1e3a8a; color: white; padding: 20px; text-align: center; font-size: 1.2rem; font-weight: bold; }
        .chat-box { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
        .message { padding: 10px 14px; border-radius: 8px; max-width: 75%; line-height: 1.4; font-size: 0.95rem; }
        .user { background: #3b82f6; color: white; align-self: flex-end; }
        .bot { background: #e5e7eb; color: #1f2937; align-self: flex-start; }
        .sources { font-size: 0.75rem; color: #6b7280; margin-top: 4px; border-top: 1px solid #d1d5db; padding-top: 4px; }
        .input-area { display: flex; padding: 15px; background: #f9fafb; border-top: 1px solid #e5e7eb; }
        input { flex: 1; padding: 12px; border: 1px solid #d1d5db; border-radius: 6px; outline: none; font-size: 1rem; }
        button { background: #1e3a8a; color: white; border: none; padding: 0 20px; margin-left: 10px; border-radius: 6px; cursor: pointer; font-weight: bold; }
        button:hover { background: #1d4ed8; }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="header">🧭 AI Career Navigator</div>
        <div class="chat-box" id="chatBox">
            <div class="message bot">Hello! Ask me any career, roadmap, or interview questions based on your uploaded documentation.</div>
        </div>
        <div class="input-area">
            <input type="text" id="userInput" placeholder="Ask about roadmaps, skills, resumes..." onkeypress="if(event.key==='Enter') sendMessage()">
            <button onclick="sendMessage()">Send</button>
        </div>
    </div>

    <script>
        async function sendMessage() {
            const inputElement = document.getElementById('userInput');
            const query = inputElement.value.trim();
            if (!query) return;

            const chatBox = document.getElementById('chatBox');
            
            // Append User Message
            chatBox.innerHTML += `<div class="message user">${query}</div>`;
            inputElement.value = '';
            chatBox.scrollTop = chatBox.scrollHeight;

            // Append Loading Placeholder
            const botMessageId = 'bot-' + Date.now();
            chatBox.innerHTML += `<div class="message bot" id="${botMessageId}">Thinking...</div>`;
            chatBox.scrollTop = chatBox.scrollHeight;

            try {
                const response = await fetch('/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: query })
                });
                const data = await response.json();
                
                // Format the source text nicely
                let sourceHtml = '';
                if(data.sources && data.sources.length > 0) {
                    sourceHtml = `<div class="sources"><b>Sources:</b> ${data.sources.join(', ')}</div>`;
                }

                document.getElementById(botMessageId).innerHTML = `<div>${data.answer}</div>${sourceHtml}`;
            } catch (error) {
                document.getElementById(botMessageId).innerText = "Error fetching response.";
            }
            chatBox.scrollTop = chatBox.scrollHeight;
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    user_question = data.get("question", "")
    
    if not user_question:
        return jsonify({"answer": "Please ask a valid question."})

    # A. Embed the user question
    question_embedding = ollama.embeddings(model="nomic-embed-text", prompt=user_question)["embedding"]
    
    # B. Search ChromaDB for top 3 matching chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )
    
    # C. Compile contexts and distinct source files
    context_chunks = results['documents'][0] if results['documents'] else []
    metadata_list = results['metadatas'][0] if results['metadatas'] else []
    
    context_str = "\n\n".join(context_chunks)
    sources = list(set([f"{m['source']} (Pg. {m['page']})" for m in metadata_list]))

    # D. Build system prompt feeding documents to Llama 3.2
    system_prompt = (
        "You are an expert AI Career Coach. Use the provided context documents to answer the user's question accurately. "
        "If the answer cannot be found in the documents, look into your general knowledge but mention that it wasn't explicitly in the career docs.\n\n"
        f"Context Documents:\n{context_str}"
    )

    # E. Get answer from Llama 3
    llm_response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question}
        ]
    )
    
    return jsonify({
        "answer": llm_response['message']['content'],
        "sources": sources
    })

if __name__ == '__main__':
    # Initialize the database before starting the Flask server
    ingest_pdfs()
    app.run(port=5000, debug=True)