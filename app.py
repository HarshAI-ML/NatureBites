from flask import Flask, render_template, request, jsonify
import chromadb
from chromadb.utils import embedding_functions
import os
import traceback
from chatbot import generate_chat_response

app = Flask(__name__)

# Initialize ChromaDB Client
client = chromadb.PersistentClient(path="./chroma_db")

# Setup Embedding Function
openai_key = os.getenv("OPENAI_API_KEY")
if openai_key:
    emb_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=openai_key,
        model_name="text-embedding-3-small"
    )
else:
    emb_fn = embedding_functions.DefaultEmbeddingFunction()

# Get the collection
collection = client.get_or_create_collection(
    name="product_collection",
    embedding_function=emb_fn
)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    query = request.form.get('query')
    if not query:
        return render_template('index.html', results=[])

    results = collection.query(
        query_texts=[query],
        n_results=6
    )

    formatted_results = []
    for i in range(len(results['documents'][0])):
        formatted_results.append({
            'document': results['documents'][0][i],
            'metadata': results['metadatas'][0][i],
            'distance': results['distances'][0][i],
            'id': results['ids'][0][i]
        })

    return render_template('index.html', query=query, results=formatted_results)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get('message') or '').strip()
    if not message:
        return jsonify({"reply": "Please enter a message."}), 400

    try:
        reply = generate_chat_response(message, collection)
        return jsonify({"reply": reply})
    except Exception as e:
        # Print full traceback to terminal so you can see the real error
        traceback.print_exc()
        return jsonify({"reply": f"Error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001)