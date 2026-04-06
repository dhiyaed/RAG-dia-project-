import gradio as gr
import os
import fitz
from langchain_text_splitters import CharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ----------------------------
# Initialize Components
# ----------------------------
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading TinyLlama model...")
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu",
    low_cpu_mem_usage=True,
    trust_remote_code=True
)
model.config.use_cache = False
print("Model loaded successfully!")

# ----------------------------
# Helper Functions
# ----------------------------
def extract_text_from_pdf(pdf_path: str, pages=None) -> str:
    """Extract text from PDF file"""
    doc = fitz.open(pdf_path)
    text = ""
    if pages is None:
        pages = range(len(doc))
    for i in pages:
        page = doc[i]
        text += page.get_text()
    doc.close()
    return text

def chunk_text(text: str, chunk_size=800, chunk_overlap=150):
    """Split text into chunks"""
    splitter = CharacterTextSplitter(
        separator="\\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)

def get_chroma_collection():
    """Get or create ChromaDB collection"""
    client = chromadb.PersistentClient(path="db")
    return client.get_or_create_collection(name="course_materials")

def embed_texts(texts):
    """Generate embeddings for texts"""
    return embedder.encode(texts).tolist()

def retrieve_context(query: str, k=4):
    """Retrieve relevant context chunks for a query"""
    collection = get_chroma_collection()
    query_emb = embed_texts([query])
    results = collection.query(
        query_embeddings=query_emb,
        n_results=k
    )
    return results["documents"][0]

def index_pdf(pdf_files, keep_existing):
    """Index PDF files uploaded through Gradio"""
    if pdf_files is None or len(pdf_files) == 0:
        return "❌ Please upload at least one PDF file!"
    
    try:
        # Convert single file to list if needed
        if not isinstance(pdf_files, list):
            pdf_files = [pdf_files]
        
        collection = get_chroma_collection()
        
        # Clear existing data if not keeping
        if not keep_existing:
            try:
                collection.delete(where={})
                print("✓ Cleared existing documents")
            except Exception as e:
                print(f"Note: No existing docs to clear: {e}")
        
        total_chunks = 0
        pdf_names = []
        
        # Process each PDF
        for pdf_file in pdf_files:
            try:
                # Handle the file path correctly
                pdf_path = pdf_file.name if hasattr(pdf_file, 'name') else pdf_file
                pdf_name = os.path.basename(pdf_path)
                pdf_names.append(pdf_name)
                
                print(f"\\n📄 Processing {pdf_name}...")
                
                # Extract text
                raw_text = extract_text_from_pdf(pdf_path)
                print(f"  ✓ Extracted {len(raw_text)} characters")
                
                if len(raw_text.strip()) < 10:
                    return f"❌ Error: PDF '{pdf_name}' appears to be empty or unreadable"
                
                # Create chunks
                chunks = chunk_text(raw_text)
                print(f"  ✓ Created {len(chunks)} chunks")
                
                # Generate embeddings
                embeddings = embed_texts(chunks)
                print(f"  ✓ Generated embeddings")
                
                # Create unique IDs with PDF name
                ids = [f"{pdf_name}_chunk_{i}" for i in range(len(chunks))]
                
                # Add metadata with source PDF name
                metadatas = [{"source": pdf_name} for _ in range(len(chunks))]
                
                # Add to collection
                collection.add(
                    ids=ids,
                    documents=chunks,
                    embeddings=embeddings,
                    metadatas=metadatas
                )
                
                total_chunks += len(chunks)
                print(f"  ✓ Successfully added {len(chunks)} chunks from {pdf_name}")
                
            except Exception as e:
                import traceback
                error_details = traceback.format_exc()
                print(f"❌ Error processing {pdf_name}:\\n{error_details}")
                return f"❌ Error processing '{pdf_name}': {str(e)}"
        
        pdf_list = "\\n".join([f"  • {name}" for name in pdf_names])
        success_msg = f"✅ Successfully indexed {len(pdf_files)} PDF(s)!\\n\\nFiles:\\n{pdf_list}\\n\\nTotal chunks: {total_chunks}"
        print(f"\\n{success_msg}")
        return success_msg
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ General Error:\\n{error_details}")
        return f"❌ Error: {str(e)}\\n\\nCheck terminal for details."

def ask_question(question, history):
    """Process question and return answer with sources"""
    if not question.strip():
        return history
    
    try:
        print(f"\\n💬 Question: {question}")
        
        # Get context
        context_chunks = retrieve_context(question, k=3)
        context_text = "\\n\\n".join([f"- {c}" for c in context_chunks])
        
        print(f"  ✓ Retrieved {len(context_chunks)} relevant chunks")
        
        # Create prompt
        prompt = f"""<|system|>
You are an AI teaching assistant.
Answer the student's question using ONLY the provided course context.
If the answer is not in the context, say: "I cannot find this in the course material."
</|system|>
<|user|>
Course context:
{context_text}

Student question:
{question}
</|user|>
<|assistant|>
"""
        
        # Generate response
        print("  🤖 Generating answer...")
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = response.split("<|assistant|>")[-1].strip()
        
        print(f"  ✓ Answer generated")
        
        # Add sources
        sources_text = "\\n\\n📚 **Sources:**\\n"
        for i, chunk in enumerate(context_chunks, 1):
            sources_text += f"\\n**Source {i}:** {chunk[:200]}...\\n"
        
        full_answer = answer + "\\n\\n" + sources_text
        
        # Use new Gradio 6 format
        if history is None:
            history = []
        
        new_history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": full_answer}
        ]
        
        return new_history
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ Error answering question:\\n{error_details}")
        
        if history is None:
            history = []
        
        return history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"❌ Error: {str(e)}"}
        ]

# ----------------------------
# Gradio Interface
# ----------------------------
with gr.Blocks(title="📚 RAG Teaching Assistant") as demo:
    gr.Markdown(
        """
        # 🎓 RAG Teaching Assistant
        ### Upload any PDF(s) and ask questions about them!
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📄 Step 1: Upload PDF(s)")
            pdf_input = gr.File(
                label="Upload PDF Files", 
                file_types=[".pdf"],
                file_count="multiple"
            )
            keep_existing = gr.Checkbox(
                label="Keep existing PDFs (add new ones)", 
                value=False
            )
            index_btn = gr.Button("📥 Index PDF(s)", variant="primary")
            index_output = gr.Textbox(label="Status", lines=5)
            
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Step 2: Ask Questions")
            chatbot = gr.Chatbot(
                height=450, 
                label="Chat with your documents"
            )
            msg = gr.Textbox(
                label="Your Question",
                placeholder="Ask anything about your uploaded PDFs...",
                lines=2
            )
            with gr.Row():
                submit = gr.Button("📤 Send", variant="primary")
                clear = gr.Button("🗑️ Clear Chat")
    
    gr.Markdown(
        """
        ---
        **💡 How to use:**
        1. **Upload**: Click "Upload PDF Files" and select one or more PDF files
        2. **Index**: Click "📥 Index PDF(s)" button and wait for confirmation
        3. **Ask**: Type your question and click "📤 Send" or press Enter
        4. **Multiple PDFs**: You can upload multiple PDFs at once or add more later
        
        **📝 Examples:**
        - "What is the main topic of this document?"
        - "Summarize the key points"
        - "What does the document say about [topic]?"
        """
    )
    
    # Event handlers
    index_btn.click(
        index_pdf, 
        inputs=[pdf_input, keep_existing], 
        outputs=[index_output]
    )
    
    submit.click(
        ask_question, 
        inputs=[msg, chatbot], 
        outputs=[chatbot]
    )
    
    msg.submit(
        ask_question, 
        inputs=[msg, chatbot], 
        outputs=[chatbot]
    )
    
    clear.click(lambda: [], None, chatbot, queue=False)

# Launch the app
if __name__ == "__main__":
    print("\\n" + "="*60)
    print("🚀 Starting RAG Teaching Assistant...")
    print("="*60 + "\\n")
    demo.launch(
        share=True, 
        server_name="0.0.0.0", 
        server_port=7860
    )