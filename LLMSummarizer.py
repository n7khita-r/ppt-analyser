#!/usr/bin/env python3
import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Optional
from collections import deque

warnings.filterwarnings('ignore')

try:
    import PyPDF2
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_core.prompts import PromptTemplate
    from langchain_core.documents import Document
    from langchain_groq import ChatGroq
    from pptx import Presentation
    import tempfile
except ImportError as e:
    print("Missing dependency:", e)
    print("\nInstall required packages (at the time of using, some packages may be depreciated):")
    print("pip install PyPDF2 langchain langchain-text-splitters langchain-chroma")
    print("pip install langchain-community langchain-groq sentence-transformers")
    print("pip install python-pptx chromadb")
    sys.exit(1)


class EnhancedRAG:
    def __init__(self, groq_api_key: str, model: str = "llama-3.3-70b-versatile", 
                 context_window: int = 5, verbose: bool = True):
        """
        Initialize RAG system with conversation history
        
        Args:
            groq_api_key: Your Groq API key from https://console.groq.com/keys
            model: Model name (default: llama-3.1-70b-versatile)
            context_window: Number of previous Q&As to maintain (default: 5)
            verbose: Print initialization messages (default: True)
        """
        self.verbose = verbose

        os.environ["GROQ_API_KEY"] = groq_api_key

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )

        self.llm = ChatGroq(
            model=model,
            temperature=0.3,
            max_tokens=2000
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " "]
        )

        self.vectorstore = None
        self.retriever = None
        self.documents = []
        self.file_processed = False
        
        self.conversation_history = deque(maxlen=context_window)
        self.context_window = context_window
        self.context_chunks = deque(maxlen=context_window * 2)
        
        self.doc_metadata = {
            "filename": None,
            "type": None,
            "pages": 0,
            "chunks": 0
        }


    def extract_from_pdf(self, file_path: str) -> List[Document]:
        """Extract text from PDF"""
        documents = []
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text and len(text.strip()) > 50:
                        doc = Document(
                            page_content=text.strip(),
                            metadata={
                                "page": page_num + 1,
                                "source": file_path,
                                "type": "pdf"
                            }
                        )
                        documents.append(doc)
                        
            if self.verbose:
                print(f"Extracted {len(documents)} pages from PDF")
            return documents
            
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return []

    def extract_from_ppt(self, file_path: str) -> List[Document]:
        documents = []
        
        try:
            prs = Presentation(file_path)
            
            for slide_num, slide in enumerate(prs.slides):
                text_content = []
                
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        text_content.append(shape.text.strip())
                
                if text_content:
                    full_text = "\n\n".join(text_content)
                    doc = Document(
                        page_content=full_text,
                        metadata={
                            "slide": slide_num + 1,
                            "source": file_path,
                            "type": "ppt"
                        }
                    )
                    documents.append(doc)
                    
            if self.verbose:
                print(f"Extracted {len(documents)} slides from PowerPoint")
            return documents
            
        except Exception as e:
            print(f"Error reading PowerPoint: {e}")
            return []

    def process_file(self, file_path: str):
        """
        Process uploaded file and create vector store
        
        Args:
            file_path: Path to PDF or PowerPoint file
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        if self.verbose:
            print(f"\nProcessing: {file_path}")

        # Extract content based on file type
        file_ext = Path(file_path).suffix.lower()
        filename = Path(file_path).name
        
        if file_ext == '.pdf':
            self.documents = self.extract_from_pdf(file_path)
            self.doc_metadata["type"] = "PDF"
        elif file_ext in ['.pptx', '.ppt']:
            self.documents = self.extract_from_ppt(file_path)
            self.doc_metadata["type"] = "PowerPoint"
        else:
            raise ValueError(f"Unsupported file type: {file_ext}. Use PDF or PowerPoint files.")

        if not self.documents:
            raise ValueError("No content extracted from file")

        # Update metadata
        self.doc_metadata["filename"] = filename
        self.doc_metadata["pages"] = len(self.documents)

        # Split documents into chunks
        chunks = self.text_splitter.split_documents(self.documents)
        chunks = [chunk for chunk in chunks if len(chunk.page_content.strip()) > 50]
        self.doc_metadata["chunks"] = len(chunks)

        # Create vector store
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=tempfile.mkdtemp()
        )

        # Setup retriever
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        self.file_processed = True
        if self.verbose:
            print(f"Processed {len(chunks)} chunks.")
            self.show_info()

    def show_info(self):
        if not self.file_processed:
            print("No file processed yet.")
            return
            
        print("\n" + "="*50)
        print("Document Information:")
        print(f"  • File: {self.doc_metadata['filename']}")
        print(f"  • Type: {self.doc_metadata['type']}")
        print(f"  • Pages/Slides: {self.doc_metadata['pages']}")
        print(f"  • Text Chunks: {self.doc_metadata['chunks']}")
        print(f"  • Context Window: {self.context_window} previous Q&As")
        print("="*50 + "\n")

    def _format_history(self) -> str:
        """Format conversation history for context"""
        if not self.conversation_history:
            return "No previous conversation."
        
        formatted = []
        for i, (q, a) in enumerate(self.conversation_history, 1):
            formatted.append(f"Q{i}: {q}\nA{i}: {a}")
        
        return "\n\n".join(formatted)

    def ask(self, question: str, show_sources: bool = False) -> str:
        """
        Ask a question about the document with conversation and vector context
        
        Args:
            question: Your question about the document
            show_sources: Show source pages/slides (default: False)
            
        Returns:
            Answer string
        """
        if not self.retriever:
            return "Please process a file first using process_file()"

        try:
            # 1. Retrieve relevant chunks for current question
            current_docs = self.retriever.invoke(question)
            
            # 2. Combine with context chunks from previous queries
            all_context_docs = list(self.context_chunks) + current_docs
            
            # 3. Deduplicate based on content
            seen_content = set()
            unique_docs = []
            for doc in all_context_docs:
                content_hash = hash(doc.page_content[:100])
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    unique_docs.append(doc)
            
            # 4. Limit total context to avoid token limits
            max_docs = 6
            if len(unique_docs) > max_docs:
                unique_docs = current_docs[:3] + list(self.context_chunks)[:3]
            
            # 5. Format context from all docs
            context_parts = []
            for doc in unique_docs:
                source = doc.metadata.get('page', doc.metadata.get('slide', 'N/A'))
                context_parts.append(f"[Source: Page/Slide {source}]\n{doc.page_content}")
            
            context_text = "\n\n---\n\n".join(context_parts)
            
            # 6. Format conversation history
            history = self._format_history()
            
            # 7. Create prompt with all context
            prompt = f"""Use the following context to answer the question. The context includes both relevant sections for the current question AND sections from previous questions in our conversation.

Document Context (includes current + previous relevant sections):
{context_text}

Previous Conversation:
{history}

Current Question: {question}

Provide a clear, concise answer based on the document context. Focus on summarizing information. If there is a result/conclusion/major question/antithesis, include it. Do NOT include examples unless explicitly asked to do so. If referring to previous questions or their context, acknowledge them naturally. If you don't know the answer, say so clearly."""

            # 8. Get response from LLM
            response = self.llm.invoke(prompt)
            response = response.content if hasattr(response, 'content') else str(response)
            
            # 9. Store current docs in context chunks for future queries
            for doc in current_docs:
                self.context_chunks.append(doc)
            
            # 10. Store in conversation history
            self.conversation_history.append((question, response))
            
            # 11. Optionally show sources
            if show_sources:
                sources = set()
                for doc in current_docs:
                    source = doc.metadata.get('page', doc.metadata.get('slide'))
                    if source:
                        sources.add(source)
                if sources:
                    response += f"\n\nSources: Pages/Slides {sorted(sources)}"
            
            return response
            
        except Exception as e:
            return f"Error processing question: {e}"

    def summarize(self) -> str:
        """
        Generate document summary using modern approach
        
        Returns:
            Summary string
        """
        if not self.documents:
            return "Please process a file first using process_file()"

        try:
            if self.verbose:
                print("Generating summary...")
            
            # For small documents (<=10 pages), summarize all at once
            if len(self.documents) <= 10:
                combined_text = "\n\n".join([doc.page_content for doc in self.documents])
                prompt = f"""Provide a comprehensive summary of the following text. Include key points, main themes, and important details:

{combined_text}

SUMMARY:"""
                response = self.llm.invoke(prompt)
                return response.content
            
            # For large documents, use map-reduce approach
            else:
                # Step 1: Summarize each document/page individually
                chunk_summaries = []
                for i, doc in enumerate(self.documents):
                    if self.verbose:
                        print(f"  Summarizing page/slide {i+1}/{len(self.documents)}...")
                    
                    prompt = f"""Summarize the following text concisely, capturing the main points:

{doc.page_content}

CONCISE SUMMARY:"""
                    response = self.llm.invoke(prompt)
                    chunk_summaries.append(response.content)
                
                # Step 2: Combine all summaries into final summary
                combined_summaries = "\n\n".join(chunk_summaries)
                final_prompt = f"""The following are summaries of different sections of a document. Create a comprehensive final summary that synthesizes all the information:

{combined_summaries}

FINAL COMPREHENSIVE SUMMARY:"""
                
                final_response = self.llm.invoke(final_prompt)
                return final_response.content
            
        except Exception as e:
            return f"Error generating summary: {e}"

    def show_history(self):
        """Display conversation history"""
        if not self.conversation_history:
            print("\nNo conversation history yet.")
            return
        
        print("\n" + "="*50)
        print("Conversation History:")
        print("="*50)
        for i, (q, a) in enumerate(self.conversation_history, 1):
            print(f"\n[{i}] Q: {q}")
            print(f"    A: {a[:200]}{'...' if len(a) > 200 else ''}")
        print("="*50 + "\n")

    def clear_history(self):
        """Clear conversation history and context chunks"""
        self.conversation_history.clear()
        self.context_chunks.clear()
        if self.verbose:
            print("🗑️  Conversation history and context cleared!")

    def chat(self):
        """Interactive chat mode for terminal use"""
        if not self.file_processed:
            print("No file processed. Please use process_file() first.")
            return

        print("\n" + "="*50)
        print("Chat with me!")
        print("="*50)
        print("Commands:")
        print("  • Ask any question about the document")
        print("  • 'history' - Show conversation history")
        print("  • 'clear' - Clear conversation history")
        print("  • 'info' - Show document info")
        print("  • 'quit' or 'exit' - End session")
        print("="*50)

        while True:
            try:
                question = input("\nHi! Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if question.lower() == 'history':
                    self.show_history()
                    continue
                
                if question.lower() == 'clear':
                    self.clear_history()
                    continue
                
                if question.lower() == 'info':
                    self.show_info()
                    continue
                
                if not question:
                    continue
                    
                answer = self.ask(question, show_sources=True)
                print(f"\nModel: {answer}\n")
                
            except KeyboardInterrupt:
                print("\n Goodbye!")
                break
            except Exception as e:
                print(f" Error: {e}")



def main():
    """Main function for terminal usage"""
    import argparse
    from getpass import getpass
    
    parser = argparse.ArgumentParser(
        description="Enhanced RAG System for Document Q&A",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --file document.pdf
  %(prog)s --file presentation.pptx --summarize
  %(prog)s --file document.pdf --context 10 --model llama-3.1-8b-instant
  %(prog)s -f document.pdf -s -c 8 -m llama-3.1-70b-versatile
  
Available Flags:
  -f, --file       [REQUIRED] Path to PDF or PowerPoint file
  -s, --summarize  Generate document summary before Q&A session
  -m, --model      Groq model to use (default: llama-3.1-70b-versatile)
                   Options: llama-3.1-8b-instant, llama-3.1-70b-versatile, 
                           llama-3.3-70b-versatile, mixtral-8x7b-32768
  -c, --context    Context window size - number of previous Q&As to remember (default: 5)
  -q, --quiet      Suppress initialization messages
  -k, --api-key    Groq API key (or set GROQ_API_KEY environment variable)

Get your free Groq API key from: https://console.groq.com/keys
        """
    )
    parser.add_argument("--file", "-f", required=True, 
                       help="Path to PDF or PowerPoint file")
    parser.add_argument("--summarize", "-s", action="store_true", 
                       help="Generate summary before Q&A")
    parser.add_argument("--model", "-m", default="llama-3.3-70b-versatile", 
                       help="Groq model (default: llama-3.3-70b-versatile)")
    parser.add_argument("--context", "-c", type=int, default=5,
                       help="Context window size (default: 5)")
    parser.add_argument("--quiet", "-q", action="store_true",
                       help="Suppress initialization messages")
    parser.add_argument("--api-key", "-k", type=str,
                       help="Groq API key")
    
    args = parser.parse_args()

    # Get API key
    api_key = args.api_key or os.getenv('GROQ_API_KEY')
    if not api_key:
        print("\nGroq API Key not found in environment.")
        print("Get your free API key from: https://console.groq.com/keys")
        api_key = getpass("Enter your Groq API key: ").strip()
    
    if not api_key:
        print("API key is required!")
        sys.exit(1)
    
    # Initialize RAG
    verbose = not args.quiet
    rag = EnhancedRAG(api_key, args.model, context_window=args.context, verbose=verbose)
    
    # Process file
    try:
        rag.process_file(args.file)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Generate summary if requested
    if args.summarize:
        summary = rag.summarize()
        print("\n" + "="*50)
        print("DOCUMENT SUMMARY")
        print("="*50)
        print(summary)
        print("="*50 + "\n")
    
    # Start interactive chat
    rag.chat()


if __name__ == "__main__":
    main()
