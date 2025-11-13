# RAG System for Document Q&A

A Retrieval-Augmented Generation (RAG) system designed for terminal use that enables interactive question-answering over PDF and PowerPoint documents with conversation memory.

## Dependencies and Installation

Clone repository and run it in your terminal as below:

### Required Packages

```bash
pip install PyPDF2 langchain langchain-text-splitters langchain-chroma
pip install langchain-community langchain-groq sentence-transformers
pip install python-pptx chromadb
```

### API Key Setup

This system requires a Groq API key (free models available and is set as the default). Obtain one from [https://console.groq.com/keys](https://console.groq.com/keys).

Set the API key as an environment variable:

```bash
export GROQ_API_KEY="your-api-key-here"
```

Or pass it directly via the `--api-key/-k` flag.

### Verification

Test the installation:

```bash
python rag.py --help
```

## Running the System

### Basic Usage

```bash
python rag.py --file document.pdf
```

### With Summary Generation

```bash
python rag.py --file presentation.pptx --summarize
```

### Custom Configuration

```bash
python rag.py --file document.pdf \
  --model llama-3.1-70b-versatile \
  --context 10 \
  --summarize
```

### Available Flags

- `--file, -f` (required): Path to PDF or PowerPoint file
- `--summarize, -s`: Generate document summary before Q&A session
- `--model, -m`: Groq model (default: llama-3.1-70b-versatile)
- `--context, -c`: Number of previous Q&As to maintain (default: 5)
- `--quiet, -q`: Suppress initialization messages
- `--api-key, -k`: Groq API key (alternative to environment variable)

### Interactive Commands

Once in the Q&A session:

- Ask questions naturally
- `history` - Display conversation history
- `clear` - Clear conversation and context history
- `info` - Show document information
- `quit` or `exit` - End session

## System Architecture and Functionality

### Document Processing Pipeline

#### 1. Document Extraction

The system extracts text from documents using format-specific parsers:

**PDF Processing**: Uses PyPDF2 to iterate through pages, extracting text while maintaining page metadata. Pages with insufficient content (less than 50 characters) are filtered out to avoid noise.

**PowerPoint Processing**: Uses python-pptx to extract text from all shapes in each slide. Text is concatenated while preserving the original structure and slide associations.

#### 2. Text Chunking

Documents are split into smaller chunks using RecursiveCharacterTextSplitter with the following parameters:

- **Chunk size**: 1000 characters
- **Chunk overlap**: 200 characters
- **Separators**: `["\n\n", "\n", ".", " "]` (hierarchical splitting)

The chunking strategy attempts to preserve semantic boundaries by prioritizing paragraph breaks, then sentence breaks, then words. The 200-character overlap ensures that contextual information is not lost at chunk boundaries.

#### 3. Vector Embedding and Indexing

Each chunk is converted to a dense vector embedding using the `sentence-transformers/all-MiniLM-L6-v2` model. This model:

- Produces 384-dimensional vectors
- Runs on CPU (no GPU required)
- Balances performance and accuracy for semantic search

Embeddings are stored in a Chroma vector database with metadata preserving source location (page/slide number).

### Question-Answering Mechanism

#### Retrieval Strategy

When a question is asked, the system employs a hybrid retrieval approach:

1. **Semantic Search**: The question is embedded and compared against all chunk embeddings using cosine similarity. The top 3 most relevant chunks are retrieved.

2. **Context Accumulation**: Previously retrieved chunks from earlier questions in the conversation are maintained in a context buffer (up to 2x the conversation window size).

3. **Deduplication**: Chunks are deduplicated based on content hash to avoid redundant information.

4. **Context Limiting**: Total context is capped at 6 chunks to prevent token limit issues while balancing between current query relevance and conversation continuity.

#### Prompt Construction

The LLM receives a structured prompt containing:

1. **Document Context**: All relevant chunks with source attribution
2. **Conversation History**: Previous Q&A pairs up to the context window limit
3. **Current Question**: The user's query

This structure allows the model to:

- Answer based on document content
- Reference previous questions naturally
- Maintain coherent multi-turn conversations
- Cite specific sources from the document when enabled

#### Response Generation

The Groq API (using free Llama 3.3 models as default) generates responses with:

- Temperature: 0.3 (balanced between creativity and consistency)
- Max tokens: 2000
- Streaming disabled for simplicity

### Summarization

For documents requiring summarization, the system employs different strategies based on document length:

**Small Documents (≤10 pages)**: All pages are concatenated and summarized in a single LLM call.

**Large Documents (>10 pages)**: A map-reduce approach is used:

1. **Map phase**: Each page is summarized individually
2. **Reduce phase**: Individual summaries are combined into a final comprehensive summary

This prevents token limit issues while maintaining summary quality.

### Conversation Memory

The system maintains two types of memory:

1. **Conversation History**: Stores Q&A pairs in a fixed-size deque (default: 5 pairs)
2. **Context Chunks**: Stores retrieved document chunks from previous questions (default: 10 chunks)

This dual-memory approach enables:

- Contextual follow-up questions
- Cross-reference between different parts of the conversation
- Progressive information gathering across multiple queries

## Shortcomings and Limitations

### Chunking-Related Issues

**Context Loss Across Chunks**: Chunking can break semantic units. Consider a sentence spanning multiple chunks, or a table where the header is in one chunk and data rows in another. While 200-character overlap mitigates this, it does not eliminate the problem.

**Loss of Document Structure**: The chunking process destroys hierarchical document structure. Information about sections, subsections, and their relationships is lost. A question about "the third point in section 2" cannot be answered accurately because section boundaries are not preserved.

**Table, Image and Figure Handling**: The current implementation extracts only text. Tables, figures, equations, and their captions are either lost or mangled. Multi-column layouts in PDFs may result in interleaved text from different columns. Image search is not supported and while the model performs well on text-heavy documents, it may struggle when extra information is presented in images/videos/gifs.

**Fixed Chunk Size Limitations**: The 1000-character chunk size is arbitrary. Some content (like detailed technical explanations) may require larger chunks, while other content (like bullet points) might be better served by smaller chunks. A fixed size cannot optimize for all content types.

### Retrieval Limitations

**Semantic Search Precision**: The embedding model may not capture nuanced relationships or domain-specific terminology accurately. Questions requiring precise technical definitions may retrieve irrelevant chunks with superficial lexical similarity.

**Top-K Retrieval Blindness**: Retrieving only the top 3 chunks means potentially relevant information in the 4th-10th most similar chunks is never seen by the LLM. This is particularly problematic for questions requiring synthesis of information from multiple document sections.

**Query-Document Mismatch**: User questions may be phrased differently from how information appears in the document. "What causes X?" may not semantically align well with a document section titled "Factors leading to X", despite describing the same content.

### Conversation Memory Issues

**Fixed Context Window**: The hard limit on conversation history (default: 5 Q&As) means older context is discarded. Long analytical sessions lose earlier context, making it impossible to reference information from the beginning of the conversation.

**Context Accumulation Without Prioritization**: The system accumulates chunks from previous queries without assessing their continued relevance. Early chunks may no longer be relevant but still consume context space.

### Model and Infrastructure Limitations

**Token Limits**: The 2000-token response limit can truncate comprehensive answers. Similarly, extremely long documents may exceed input token limits during summarization.

**Model Hallucinations**: The LLM may generate plausible-sounding but incorrect information, especially when retrieved chunks are ambiguous or contradictory.

**No Source Verification**: While sources are tracked, the system does not verify that the generated answer actually reflects the retrieved content. The LLM may ignore retrieved context in favor of its training data.

**CPU-Only Embeddings**: Running embeddings on CPU is slow for large documents. Processing a 100-page PDF may take several minutes.

### Document Format Limitations

**PowerPoint Extraction Issues**: Complex slide layouts, text in images, SmartArt graphics, and embedded objects are not handled. Only plain text from text boxes is extracted.

**PDF Extraction Quality**: Scanned PDFs without OCR, complex multi-column layouts, and text embedded in images are not processed correctly.

**No Support for Other Formats**: Word documents, Excel spreadsheets, HTML, and other common document formats are not supported.

### Usability Issues

**No Persistence**: Vector stores and conversation history are lost when the session ends. There is no mechanism to save and reload previous sessions.

**Limited Error Recovery**: If document processing fails partway through, there is no recovery mechanism. The entire process must be restarted.

**No Document Comparison**: The system can only process one document at a time. Comparing or synthesizing information across multiple documents is not possible.

## Future Directions

### Enhanced Chunking Strategies

**Semantic Chunking**: Implement chunking that respects document structure by:

- Identifying section boundaries using header detection
- Keeping tables and lists intact within single chunks
- Using variable-size chunks based on content type

**Hierarchical Chunking**: Maintain parent-child relationships between chunks, allowing the system to:

- Retrieve larger context when needed
- Navigate document hierarchy
- Preserve outline structure

### Improved Retrieval Mechanisms

**Hybrid Search**: Combine semantic search with keyword-based search (BM25) to handle both conceptual and specific factual queries.

**Dynamic K Selection**: Adjust the number of retrieved chunks based on query complexity and chunk relevance scores.

**Query Expansion**: Automatically generate alternative phrasings of user questions to improve retrieval recall.

### Advanced Context Management

**Sliding Window with Importance Scoring**: Rather than fixed FIFO, maintain conversation history based on:

- Recency
- Relevance to current query
- User-indicated importance

**Context Compression**: Summarize older conversation history instead of discarding it entirely.

**Multi-Document Context**: Support multiple documents simultaneously with cross-document retrieval and synthesis.

### Model and Response Improvements

**Citation Verification**: Implement a verification step that checks if generated answers are grounded in retrieved chunks.

**Confidence Scoring**: Have the model indicate confidence levels and explicitly state when information is uncertain or not found in the document.

**Fine-tuned Embeddings**: Train or fine-tune embedding models on domain-specific corpora for improved retrieval in specialized fields.

**Test against benchmarks**: Have summaries tested against benchmarks (LLMs) or human annotated content using scores like ROUGE to identify more shortcomings

**Include context beyond document** 

### Document Processing Enhancements

**OCR Integration**: Add OCR capability for scanned PDFs using Tesseract or cloud OCR services.

**Table and Figure Extraction**: Use specialized libraries (like Camelot for PDF tables) to preserve structured data.

**Multi-Format Support**: Extend to Word documents, HTML, Markdown, and other formats.

**Image Analysis**: For slides and PDFs with diagrams, use vision-language models to describe and index visual content.

## Conclusion

This RAG system provides a functional foundation for document-based question answering with conversation memory. However, the chunking strategy, retrieval limitations, and lack of persistence represent significant areas for improvement. The most critical issue is context loss during chunking, which fundamentally limits the system's ability to handle questions requiring holistic document understanding or precise structural references.

Future development should prioritize semantic chunking strategies and hybrid retrieval mechanisms to address these core limitations before expanding to additional features.
