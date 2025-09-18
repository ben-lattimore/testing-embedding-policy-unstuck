# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## System Overview

This is a **Transcript-to-Embeddings Processing Pipeline** that converts interview transcripts into OpenAI embeddings with rich metadata for semantic search applications. The system has evolved through three generations of chunking strategies, each optimized for different use cases:

### Core Purpose
- Convert conversational transcripts into searchable vector embeddings
- Extract rich metadata (speakers, topics, entities, timestamps)
- Optimize chunks for semantic coherence and retrieval quality
- Generate blog-ready content classification and insights

### Processing Architecture
```
TEXT.md → Parser → Chunker → Metadata Extractor → Embedding Generator → Output
```

**Key Components:**
- **TranscriptParser**: Handles speaker identification, timestamps, metadata extraction
- **Chunkers**: Three strategies (Basic, Enhanced, BERTopic) for different needs
- **MetadataExtractor**: Generates 25+ metadata fields per chunk
- **EmbeddingGenerator**: Creates OpenAI embeddings with retry logic
- **OutputFormatter**: Produces markdown reports and JSON for Pinecone

## Quick Start Commands

### Essential Workflow (New Organized Structure)
```bash
# Recommended: Use convenience script
python run_processing.py references  # Enhanced + Cross-reference detection (NEW!)
python run_processing.py enhanced    # Enhanced processing (recommended)
python run_processing.py preview     # Preview chunks without API calls
python run_processing.py test        # Test overlap implementation
python run_processing.py compare     # Compare chunking methods

# Direct script usage:
python src/enhanced_transcript_to_embeddings_with_references.py  # With cross-references (NEW!)
python src/enhanced_transcript_to_embeddings.py     # Enhanced processing
python src/transcript_to_embeddings.py              # Basic processing  
python src/bertopic_enhanced_transcript_to_embeddings.py  # BERTopic processing
python src/utils/preview_chunks.py                  # Preview chunks
python tests/test_overlap_improvements.py           # Test overlaps
```

### Setup and Dependencies
```bash
# Install core dependencies
pip install openai tiktoken python-dotenv

# Install enhanced processing dependencies  
pip install spacy nltk

# Install BERTopic dependencies
pip install bertopic umap-learn hdbscan

# Download spaCy model
python -m spacy download en_core_web_sm

# Setup environment
cp .env.example .env
# Edit .env and add OPENAI_API_KEY
```

### Testing and Validation
```bash
# Test overlap implementation quality
python run_processing.py test
# or: python tests/test_overlap_improvements.py

# Compare chunking methods  
python run_processing.py compare
# or: python src/chunking_comparison_analysis.py
```

### Debugging and Development
```bash
# Debug file parsing issues
python src/utils/debug_file_read.py

# Debug parsing with detailed output
python src/utils/debug_parser.py

# Debug full processing pipeline
python src/utils/debug_full_parser.py

# Clean transcript formatting
python src/utils/transcript_cleaner.py
```

## Processing Modes Comparison

| Feature | Basic | Enhanced | **Enhanced + References** | BERTopic |
|---------|--------|----------|---------------------------|----------|
| **Chunk Size** | 500-1500 tokens | 600-800 words | 600-800 words | 600-800 words |
| **Chunking Method** | Token-based | Sentence boundaries + overlap | Sentence boundaries + overlap | Semantic topic boundaries |
| **Metadata Fields** | 15 basic | 25+ enhanced | **28+ with cross-references** | 27+ with topic coherence |
| **Entity Recognition** | None | Organizations, People, Projects | Organizations, People, Projects | Full NER + semantic topics |
| **Topic Analysis** | Generic keywords | Hierarchical taxonomy | Hierarchical taxonomy | ML-discovered topics |
| **Blog Optimization** | None | Content classification + insights | Content classification + insights | + Topic coherence scoring |
| **Cross-References** | ❌ None | ❌ None | ✅ **Conversational continuity** | ❌ None |
| **Processing Cost** | ~$0.0008/interview | ~$0.017/interview | **~$0.021/interview** | ~$0.02/interview |
| **Use Case** | Quick prototypes | Production content | **Blog generation (recommended)** | Research analysis |

### When to Use Each Mode

**Basic (`transcript_to_embeddings.py`):**
- Quick testing and prototypes
- Cost-sensitive applications
- Simple retrieval needs

**Enhanced (`enhanced_transcript_to_embeddings.py`):**
- **Recommended for most use cases**
- Blog content generation
- Structured topic organization
- Rich metadata requirements

**Enhanced + Cross-References (`enhanced_transcript_to_embeddings_with_references.py`):**
- **Recommended for blog content generation**
- Maintains conversational continuity with "as I mentioned" → original context
- Cross-reference detection between chunks
- Perfect for storytelling and narrative flow
- 24 references detected in sample transcript (81.8% chunk coverage)

**BERTopic (`bertopic_enhanced_transcript_to_embeddings.py`):**
- Academic research
- Topic discovery and analysis
- Maximum semantic coherence
- Advanced content classification

## Code Architecture

### Core Design Patterns

**Strategy Pattern - Chunking:**
```python
# Different chunking strategies with common interface
class SemanticChunker:           # Basic chunking
class EnhancedSemanticChunker:   # Enhanced with overlap
class BERTopicSemanticChunker:   # ML-based topic boundaries
```

**Factory Pattern - Metadata Extraction:**
```python
class MetadataExtractor:          # Basic metadata
class EnhancedMetadataExtractor:  # NER + topic taxonomy  
class BERTopicMetadataExtractor:  # + semantic topics
```

### Module Organization

**Parsing Layer:**
- `TranscriptParser` - Speaker detection, timestamp extraction
- Handles standard interview transcript formats
- Flexible regex patterns for different transcript styles

**Processing Layer:**
- `SemanticChunker` variations for different chunking strategies
- `MetadataExtractor` variations for different metadata richness
- `EmbeddingGenerator` with rate limiting and error handling

**Output Layer:**
- `OutputFormatter` - Markdown reports for human review
- JSON generation for Pinecone vector database
- Statistics and processing summaries

### Key Data Structures

```python
@dataclass
class TranscriptLine:
    line_number: int
    speaker: Optional[str] 
    text: str
    timestamp: Optional[str]
    is_metadata: bool = False

@dataclass  
class ChunkMetadata:
    # Core identification
    chunk_id: str
    chunk_sequence: int
    
    # Content metrics
    chunk_word_count: int
    chunk_token_count: int
    
    # Speaker analysis
    speakers_in_chunk: List[str]
    primary_speaker: Optional[str]
    
    # Enhanced fields (25+ total)
    topic_hierarchy: Dict[str, List[str]]
    organizations: List[str]
    people: List[str]
    # ... etc
```

## Configuration Guide

### Environment Variables (.env)
```bash
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Basic chunking settings
MIN_TOKENS=500
MAX_TOKENS=1500
EMBEDDING_MODEL=text-embedding-3-large

# AI cleaning (optional)
ENABLE_AI_CLEANING=false
CLEANING_LEVEL=moderate          # light, moderate, aggressive
PRESERVE_HESITATIONS=true
PRESERVE_INTERRUPTIONS=true
```

### Input Format
Place transcript as `TEXT.md` in project root:
```
Policy unstuck interview: Emma Silver - 2025/04/10 14:57 BST – Transcript 2
Attendees
Emma Silver, Tom Hashemi
Transcript
Emma Silver: finally we got there.
Tom Hashemi: recovered. Thanks is all mine.
...
00:05:00
Emma Silver: continuing the conversation...
```

### Output Files
- `embedding_report.md` - Human-readable analysis
- `embeddings_for_pinecone.json` - Vector database ready
- `*comparison_report*.md` - Chunking strategy comparisons
- `OVERLAP_IMPLEMENTATION_REPORT.md` - Overlap performance analysis

### Overlap Configuration
All chunking modes now support 100-150 word overlap for story continuity:

```python
# Conservative overlap (75-125 words)
chunker = EnhancedSemanticChunker(overlap_words=(75, 125))

# Standard overlap (100-150 words) - Recommended
chunker = EnhancedSemanticChunker(overlap_words=(100, 150))

# Extended overlap (125-175 words)
chunker = EnhancedSemanticChunker(overlap_words=(125, 175))
```

**Benefits:**
- Preserves story continuity across chunks
- Maintains context for better retrieval
- Smart boundary detection at sentence/speaker changes
- Full metadata tracking for deduplication

### Cross-Reference Detection (NEW!)

The enhanced processor now detects when speakers reference earlier parts of the conversation:

```python
# Sample cross-references detected:
{
  "chunk_id": "TEXT_010",
  "references_chunks": [
    {
      "chunk_id": "TEXT_009",
      "confidence": 0.80,
      "reference_type": "explicit",
      "context": "going back to my point"
    }
  ]
}
```

**Detected Reference Types:**
- **Explicit**: "as I mentioned earlier", "going back to", "like I said before"
- **Speaker**: "as Emma mentioned", "Tom said earlier"
- **Topic**: Shared topics between chunks (government, transport, policy)
- **Temporal**: "at the beginning", "earlier in our conversation"

**Performance Results:**
- **Detection Rate**: 81.8% of chunks have cross-references
- **Processing Overhead**: +20.4% (2.7s for 11 chunks)
- **Confidence Scores**: 0.80 for explicit, 0.60 for topic-based
- **Storage Overhead**: ~1.1KB per transcript

**Blog Content Benefits:**
- Readers can follow "as I mentioned" → original statement automatically
- Maintains narrative flow across chunk boundaries
- Prevents confusion when speakers reference earlier points
- Enables automatic context linking for better readability

## Enhancement Evolution

### Phase 1 Improvements (Completed)
- **Size Consistency**: 115% → 36% variation in chunk sizes
- **Semantic Boundaries**: Sentence-aware chunking with 15% overlap
- **Rich Metadata**: 15 → 25+ fields including NER and topic taxonomy
- **Blog Optimization**: Content classification, quotable moments, actionable insights

### Key Improvements by Mode

**Enhanced Processing:**
- Hierarchical topic taxonomy: `government(transport, policy)` vs generic tags
- Named Entity Recognition: Organizations, People, Projects, Locations
- Blog content classification: hooks, evidence, insights, general
- Narrative completeness scoring for story extraction

**BERTopic Processing:**
- ML-discovered semantic topics beyond keyword matching
- Topic coherence scoring for chunk quality assessment
- Semantic boundary detection for natural conversation breaks
- Advanced topic transition analysis

## Development Guidelines

### Testing Strategy
```bash
# Always preview first to verify chunking
python preview_chunks.py

# Test with enhanced processing (recommended)
python enhanced_transcript_to_embeddings.py

# Compare approaches for optimization
python chunking_comparison_analysis.py
```

### Performance Considerations
- **Token Monitoring**: Enhanced mode ~$0.017 per interview
- **Rate Limiting**: Built-in 0.1s delays between API calls  
- **Batch Processing**: Process multiple files by modifying main() functions
- **Chunking Quality**: BERTopic provides best semantic coherence

### Common Development Tasks

**Adding Custom Transcript Formats:**
```python
# Modify TranscriptParser regex patterns
self.speaker_pattern = re.compile(r'your_pattern_here')
```

**Custom Topic Extraction:**
```python
# Enhance MetadataExtractor._extract_topics()
domain_topics = ['your', 'domain', 'keywords']
```

**Batch Processing:**
```python
for transcript_file in transcript_files:
    process_transcript(transcript_file)
```

## Troubleshooting

### Common Issues

**"No chunks created"**
- Verify transcript format matches expected speaker patterns
- Check `debug_parser.py` output for parsing issues
- Ensure speaker names are detected correctly

**"Chunking produces tiny pieces"**  
- Adjust `MIN_TOKENS` and `MAX_TOKENS` in configuration
- Use Enhanced mode for better semantic boundaries
- Check for conversation continuity issues

**"API key not found"**
- Ensure `.env` file exists in project root
- Verify `OPENAI_API_KEY` is correctly set
- Check file permissions on `.env`

**Performance Issues**
- Start with Enhanced mode (best balance of quality/cost)
- Use preview mode first to validate chunking
- Monitor token usage for cost control

### Debugging Tools

```bash
# File reading issues
python debug_file_read.py

# Parser problems  
python debug_parser.py

# Full pipeline debugging
python debug_full_parser.py
```

## Cost Analysis

### Processing Costs (per typical 8,000 token interview)
- **Basic Processing**: ~$0.0008 (embeddings only)
- **Enhanced Processing**: ~$0.017 (with AI cleaning + NER)
- **BERTopic Processing**: ~$0.02 (with topic modeling)

### ROI for Content Creation
- **Time Saved**: 2-3 hours manual analysis → 5 minutes automated
- **Quality**: Structured metadata enables better content discovery
- **Scale**: Process 100+ interviews efficiently vs manual impossibility

Use Enhanced mode for production - provides 67% more metadata for minimal additional cost.

## Project Structure

The codebase is now organized into logical directories:

```
embeddingTest/
├── run_processing.py           # Convenience script for all processing
├── src/                        # Core processing modules
│   ├── enhanced_transcript_to_embeddings.py  # Recommended
│   ├── transcript_to_embeddings.py           # Basic
│   ├── bertopic_enhanced_transcript_to_embeddings.py  # Advanced
│   └── utils/                  # Debug and utility scripts
├── tests/                      # Test scripts
├── docs/                       # All documentation (including this file)
├── data/                       # Input transcript files
├── output/                     # Generated embeddings and reports
└── logs/                       # Log files
```

**Key Benefits:**
- **Organized**: Related files grouped logically
- **Scalable**: Easy to find and maintain files
- **Clean**: Separate input, output, and documentation
- **Convenient**: `run_processing.py` handles paths automatically

See `docs/PROJECT_STRUCTURE.md` for detailed information.
