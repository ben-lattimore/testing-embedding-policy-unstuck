# 🎯 Transcript to Embeddings Converter

A sophisticated Python system that converts interview transcripts into OpenAI embeddings with rich metadata for storage in Pinecone vector databases. Designed for semantic search and retrieval of conversational content.

## ✨ Features

### 🧠 **Intelligent Semantic Chunking**
- Chunks transcripts at natural conversation boundaries (500-1500 tokens)
- Preserves complete thoughts rather than arbitrary splits
- Maintains speaker context and topic coherence
- Handles timestamps and conversation flow

### 📊 **Rich Metadata Extraction**
- **25+ metadata fields** including:
  - Speaker identification and primary speaker detection
  - Topic tags and emotion analysis  
  - Question/answer detection
  - Token counts and processing timestamps
  - File hashes and source tracking

### 🤖 **Optional AI Cleaning** (Advanced)
- Configurable cleaning levels: Light, Moderate, Aggressive
- Fixes transcription errors and standardizes speaker names
- Removes excessive fillers while preserving authenticity
- Merges fragmented sentences into complete thoughts

### 🔧 **Professional Output**
- **Markdown reports** for human review and verification
- **JSON files** ready for direct Pinecone upload
- Comprehensive statistics and processing summaries

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Install dependencies
pip install openai tiktoken python-dotenv

# Configure your API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Preview Your Chunking
```bash
# Test without API calls to see how your transcript will be processed
python preview_chunks.py
```

### 3. Generate Embeddings
```bash
# Full processing with embeddings
python transcript_to_embeddings.py
```

## 📁 Input Format

Place your transcript file as `TEXT.md` in the project directory. The system handles standard transcript formats:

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

## ⚙️ Configuration

### Basic Settings (`.env`)
```bash
OPENAI_API_KEY=your_openai_api_key_here
MIN_TOKENS=500
MAX_TOKENS=1500
EMBEDDING_MODEL=text-embedding-3-large
```

### AI Cleaning (Optional)
```bash
ENABLE_AI_CLEANING=false         # Enable AI preprocessing
CLEANING_LEVEL=moderate          # light, moderate, aggressive
PRESERVE_HESITATIONS=true        # Keep "um", "uh" for authenticity
PRESERVE_INTERRUPTIONS=true     # Preserve conversation dynamics
```

## 📊 Output Files

### `embedding_report.md`
Human-readable report showing:
- Processing statistics and chunk breakdown
- Metadata tables for each chunk
- Content previews with speaker attribution
- Topic analysis and emotion detection

### `embeddings_for_pinecone.json`
Production-ready JSON for Pinecone upload:
```json
[
  {
    "id": "TEXT.md_001",
    "values": [0.123, -0.456, ...], // 3072-dim embedding
    "metadata": {
      "chunk_id": "TEXT.md_001",
      "speakers_in_chunk": ["Emma Silver", "Tom Hashemi"],
      "topic_tags": ["government", "policy"],
      "contains_question": true,
      "emotion_tone": "positive",
      // ... 20+ additional fields
    }
  }
]
```

## 🔍 Metadata Schema

### Essential for Search & Filtering
- `chunk_id`: Unique identifier
- `interview_type`: Type classification
- `participant_count`: Number of speakers  
- `topic_tags`: Extracted themes
- `chunk_word_count` & `chunk_token_count`: Size metrics

### Context & Retrieval
- `chunk_sequence`: Position in source
- `primary_speaker`: Main speaker
- `contains_question` & `contains_answer`: Content flags
- `emotion_tone`: Sentiment analysis

### Technical
- `processing_date`: Processing timestamp
- `embedding_model`: Model used
- `file_hash`: Source file verification
- `start_timestamp` & `end_timestamp`: Time markers

## 🧹 AI Cleaning Levels

### 🟢 Light
- Fix obvious transcription errors
- Standardize speaker names
- Preserve all speech patterns and authenticity
- Minimal changes

### 🟡 Moderate (Recommended)
- Fix transcription errors and typos
- Remove excessive filler words (keep some for authenticity)
- Merge fragmented sentences
- Preserve personality and speaking style

### 🔴 Aggressive  
- Maximum clarity optimization
- Remove most fillers and repetition
- Restructure for complete thoughts
- Best for embedding quality, some authenticity loss

## 💰 Cost Estimation

### Without AI Cleaning
- **Embeddings**: ~$0.10 per 1M tokens (text-embedding-3-large)
- **Typical interview**: 8,000 tokens ≈ $0.0008

### With AI Cleaning (Moderate)
- **Cleaning**: ~$0.002 per 1K tokens (GPT-4o-mini)
- **Embeddings**: Same as above
- **Typical interview**: $0.016 + $0.0008 = **~$0.017 total**

## 🎯 Use Cases

### 📚 **Research & Analysis**
- Academic interview analysis
- Policy research databases
- Qualitative research repositories

### 🏢 **Business Intelligence**
- Customer interview insights
- Market research analysis
- Stakeholder feedback processing

### 📖 **Knowledge Management**
- Corporate interview archives
- Expert knowledge capture
- Historical conversation preservation

## 🛠️ Advanced Usage

### Custom Transcript Formats
Modify `TranscriptParser` class in `transcript_to_embeddings.py`:

```python
# Add your own regex patterns
self.speaker_pattern = re.compile(r'your_pattern_here')
```

### Custom Topic Extraction
Enhance `MetadataExtractor._extract_topics()`:

```python
# Add domain-specific keywords
policy_topics = ['your', 'domain', 'keywords']
```

### Batch Processing
Process multiple files:

```python
for transcript_file in transcript_files:
    # Modify main() to accept file parameter
    process_transcript(transcript_file)
```

## ⚡ Performance Tips

1. **Use Preview Mode** first to verify chunking
2. **Start with Light cleaning** to preserve authenticity
3. **Monitor token usage** for cost control
4. **Batch similar content** for processing efficiency

## 🐛 Troubleshooting

### Common Issues

**"No chunks created"**
- Check transcript format matches expected pattern
- Verify speaker names are detected correctly

**"API key not found"**  
- Ensure `.env` file is in project root
- Check `OPENAI_API_KEY` is set correctly

**"Chunking produces tiny pieces"**
- Adjust `MIN_TOKENS` and `MAX_TOKENS` in config
- Check for conversation continuity issues

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🎉 Next Steps

After generating your embeddings:

1. **Review** `embedding_report.md` to verify chunking quality
2. **Upload** `embeddings_for_pinecone.json` to your Pinecone database
3. **Build** semantic search interfaces using the rich metadata
4. **Scale** to process larger transcript collections

**Happy embedding!** 🚀