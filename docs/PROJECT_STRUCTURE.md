# Project Structure

This document describes the organized file structure of the Transcript Processing System.

## 📁 Directory Organization

```
embeddingTest/
├── 📄 README.md                    # Main project documentation
├── 📄 run_processing.py           # Convenience script for new structure
├── 📄 .env                        # Environment configuration
├── 📄 .gitignore                  # Git ignore patterns
│
├── 📁 src/                        # Core processing modules
│   ├── 📄 __init__.py             # Package initialization
│   ├── 📄 transcript_to_embeddings.py           # Basic processing
│   ├── 📄 enhanced_transcript_to_embeddings.py  # Enhanced processing (recommended)
│   ├── 📄 bertopic_enhanced_transcript_to_embeddings.py  # BERTopic processing
│   ├── 📄 enhanced_transcript_processor.py      # Core enhanced classes
│   ├── 📄 bertopic_semantic_chunker.py          # BERTopic chunking
│   ├── 📄 chunking_comparison_analysis.py       # Comparison tools
│   │
│   └── 📁 utils/                  # Utility and debug scripts
│       ├── 📄 preview_chunks.py   # Preview chunking without API calls
│       ├── 📄 debug_parser.py     # Debug transcript parsing
│       ├── 📄 debug_full_parser.py # Debug full pipeline
│       ├── 📄 debug_file_read.py  # Debug file reading
│       └── 📄 transcript_cleaner.py # Clean transcript formatting
│
├── 📁 tests/                      # Test scripts
│   └── 📄 test_overlap_improvements.py # Test overlap implementation
│
├── 📁 docs/                       # Documentation
│   ├── 📄 WARP.md                 # WARP guidance file
│   ├── 📄 PROJECT_STRUCTURE.md    # This file
│   ├── 📄 ENHANCEMENTS_REPORT.md  # Enhancement implementation report
│   ├── 📄 OVERLAP_IMPLEMENTATION_REPORT.md  # Overlap feature report
│   ├── 📄 embedding_report.md     # Basic processing report example
│   ├── 📄 enhanced_embedding_report.md # Enhanced processing report example
│   └── 📄 chunking_methods_comparison_report.md # Comparison analysis
│
├── 📁 data/                       # Input data files
│   └── 📄 TEXT.md                 # Sample transcript file
│
├── 📁 output/                     # Generated output files
│   ├── 📄 embeddings_for_pinecone.json     # Basic embeddings output
│   ├── 📄 enhanced_embeddings_for_pinecone.json # Enhanced embeddings output
│   └── 📄 chunking_comparison_data.json    # Comparison analysis data
│
└── 📁 logs/                       # Log files (future use)
```

## 🚀 Usage with New Structure

### Quick Start
```bash
# Run enhanced processing (recommended)
python run_processing.py enhanced

# Preview chunks without API calls
python run_processing.py preview

# Test overlap implementation
python run_processing.py test

# Compare chunking methods
python run_processing.py compare
```

### Direct Script Usage
```bash
# Basic processing
python src/transcript_to_embeddings.py

# Enhanced processing 
python src/enhanced_transcript_to_embeddings.py

# BERTopic processing
python src/bertopic_enhanced_transcript_to_embeddings.py

# Preview chunks
python src/utils/preview_chunks.py

# Test overlaps
python tests/test_overlap_improvements.py
```

## 📋 File Categories

### **Core Processing Scripts** (`src/`)
- Main processing implementations
- Each handles full pipeline: parse → chunk → extract metadata → generate embeddings
- Import from `enhanced_transcript_processor.py` for shared components

### **Utilities** (`src/utils/`)
- Helper scripts for development and debugging
- Preview, debug, and cleaning tools
- No direct embedding generation

### **Tests** (`tests/`)
- Validation and testing scripts
- Quality assurance and performance testing

### **Documentation** (`docs/`)
- All Markdown documentation files
- Reports from processing runs
- Implementation guides and analysis

### **Data** (`data/`)
- Input transcript files
- Sample data for testing

### **Output** (`output/`)
- Generated embeddings (JSON format)
- Processing data and statistics
- Ready for Pinecone upload

## 🔧 Import Paths

Since files have been reorganized, imports use relative paths:

```python
# Within src/ directory
from .enhanced_transcript_processor import TranscriptParser

# From project root
from src.enhanced_transcript_processor import TranscriptParser
```

## 💡 Benefits of New Structure

1. **Logical Organization**: Related files grouped together
2. **Clear Separation**: Core logic separate from utilities and tests  
3. **Easy Navigation**: Find files quickly by purpose
4. **Maintainability**: Easier to update and extend
5. **Documentation**: All docs in one place
6. **Output Management**: Clean separation of generated files

## 🎯 Recommended Workflow

1. **Development**: Work in `src/` directory
2. **Testing**: Use scripts in `tests/` and `src/utils/`
3. **Documentation**: Update files in `docs/`
4. **Processing**: Use `run_processing.py` for convenience
5. **Output**: Check `output/` for results