"""
Transcript to Embeddings Processing Package
==========================================

This package contains the core processing modules for converting interview
transcripts into OpenAI embeddings with rich metadata.

Main modules:
- transcript_to_embeddings: Basic processing
- enhanced_transcript_to_embeddings: Enhanced processing with NER and blog features  
- bertopic_enhanced_transcript_to_embeddings: BERTopic semantic processing
- enhanced_transcript_processor: Core enhanced processing classes
- bertopic_semantic_chunker: BERTopic-based chunking
- chunking_comparison_analysis: Comparison tools
"""

__version__ = "1.0.0"
__author__ = "Transcript Processing System"

# Import main classes for easy access
from .enhanced_transcript_processor import (
    TranscriptParser,
    EnhancedSemanticChunker, 
    EnhancedMetadataExtractor,
    EnhancedChunkMetadata
)

from .bertopic_semantic_chunker import BERTopicSemanticChunker

__all__ = [
    "TranscriptParser",
    "EnhancedSemanticChunker",
    "EnhancedMetadataExtractor", 
    "EnhancedChunkMetadata",
    "BERTopicSemanticChunker"
]