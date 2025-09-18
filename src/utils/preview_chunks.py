#!/usr/bin/env python3
"""
Preview Chunks - Test Script
===========================

This script shows how your transcript will be chunked and what metadata
will be extracted, without making OpenAI API calls.

Usage:
    python preview_chunks.py
"""

import os
import sys
import re
import json
import hashlib
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

try:
    import tiktoken
except ImportError:
    print("Missing required packages. Please install:")
    print("pip install tiktoken")
    exit(1)

# Import the classes from the main script
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.transcript_to_embeddings import (
    TranscriptParser, SemanticChunker, MetadataExtractor, 
    ChunkMetadata, TranscriptLine
)


def preview_chunking():
    """Preview how the transcript will be chunked."""
    print("=== Transcript Chunking Preview ===\n")
    
    # File paths
    input_file = "data/TEXT.md"
    
    if not os.path.exists(input_file):
        print(f"❌ File not found: {input_file}")
        return
    
    try:
        # Initialize components (no API key needed)
        parser = TranscriptParser()
        chunker = SemanticChunker()
        metadata_extractor = MetadataExtractor()
        
        print("1. Parsing transcript file...")
        file_metadata, parsed_lines = parser.parse_file(input_file)
        print(f"   ✓ Parsed {len(parsed_lines)} lines")
        print(f"   ✓ Source file: {file_metadata['source_file']}")
        print(f"   ✓ File hash: {file_metadata['file_hash'][:16]}...")
        
        print("\n2. Creating semantic chunks...")
        chunks = chunker.chunk_transcript(parsed_lines)
        print(f"   ✓ Created {len(chunks)} chunks")
        
        print("\n3. Extracting metadata...")
        chunks_with_metadata = []
        for i, (chunk_text, chunk_info) in enumerate(chunks):
            metadata = metadata_extractor.extract_metadata(
                chunk_text, chunk_info, file_metadata, i+1, len(chunks)
            )
            chunks_with_metadata.append((chunk_text, metadata))
        
        print(f"   ✓ Generated metadata for {len(chunks_with_metadata)} chunks")
        
        print("\n" + "="*60)
        print("CHUNKING PREVIEW")
        print("="*60)
        
        total_tokens = 0
        total_words = 0
        
        for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
            total_tokens += metadata.chunk_token_count
            total_words += metadata.chunk_word_count
            
            print(f"\n--- CHUNK {i+1} ---")
            print(f"ID: {metadata.chunk_id}")
            print(f"Tokens: {metadata.chunk_token_count} | Words: {metadata.chunk_word_count}")
            print(f"Speakers: {', '.join(metadata.speakers_in_chunk)}")
            print(f"Primary: {metadata.primary_speaker}")
            print(f"Lines: {metadata.start_line_number}-{metadata.end_line_number}")
            print(f"Topics: {', '.join(metadata.topic_tags) if metadata.topic_tags else 'None'}")
            print(f"Contains Question: {metadata.contains_question}")
            print(f"Contains Answer: {metadata.contains_answer}")
            print(f"Emotion: {metadata.emotion_tone}")
            print(f"Timestamps: {metadata.start_timestamp} - {metadata.end_timestamp}")
            
            # Show first 200 characters of content
            preview_text = chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
            print(f"\nContent Preview:")
            print(f"  {preview_text}")
            
            print("-" * 50)
        
        print(f"\n📊 SUMMARY STATISTICS")
        print(f"Total chunks: {len(chunks_with_metadata)}")
        print(f"Total tokens: {total_tokens:,}")
        print(f"Total words: {total_words:,}")
        print(f"Average tokens per chunk: {total_tokens // len(chunks_with_metadata)}")
        print(f"Token range: {min(m.chunk_token_count for _, m in chunks_with_metadata)} - {max(m.chunk_token_count for _, m in chunks_with_metadata)}")
        
        # Show participants
        all_speakers = set()
        for _, metadata in chunks_with_metadata:
            all_speakers.update(metadata.speakers_in_chunk)
        print(f"Participants: {', '.join(sorted(all_speakers))}")
        
        # Show all topics found
        all_topics = set()
        for _, metadata in chunks_with_metadata:
            all_topics.update(metadata.topic_tags)
        print(f"Topics identified: {', '.join(sorted(all_topics)) if all_topics else 'None'}")
        
        print(f"\n✅ Preview complete!")
        print(f"💡 This shows how your transcript will be processed.")
        print(f"💡 When you're ready, add your OpenAI API key to the .env file and run:")
        print(f"   python transcript_to_embeddings.py")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    preview_chunking()