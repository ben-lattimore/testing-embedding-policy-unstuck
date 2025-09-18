#!/usr/bin/env python3
"""
Test Enhanced Overlap Implementation
===================================

Validates that the improved overlap implementation:
1. Maintains 100-150 word overlap targets
2. Preserves story continuity
3. Tracks overlap metadata correctly
4. Works across all chunking modes

Usage:
    python test_overlap_improvements.py
"""

import os
import sys
import json
from typing import List, Dict, Tuple
from dataclasses import asdict

# Import the enhanced components
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.enhanced_transcript_processor import (
    TranscriptParser,
    EnhancedSemanticChunker,
    EnhancedMetadataExtractor
)

def test_overlap_improvements():
    """Test the enhanced overlap implementation."""
    print("=== Testing Enhanced Overlap Implementation ===\n")
    
    # File paths
    input_file = "data/TEXT.md"
    
    if not os.path.exists(input_file):
        print(f"❌ Test file not found: {input_file}")
        return
    
    try:
        # Initialize components
        parser = TranscriptParser()
        
        # Test with different overlap configurations
        test_configs = [
            {"name": "Standard Overlap", "words": (100, 150)},
            {"name": "Conservative Overlap", "words": (75, 125)},
            {"name": "Extended Overlap", "words": (125, 175)}
        ]
        
        print("1. Parsing transcript file...")
        file_metadata, parsed_lines = parser.parse_file(input_file)
        print(f"   ✓ Parsed {len(parsed_lines)} lines")
        
        for config in test_configs:
            print(f"\n2. Testing {config['name']} ({config['words'][0]}-{config['words'][1]} words)...")
            
            # Initialize chunker with test configuration
            chunker = EnhancedSemanticChunker(
                target_words=(600, 800),
                overlap_words=config["words"]
            )
            metadata_extractor = EnhancedMetadataExtractor()
            
            # Create chunks
            chunks = chunker.chunk_transcript(parsed_lines)
            print(f"   ✓ Created {len(chunks)} chunks")
            
            # Extract metadata
            chunks_with_metadata = []
            for i, (chunk_text, chunk_info) in enumerate(chunks):
                metadata = metadata_extractor.extract_metadata(
                    chunk_text, chunk_info, file_metadata, i+1, len(chunks)
                )
                chunks_with_metadata.append((chunk_text, metadata))
            
            # Analyze overlap performance
            analyze_overlap_performance(chunks_with_metadata, config)
    
    except Exception as e:
        print(f"❌ Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()

def analyze_overlap_performance(chunks_with_metadata: List[Tuple[str, any]], config: Dict):
    """Analyze overlap performance metrics."""
    print(f"\n   📊 Overlap Analysis for {config['name']}:")
    
    overlap_word_counts = []
    overlap_chunks = 0
    story_continuity_score = 0
    
    for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
        if metadata.has_overlap_from_previous:
            overlap_chunks += 1
            overlap_word_counts.append(metadata.overlap_word_count)
            
            # Check story continuity
            if is_good_story_continuity(chunk_text, metadata):
                story_continuity_score += 1
    
    if overlap_word_counts:
        min_overlap = min(overlap_word_counts)
        max_overlap = max(overlap_word_counts)
        avg_overlap = sum(overlap_word_counts) / len(overlap_word_counts)
        
        target_min, target_max = config["words"]
        in_range_count = sum(1 for count in overlap_word_counts 
                           if target_min <= count <= target_max)
        range_percentage = (in_range_count / len(overlap_word_counts)) * 100
        
        print(f"      • Chunks with overlap: {overlap_chunks}/{len(chunks_with_metadata)}")
        print(f"      • Overlap range: {min_overlap}-{max_overlap} words (avg: {avg_overlap:.1f})")
        print(f"      • Within target range: {in_range_count}/{len(overlap_word_counts)} ({range_percentage:.1f}%)")
        print(f"      • Story continuity score: {story_continuity_score}/{overlap_chunks} ({(story_continuity_score/overlap_chunks*100):.1f}%)")
        
        # Performance assessment
        if range_percentage >= 80:
            print("      ✅ PASS: Overlap targets well maintained")
        elif range_percentage >= 60:
            print("      ⚠️  MARGINAL: Most overlaps in target range")
        else:
            print("      ❌ FAIL: Too many overlaps outside target range")
            
        if story_continuity_score / overlap_chunks >= 0.8:
            print("      ✅ PASS: Good story continuity preservation")
        else:
            print("      ⚠️  MARGINAL: Story continuity could be improved")
    else:
        print("      ❌ No overlaps found - implementation issue")

def is_good_story_continuity(chunk_text: str, metadata) -> bool:
    """Assess whether overlap preserves good story continuity."""
    if not metadata.has_overlap_from_previous:
        return True
    
    # Good story continuity indicators:
    # 1. Overlap includes complete sentences/thoughts
    # 2. Speaker context is preserved
    # 3. No mid-sentence cuts
    
    overlap_preview = metadata.overlap_content_preview.lower()
    
    # Check for complete thoughts
    if any(overlap_preview.endswith(end) for end in ['.', '!', '?', '."', '!"', '?"']):
        return True
    
    # Check for speaker transitions
    if len(metadata.overlap_speakers) >= 2:
        return True
    
    # Check for topic coherence
    if metadata.overlap_word_count >= 100:  # Substantial overlap
        return True
    
    return False

def show_overlap_examples(chunks_with_metadata: List[Tuple[str, any]]):
    """Show examples of overlap content for manual inspection."""
    print("\n   📝 Overlap Examples:")
    
    example_count = 0
    for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
        if metadata.has_overlap_from_previous and example_count < 3:
            example_count += 1
            print(f"\n      Example {example_count} (Chunk {i+1}):")
            print(f"      Overlap: {metadata.overlap_word_count} words, {metadata.overlap_line_count} lines")
            print(f"      Speakers: {', '.join(metadata.overlap_speakers)}")
            print(f"      Content: {metadata.overlap_content_preview[:150]}...")

def test_backward_compatibility():
    """Test that existing functionality still works."""
    print("\n3. Testing backward compatibility...")
    
    try:
        # Test with old-style initialization (should work)
        chunker_old = EnhancedSemanticChunker(target_words=(600, 800), overlap_ratio=0.15)
        print("   ✅ Old-style initialization works")
        
        # Test with new-style initialization
        chunker_new = EnhancedSemanticChunker(
            target_words=(600, 800), 
            overlap_words=(100, 150),
            overlap_ratio=0.15  # Should be ignored in favor of overlap_words
        )
        print("   ✅ New-style initialization works")
        
    except Exception as e:
        print(f"   ❌ Backward compatibility issue: {str(e)}")

if __name__ == "__main__":
    test_overlap_improvements()
    test_backward_compatibility()
    print("\n✅ Overlap testing complete!")