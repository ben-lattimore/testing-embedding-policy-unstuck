#!/usr/bin/env python3
"""
Enhanced Metadata Extractor with Cross-Reference Detection
=========================================================

Extended version of EnhancedChunkMetadata that includes cross-references
between chunks to maintain conversational continuity.

This integrates with the existing enhanced_transcript_to_embeddings.py
processing pipeline.
"""

import sys
import os
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import logging
import time

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from enhanced_transcript_processor import EnhancedChunkMetadata
from utils.reference_detector import ReferenceDetector, Reference

# Enhanced metadata class with cross-references
@dataclass
class EnhancedChunkMetadataWithReferences(EnhancedChunkMetadata):
    """
    Extended metadata class that includes cross-references to other chunks.
    
    Inherits all fields from EnhancedChunkMetadata and adds:
    - references_chunks: List of referenced chunks with confidence scores
    """
    # Cross-reference fields (NEW)
    references_chunks: List[Dict[str, Any]]  # References to other chunks
    reference_detection_enabled: bool  # Whether reference detection was used
    reference_processing_time: float  # Time taken for reference detection (seconds)
    

class EnhancedMetadataExtractorWithReferences:
    """
    Enhanced metadata extractor that includes cross-reference detection.
    
    Extends the existing enhanced metadata extraction pipeline with
    cross-reference detection capabilities.
    """
    
    def __init__(self, enable_reference_detection: bool = True, 
                 enable_semantic_matching: bool = True):
        """
        Initialize the enhanced metadata extractor.
        
        Args:
            enable_reference_detection: Whether to detect cross-references
            enable_semantic_matching: Whether to use semantic similarity for references
        """
        self.enable_reference_detection = enable_reference_detection
        self.reference_detector = None
        
        if enable_reference_detection:
            try:
                self.reference_detector = ReferenceDetector(
                    enable_semantic_matching=enable_semantic_matching
                )
                logging.info("Reference detection enabled")
            except Exception as e:
                logging.warning(f"Failed to initialize reference detector: {e}")
                self.enable_reference_detection = False
        
        # Import the original enhanced metadata extractor
        try:
            from enhanced_transcript_processor import EnhancedMetadataExtractor
            self.base_extractor = EnhancedMetadataExtractor()
            logging.info("Base enhanced metadata extractor loaded")
        except ImportError as e:
            logging.error(f"Failed to import base extractor: {e}")
            raise
    
    def extract_metadata_with_references(
        self, 
        chunks_with_text: List[Tuple[str, Any]], 
        file_metadata: Dict[str, str]
    ) -> List[Tuple[str, EnhancedChunkMetadataWithReferences]]:
        """
        Extract enhanced metadata including cross-references for all chunks.
        
        Args:
            chunks_with_text: List of (chunk_text, base_metadata) tuples
            file_metadata: File-level metadata
            
        Returns:
            List of (chunk_text, enhanced_metadata_with_refs) tuples
        """
        start_time = time.time()
        
        # Step 1: Extract base enhanced metadata for all chunks
        logging.info("Extracting base enhanced metadata...")
        enhanced_chunks = []
        
        for chunk_text, base_metadata in chunks_with_text:
            # Generate enhanced metadata using existing system
            enhanced_metadata = self.base_extractor.extract_enhanced_metadata(
                chunk_text, base_metadata, file_metadata
            )
            enhanced_chunks.append((chunk_text, enhanced_metadata))
        
        # Step 2: Detect cross-references if enabled
        all_references = {}
        reference_processing_time = 0.0
        
        if self.enable_reference_detection and self.reference_detector:
            logging.info("Detecting cross-references between chunks...")
            ref_start = time.time()
            
            try:
                all_references = self.reference_detector.detect_all_references(enhanced_chunks)
                reference_processing_time = time.time() - ref_start
                
                logging.info(f"Found {sum(len(refs) for refs in all_references.values())} references")
                
            except Exception as e:
                logging.error(f"Reference detection failed: {e}")
                all_references = {}
        
        # Step 3: Create final metadata objects with references
        final_chunks = []
        
        for chunk_text, enhanced_metadata in enhanced_chunks:
            chunk_id = enhanced_metadata.chunk_id
            
            # Get references for this chunk
            chunk_references = all_references.get(chunk_id, [])
            formatted_references = []
            
            if chunk_references:
                formatted_references = self.reference_detector.format_references_for_metadata(
                    chunk_references
                )
            
            # Create enhanced metadata with references
            metadata_with_refs = EnhancedChunkMetadataWithReferences(
                # Copy all base metadata fields
                chunk_id=enhanced_metadata.chunk_id,
                chunk_sequence=enhanced_metadata.chunk_sequence,
                total_chunks=enhanced_metadata.total_chunks,
                chunk_word_count=enhanced_metadata.chunk_word_count,
                chunk_token_count=enhanced_metadata.chunk_token_count,
                sentence_count=enhanced_metadata.sentence_count,
                speakers_in_chunk=enhanced_metadata.speakers_in_chunk,
                primary_speaker=enhanced_metadata.primary_speaker,
                participant_count=enhanced_metadata.participant_count,
                topic_hierarchy=enhanced_metadata.topic_hierarchy,
                action_tags=enhanced_metadata.action_tags,
                generic_topics=enhanced_metadata.generic_topics,
                organizations=enhanced_metadata.organizations,
                people=enhanced_metadata.people,
                locations=enhanced_metadata.locations,
                projects=enhanced_metadata.projects,
                dates=enhanced_metadata.dates,
                content_type=enhanced_metadata.content_type,
                narrative_completeness=enhanced_metadata.narrative_completeness,
                quotable_moments=enhanced_metadata.quotable_moments,
                contains_question=enhanced_metadata.contains_question,
                contains_answer=enhanced_metadata.contains_answer,
                emotion_tone=enhanced_metadata.emotion_tone,
                confidence_level=enhanced_metadata.confidence_level,
                blog_relevance_score=enhanced_metadata.blog_relevance_score,
                story_arc_position=enhanced_metadata.story_arc_position,
                actionable_insights=enhanced_metadata.actionable_insights,
                processing_date=enhanced_metadata.processing_date,
                embedding_model=enhanced_metadata.embedding_model,
                file_hash=enhanced_metadata.file_hash,
                source_file=enhanced_metadata.source_file,
                start_timestamp=enhanced_metadata.start_timestamp,
                end_timestamp=enhanced_metadata.end_timestamp,
                start_line_number=enhanced_metadata.start_line_number,
                end_line_number=enhanced_metadata.end_line_number,
                has_overlap_from_previous=enhanced_metadata.has_overlap_from_previous,
                overlap_word_count=enhanced_metadata.overlap_word_count,
                overlap_line_count=enhanced_metadata.overlap_line_count,
                overlap_speakers=enhanced_metadata.overlap_speakers,
                overlap_content_preview=enhanced_metadata.overlap_content_preview,
                
                # Add new reference fields
                references_chunks=formatted_references,
                reference_detection_enabled=self.enable_reference_detection,
                reference_processing_time=reference_processing_time
            )
            
            final_chunks.append((chunk_text, metadata_with_refs))
        
        total_time = time.time() - start_time
        logging.info(f"Enhanced metadata extraction completed in {total_time:.2f}s")
        
        return final_chunks


def create_sample_enhanced_processing_with_references():
    """
    Create a sample processing script that demonstrates the enhanced metadata
    extraction with cross-references.
    """
    # This would be integrated into your main processing pipeline
    # For now, we'll create a demonstration
    
    logging.basicConfig(level=logging.INFO)
    
    # Sample chunks (you would get these from your transcript parser)
    from types import SimpleNamespace
    
    # Create sample base metadata objects
    base_metadata_1 = SimpleNamespace(
        chunk_id="TEXT_001", chunk_sequence=1, total_chunks=3,
        chunk_word_count=100, chunk_token_count=120, sentence_count=5,
        speakers_in_chunk=["Emma Silver"], primary_speaker="Emma Silver",
        participant_count=1, start_line_number=1, end_line_number=20,
        processing_date="2025-09-18", embedding_model="text-embedding-3-large",
        file_hash="abc123", source_file="TEXT.md"
    )
    
    base_metadata_2 = SimpleNamespace(
        chunk_id="TEXT_002", chunk_sequence=2, total_chunks=3,
        chunk_word_count=150, chunk_token_count=180, sentence_count=8,
        speakers_in_chunk=["Emma Silver", "Tom Hashemi"], primary_speaker="Emma Silver",
        participant_count=2, start_line_number=21, end_line_number=45,
        processing_date="2025-09-18", embedding_model="text-embedding-3-large",
        file_hash="abc123", source_file="TEXT.md"
    )
    
    base_metadata_3 = SimpleNamespace(
        chunk_id="TEXT_003", chunk_sequence=3, total_chunks=3,
        chunk_word_count=200, chunk_token_count=240, sentence_count=12,
        speakers_in_chunk=["Emma Silver"], primary_speaker="Emma Silver", 
        participant_count=1, start_line_number=46, end_line_number=70,
        processing_date="2025-09-18", embedding_model="text-embedding-3-large",
        file_hash="abc123", source_file="TEXT.md"
    )
    
    sample_chunks = [
        ("Emma Silver: First of all, I just got to Thank you for inviting me to do this. We'll be talking about government policy and transport issues, particularly around Heathrow.", base_metadata_1),
        ("Tom Hashemi: What prompted the move into nonprofit world? Emma Silver: As I mentioned earlier, I'd always worked with nonprofits in some capacity.", base_metadata_2),
        ("Emma Silver: Going back to what we discussed about transport policy, the Heathrow issue was huge. Like I said before, these priorities can shift dramatically.", base_metadata_3),
    ]
    
    # Process with enhanced extractor
    extractor = EnhancedMetadataExtractorWithReferences(
        enable_reference_detection=True,
        enable_semantic_matching=True
    )
    
    file_metadata = {
        "source_file": "TEXT.md",
        "file_hash": "abc123",
        "title": "Policy unstuck interview: Emma Silver"
    }
    
    try:
        enhanced_chunks = extractor.extract_metadata_with_references(
            sample_chunks, file_metadata
        )
        
        # Display results
        print("\n=== Enhanced Metadata with Cross-References ===")
        
        for chunk_text, metadata in enhanced_chunks:
            print(f"\n--- Chunk {metadata.chunk_id} ---")
            print(f"Text: {chunk_text[:100]}...")
            print(f"Speakers: {metadata.speakers_in_chunk}")
            print(f"Topic Hierarchy: {getattr(metadata, 'topic_hierarchy', {})}")
            
            if metadata.references_chunks:
                print(f"Cross-References ({len(metadata.references_chunks)}):")
                for ref in metadata.references_chunks:
                    print(f"  -> {ref['chunk_id']} ({ref['reference_type']}) - {ref['confidence']:.2f}")
                    print(f"     Context: {ref['context']}")
            else:
                print("Cross-References: None")
        
        print(f"\nReference detection enabled: {metadata.reference_detection_enabled}")
        print(f"Reference processing time: {metadata.reference_processing_time:.3f}s")
        
        return enhanced_chunks
        
    except Exception as e:
        logging.error(f"Processing failed: {e}")
        return None


def analyze_reference_detection_impact():
    """
    Analyze the performance and accuracy impact of adding reference detection.
    """
    import json
    from datetime import datetime
    
    logging.basicConfig(level=logging.INFO)
    
    print("\n=== Reference Detection Impact Analysis ===")
    
    # Create test data
    sample_chunks = create_sample_enhanced_processing_with_references()
    
    if sample_chunks:
        # Calculate storage overhead
        sample_metadata_with_refs = sample_chunks[0][1]
        sample_metadata_dict = asdict(sample_metadata_with_refs)
        
        # Create version without references for comparison
        metadata_without_refs = {k: v for k, v in sample_metadata_dict.items() 
                               if k not in ['references_chunks', 'reference_detection_enabled', 'reference_processing_time']}
        
        # Calculate sizes
        with_refs_json = json.dumps(sample_metadata_dict)
        without_refs_json = json.dumps(metadata_without_refs)
        
        size_with = len(with_refs_json.encode('utf-8'))
        size_without = len(without_refs_json.encode('utf-8'))
        overhead = size_with - size_without
        
        print(f"\nStorage Impact Analysis:")
        print(f"Metadata size without references: {size_without:,} bytes")
        print(f"Metadata size with references: {size_with:,} bytes")
        print(f"Storage overhead per chunk: {overhead:,} bytes ({overhead/size_without*100:.1f}% increase)")
        
        # Estimate for full transcript (11 chunks from your sample)
        estimated_transcript_overhead = overhead * 11
        print(f"Estimated overhead per transcript: {estimated_transcript_overhead/1024:.1f} KB")
        
        # Processing time impact
        ref_time = sample_metadata_with_refs.reference_processing_time
        # Estimate base processing time (rough estimate)
        base_processing_time = 2.0  # seconds (from your existing system)
        processing_increase = ref_time / base_processing_time * 100
        
        print(f"\nProcessing Time Impact:")
        print(f"Reference detection time: {ref_time:.3f}s")
        print(f"Estimated processing time increase: {processing_increase:.1f}%")
        
        # Reference accuracy analysis
        total_chunks = len(sample_chunks)
        chunks_with_refs = sum(1 for _, metadata in sample_chunks if metadata.references_chunks)
        total_references = sum(len(metadata.references_chunks) for _, metadata in sample_chunks)
        
        print(f"\nReference Detection Results:")
        print(f"Total chunks processed: {total_chunks}")
        print(f"Chunks with detected references: {chunks_with_refs}")
        print(f"Total cross-references found: {total_references}")
        print(f"Average references per chunk: {total_references/total_chunks:.1f}")
        
        return {
            "storage_overhead_bytes": overhead,
            "processing_time_increase_pct": processing_increase,
            "references_per_chunk": total_references/total_chunks,
            "detection_accuracy": chunks_with_refs/total_chunks
        }
    
    return None


if __name__ == "__main__":
    # Run the analysis
    results = analyze_reference_detection_impact()
    
    if results:
        print(f"\n=== Summary Metrics ===")
        print(f"✅ Storage overhead: {results['storage_overhead_bytes']} bytes per chunk")
        print(f"✅ Processing time increase: {results['processing_time_increase_pct']:.1f}%") 
        print(f"✅ Average references found: {results['references_per_chunk']:.1f} per chunk")
        print(f"✅ Detection coverage: {results['detection_accuracy']*100:.0f}% of chunks")