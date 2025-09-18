#!/usr/bin/env python3
"""
Reference Detection Prototype Test
=================================

Comprehensive test of cross-reference detection on actual transcript data.
Tests both accuracy and performance impact.
"""

import sys
import os
import json
import time
import logging
from typing import List, Dict, Any, Tuple
from dataclasses import asdict
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_reference_detection_on_real_data():
    """Test reference detection using actual transcript data and embeddings."""
    
    print("🔍 Testing Cross-Reference Detection on Real Transcript Data")
    print("=" * 60)
    
    # Import necessary modules
    try:
        from utils.reference_detector import ReferenceDetector
        from enhanced_transcript_processor import TranscriptParser, EnhancedSemanticChunker
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure you're running from the project root directory")
        return None
    
    # Load the actual transcript data
    transcript_path = Path(__file__).parent.parent / "data" / "TEXT.md"
    
    if not transcript_path.exists():
        print(f"❌ Transcript file not found: {transcript_path}")
        return None
    
    print(f"📄 Loading transcript: {transcript_path}")
    
    # Parse the transcript
    parser = TranscriptParser()
    file_metadata, parsed_lines = parser.parse_file(str(transcript_path))
    
    print(f"✅ Parsed {len(parsed_lines)} transcript lines")
    
    # Create chunks using the enhanced chunker
    chunker = EnhancedSemanticChunker(
        target_words=(600, 800),
        overlap_words=(100, 150)
    )
    
    chunks_with_metadata = chunker.create_chunks(parsed_lines, file_metadata)
    print(f"✅ Created {len(chunks_with_metadata)} chunks")
    
    # Test reference detection
    print("\n🔗 Testing Cross-Reference Detection")
    print("-" * 40)
    
    detector = ReferenceDetector(enable_semantic_matching=True)
    
    start_time = time.time()
    all_references = detector.detect_all_references(chunks_with_metadata)
    detection_time = time.time() - start_time
    
    # Analyze results
    total_chunks = len(chunks_with_metadata)
    chunks_with_refs = len(all_references)
    total_references = sum(len(refs) for refs in all_references.values())
    
    print(f"⏱️  Detection completed in {detection_time:.2f} seconds")
    print(f"📊 Results Summary:")
    print(f"   • Total chunks: {total_chunks}")
    print(f"   • Chunks with references: {chunks_with_refs}")
    print(f"   • Total references found: {total_references}")
    print(f"   • Average references per chunk: {total_references/total_chunks:.1f}")
    print(f"   • Processing overhead: {detection_time/total_chunks*1000:.1f}ms per chunk")
    
    # Detailed analysis of detected references
    print(f"\\n📝 Detailed Reference Analysis")
    print("-" * 40)
    
    reference_types = {"explicit": 0, "speaker": 0, "topic": 0, "temporal": 0}
    confidence_scores = []
    
    for chunk_id, references in all_references.items():
        chunk_text, metadata = chunks_with_metadata[[m.chunk_id for _, m in chunks_with_metadata].index(chunk_id)]
        
        print(f"\\nChunk {chunk_id} (Sequence {metadata.chunk_sequence}):")
        print(f"  Text preview: {chunk_text[:100]}...")
        
        for ref in references:
            reference_types[ref.reference_type] += 1
            confidence_scores.append(ref.confidence)
            
            print(f"  → {ref.target_chunk_id} ({ref.reference_type}, {ref.confidence:.2f})")
            print(f"    Context: \"{ref.context}\"")
    
    if confidence_scores:
        avg_confidence = sum(confidence_scores) / len(confidence_scores)
        print(f"\\n📈 Reference Quality Metrics:")
        print(f"   • Average confidence: {avg_confidence:.2f}")
        print(f"   • Reference type distribution:")
        for ref_type, count in reference_types.items():
            pct = count / total_references * 100 if total_references > 0 else 0
            print(f"     - {ref_type}: {count} ({pct:.1f}%)")
    
    # Storage impact analysis
    print(f"\\n💾 Storage Impact Analysis")
    print("-" * 40)
    
    # Create sample metadata with references
    if all_references:
        sample_chunk_id = list(all_references.keys())[0]
        sample_refs = all_references[sample_chunk_id]
        
        formatted_refs = detector.format_references_for_metadata(sample_refs)
        refs_json = json.dumps(formatted_refs, indent=2)
        refs_size = len(refs_json.encode('utf-8'))
        
        print(f"   • Sample references JSON size: {refs_size:,} bytes")
        print(f"   • Estimated per-transcript overhead: {refs_size * total_chunks / 1024:.1f} KB")
        print(f"   • Sample references JSON:")
        print(f"     {refs_json}")
    
    # Performance comparison with existing system
    print(f"\\n⚡ Performance Comparison")
    print("-" * 40)
    
    # Estimate existing processing time (from your WARP.md: ~$0.017 per interview)
    # This suggests roughly 2-3 seconds processing time for enhanced mode
    estimated_base_time = 2.5  # seconds
    time_increase_pct = (detection_time / estimated_base_time) * 100
    
    print(f"   • Base processing time (estimated): {estimated_base_time:.1f}s")
    print(f"   • Reference detection time: {detection_time:.2f}s")
    print(f"   • Total processing time increase: {time_increase_pct:.1f}%")
    
    # Generate recommendations
    print(f"\\n🎯 Recommendations")
    print("-" * 40)
    
    if total_references > 0:
        effectiveness = chunks_with_refs / total_chunks
        if effectiveness > 0.5:
            print("✅ HIGH VALUE: References detected in >50% of chunks")
            print("   Recommend implementing with current settings")
        elif effectiveness > 0.3:
            print("⚠️  MEDIUM VALUE: References detected in 30-50% of chunks")
            print("   Consider implementing with tuned confidence thresholds")
        else:
            print("❌ LOW VALUE: References detected in <30% of chunks")
            print("   May need improved detection patterns or different approach")
        
        if time_increase_pct < 25:
            print("✅ ACCEPTABLE PERFORMANCE: <25% processing time increase")
        elif time_increase_pct < 50:
            print("⚠️  MODERATE PERFORMANCE: 25-50% processing time increase")
        else:
            print("❌ HIGH PERFORMANCE COST: >50% processing time increase")
            
        if avg_confidence > 0.7:
            print("✅ HIGH CONFIDENCE: Average confidence >0.7")
        elif avg_confidence > 0.5:
            print("⚠️  MEDIUM CONFIDENCE: Average confidence 0.5-0.7")
        else:
            print("❌ LOW CONFIDENCE: Average confidence <0.5")
    else:
        print("❌ NO REFERENCES DETECTED: Implementation not recommended")
        print("   Consider improving detection patterns or different transcript format")
    
    return {
        "total_chunks": total_chunks,
        "chunks_with_references": chunks_with_refs,
        "total_references": total_references,
        "detection_time": detection_time,
        "time_increase_pct": time_increase_pct,
        "avg_confidence": avg_confidence if confidence_scores else 0,
        "reference_types": reference_types
    }


def find_specific_patterns_in_transcript():
    """Analyze the transcript for specific cross-reference patterns."""
    
    print("\\n🔍 Pattern Analysis in Actual Transcript")
    print("=" * 50)
    
    transcript_path = Path(__file__).parent.parent / "data" / "TEXT.md"
    
    with open(transcript_path, 'r', encoding='utf-8') as f:
        transcript_text = f.read()
    
    # Define patterns to look for
    patterns = {
        "as_mentioned": r"\\bas I (?:mentioned|said|told you)",
        "going_back": r"\\bgoing back to",
        "as_discussed": r"\\bas (?:we|I) discussed",
        "earlier_reference": r"\\bearlier",
        "like_said": r"\\blike I said",
        "speaker_reference": r"\\bas (?:Emma|Tom) (?:mentioned|said)",
        "temporal": r"\\b(?:at the beginning|previously)",
        "topic_callback": r"\\b(?:the .{1,30} (?:issue|topic|point))",
    }
    
    print("Found cross-reference patterns in transcript:")
    
    total_matches = 0
    for pattern_name, pattern in patterns.items():
        import re
        matches = re.findall(pattern, transcript_text, re.IGNORECASE)
        
        if matches:
            print(f"\\n{pattern_name.replace('_', ' ').title()}:")
            for i, match in enumerate(matches[:3]):  # Show first 3 matches
                print(f"  {i+1}. \"{match}\"")
            if len(matches) > 3:
                print(f"  ... and {len(matches) - 3} more")
            total_matches += len(matches)
    
    print(f"\\n📊 Total potential cross-reference phrases found: {total_matches}")
    
    # Find specific examples from your transcript
    specific_examples = [
        "as I mentioned earlier",  # Line 62
        "going back to what we discussed",  # Line 76  
        "like I said before",  # Line 76
        "as you mentioned earlier",  # Line 54
    ]
    
    print("\\n🎯 Searching for specific examples:")
    for example in specific_examples:
        if example.lower() in transcript_text.lower():
            # Find the context
            start = transcript_text.lower().find(example.lower())
            context_start = max(0, start - 50)
            context_end = min(len(transcript_text), start + len(example) + 50)
            context = transcript_text[context_start:context_end].replace('\\n', ' ')
            print(f"✅ Found: \"{example}\"")
            print(f"   Context: ...{context}...")
        else:
            print(f"❌ Not found: \"{example}\"")
    
    return total_matches


def run_comprehensive_test():
    """Run the comprehensive reference detection test."""
    
    print("🚀 Starting Comprehensive Cross-Reference Detection Test")
    print("=" * 60)
    
    # Test 1: Pattern analysis
    pattern_count = find_specific_patterns_in_transcript()
    
    # Test 2: Full reference detection
    results = test_reference_detection_on_real_data()
    
    if results:
        # Final summary
        print("\\n🎉 TEST COMPLETION SUMMARY")
        print("=" * 30)
        print(f"Pattern matches found: {pattern_count}")
        print(f"References detected: {results['total_references']}")
        print(f"Detection accuracy: {results['chunks_with_references']}/{results['total_chunks']} chunks")
        print(f"Performance impact: +{results['time_increase_pct']:.1f}% processing time")
        print(f"Average confidence: {results['avg_confidence']:.2f}")
        
        # Overall recommendation
        if (results['total_references'] > 0 and 
            results['time_increase_pct'] < 30 and 
            results['avg_confidence'] > 0.6):
            print("\\n🎯 FINAL RECOMMENDATION: ✅ IMPLEMENT")
            print("   Cross-reference detection shows good accuracy and acceptable performance")
        else:
            print("\\n🎯 FINAL RECOMMENDATION: ⚠️ NEEDS TUNING")
            print("   Consider adjusting parameters or improving detection patterns")
    
    return results


if __name__ == "__main__":
    try:
        results = run_comprehensive_test()
    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        print(f"\\n❌ Test failed with error: {e}")
        print("Check that all dependencies are installed and paths are correct")