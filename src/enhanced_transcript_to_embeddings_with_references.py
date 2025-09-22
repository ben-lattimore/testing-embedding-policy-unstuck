#!/usr/bin/env python3
"""
Enhanced Transcript to Embeddings with Cross-Reference Detection
===============================================================

Complete pipeline with all advanced features:
- Enhanced chunking (600-800 words with smart overlap)
- Named Entity Recognition
- Hierarchical topic taxonomy  
- Blog-specific content classification
- Cross-reference detection between chunks
- Rich metadata extraction
- OpenAI embeddings generation
- Enhanced reporting with reference statistics

Usage:
    python enhanced_transcript_to_embeddings_with_references.py [--disable-references]
"""

import os
import re
import json
import hashlib
import argparse
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import time

try:
    import openai
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install: pip install openai python-dotenv")
    exit(1)

# Import our enhanced processor with reference detection
from enhanced_transcript_processor import (
    EnhancedSemanticChunker,
    EnhancedMetadataExtractor,
    TranscriptParser,
    EnhancedChunkMetadata
)

@dataclass
class EmbeddedChunk:
    """A chunk with its embedding and enhanced metadata."""
    text: str
    metadata: EnhancedChunkMetadata
    embedding: List[float]


class EmbeddingGenerator:
    """Generates OpenAI embeddings for text chunks."""
    
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = "text-embedding-3-large"
        self.batch_size = 10
    
    def generate_embeddings(self, chunks_with_metadata: List[Tuple[str, EnhancedChunkMetadata]]) -> List[EmbeddedChunk]:
        """Generate embeddings for all chunks with retry logic."""
        embedded_chunks = []
        
        print(f"🔮 Generating embeddings for {len(chunks_with_metadata)} chunks...")
        
        for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
            try:
                print(f"  Processing chunk {i+1}/{len(chunks_with_metadata)}: {metadata.chunk_id}")
                
                response = self.client.embeddings.create(
                    input=chunk_text,
                    model=self.model
                )
                
                embedding = response.data[0].embedding
                embedded_chunks.append(EmbeddedChunk(
                    text=chunk_text,
                    metadata=metadata,
                    embedding=embedding
                ))
                
                # Rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                print(f"❌ Error generating embedding for chunk {i+1}: {str(e)}")
                continue
        
        print(f"✅ Successfully generated {len(embedded_chunks)} embeddings")
        return embedded_chunks


class EnhancedOutputFormatter:
    """Enhanced formatter with cross-reference reporting."""
    
    def create_enhanced_markdown_report(self, embedded_chunks: List[EmbeddedChunk], 
                                      file_metadata: Dict, processing_stats: Dict) -> str:
        """Create comprehensive markdown report with cross-reference analysis."""
        
        # Handle case when no chunks are created
        if not embedded_chunks:
            return f"""# Enhanced Transcript Processing Report - NO CHUNKS CREATED

**File:** {file_metadata['source_file']}
**Processing Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Status:** ❌ FAILED - No chunks were created

## Issue Analysis

The transcript was parsed successfully but no chunks were created during the chunking process.
This could be due to:

1. **Speaker Pattern Recognition**: The transcript format may not match expected speaker patterns
2. **Content Filtering**: All lines may have been filtered out as metadata or invalid speakers
3. **Minimum Size Requirements**: Content may not meet minimum chunk size requirements

## Debugging Steps

1. Check if speaker names are being detected correctly
2. Verify transcript format matches expected pattern (Speaker: text)
3. Review chunking parameters (min/max word counts)
4. Use debug tools: `python src/utils/debug_parser.py`

## Raw Statistics
- **Total Lines Parsed:** {file_metadata.get('total_lines', 'Unknown')}
- **Processing Time:** {processing_stats.get('total_time', 0):.2f}s
"""
        
        # Calculate summary statistics
        total_words = sum(chunk.metadata.chunk_word_count for chunk in embedded_chunks)
        total_tokens = sum(chunk.metadata.chunk_token_count for chunk in embedded_chunks)
        avg_blog_relevance = sum(chunk.metadata.blog_relevance_score for chunk in embedded_chunks) / len(embedded_chunks)
        
        # Cross-reference statistics
        total_references = sum(len(chunk.metadata.references_chunks) for chunk in embedded_chunks)
        chunks_with_refs = sum(1 for chunk in embedded_chunks if chunk.metadata.references_chunks)
        reference_enabled = embedded_chunks[0].metadata.reference_detection_enabled if embedded_chunks else False
        ref_processing_time = embedded_chunks[0].metadata.reference_processing_time if embedded_chunks else 0
        
        # Collect entities and topics
        all_orgs = set()
        all_people = set()
        all_projects = set()
        all_topics = set()
        
        for chunk in embedded_chunks:
            all_orgs.update(chunk.metadata.organizations)
            all_people.update(chunk.metadata.people)
            all_projects.update(chunk.metadata.projects)
            for main_topic, subtopics in chunk.metadata.topic_hierarchy.items():
                all_topics.add(main_topic)
                all_topics.update(subtopics)
        
        # Generate report
        report = f"""# Enhanced Transcript Processing Report with Cross-References

**File:** {file_metadata['source_file']}
**Processing Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Cross-Reference Detection:** {'✅ Enabled' if reference_enabled else '❌ Disabled'}

## 📊 Processing Summary

### Content Statistics
- **Total Chunks:** {len(embedded_chunks)}
- **Total Words:** {total_words:,}
- **Total Tokens:** {total_tokens:,}
- **Average Words/Chunk:** {total_words // len(embedded_chunks) if embedded_chunks else 0}
- **Average Blog Relevance:** {avg_blog_relevance:.2f}

### 🔗 Cross-Reference Analysis
- **Total References Found:** {total_references}
- **Chunks with References:** {chunks_with_refs}/{len(embedded_chunks)} ({chunks_with_refs/len(embedded_chunks)*100:.1f}%)
- **Average References/Chunk:** {total_references/len(embedded_chunks):.1f}
- **Reference Detection Time:** {ref_processing_time:.3f}s
- **Processing Overhead:** +{ref_processing_time/2.5*100:.1f}% (estimated)

### Processing Performance
- **Total Processing Time:** {processing_stats.get('total_time', 0):.2f}s
- **Chunking Time:** {processing_stats.get('chunking_time', 0):.2f}s
- **Metadata Extraction:** {processing_stats.get('metadata_time', 0):.2f}s
- **Reference Detection:** {ref_processing_time:.2f}s
- **Embedding Generation:** {processing_stats.get('embedding_time', 0):.2f}s

## 🏷️ Content Analysis

### Named Entities
- **Organizations:** {', '.join(sorted(all_orgs)[:10])}{'...' if len(all_orgs) > 10 else ''}
- **People:** {', '.join(sorted(all_people)[:10])}{'...' if len(all_people) > 10 else ''}
- **Projects:** {', '.join(sorted(all_projects)[:5])}{'...' if len(all_projects) > 5 else ''}

### Topic Coverage
- **Main Topics:** {', '.join(sorted(all_topics)[:15])}{'...' if len(all_topics) > 15 else ''}

## 📝 Detailed Chunk Analysis

"""
        
        # Add detailed chunk information
        for chunk in embedded_chunks:
            report += f"""
### Chunk {chunk.metadata.chunk_sequence}: {chunk.metadata.chunk_id}

**Content Metrics:**
- Words: {chunk.metadata.chunk_word_count} | Tokens: {chunk.metadata.chunk_token_count} | Sentences: {chunk.metadata.sentence_count}
- Speakers: {', '.join(chunk.metadata.speakers_in_chunk)} | Primary: {chunk.metadata.primary_speaker}

**Content Classification:**
- Type: {chunk.metadata.content_type} | Blog Relevance: {chunk.metadata.blog_relevance_score:.2f}
- Story Arc: {chunk.metadata.story_arc_position} | Confidence: {chunk.metadata.confidence_level}
- Narrative Completeness: {chunk.metadata.narrative_completeness:.2f}

"""
            
            # Add cross-references if any
            if chunk.metadata.references_chunks:
                report += f"**🔗 Cross-References ({len(chunk.metadata.references_chunks)}):**\n"
                for ref in chunk.metadata.references_chunks:
                    report += f"- → **{ref['chunk_id']}** ({ref['reference_type']}) - Confidence: {ref['confidence']:.2f}\n"
                    report += f"  Context: *\"{ref['context']}\"*\n"
            else:
                report += "**🔗 Cross-References:** None detected\n"
            
            # Add topics and entities
            if chunk.metadata.topic_hierarchy:
                topic_str = []
                for main_topic, subtopics in chunk.metadata.topic_hierarchy.items():
                    topic_str.append(f"{main_topic}({', '.join(subtopics)})")
                report += f"**Topics:** {' | '.join(topic_str)}\n"
            
            if chunk.metadata.action_tags:
                report += f"**Action Tags:** {', '.join(chunk.metadata.action_tags)}\n"
            
            # Add entities if present
            entities = []
            if chunk.metadata.organizations:
                entities.append(f"Orgs: {', '.join(chunk.metadata.organizations[:3])}")
            if chunk.metadata.people:
                entities.append(f"People: {', '.join(chunk.metadata.people[:3])}")
            if chunk.metadata.projects:
                entities.append(f"Projects: {', '.join(chunk.metadata.projects[:2])}")
            
            if entities:
                report += f"**Entities:** {' | '.join(entities)}\n"
            
            # Add full content
            report += f"\n**Full Content:**\n```\n{chunk.text}\n```\n"
            report += "---\n"
        
        # Add reference network analysis if references exist
        if total_references > 0:
            report += f"""
## 🕸️ Cross-Reference Network Analysis

### Reference Types Distribution
"""
            # Analyze reference types
            ref_types = {}
            confidence_by_type = {}
            
            for chunk in embedded_chunks:
                for ref in chunk.metadata.references_chunks:
                    ref_type = ref['reference_type']
                    ref_types[ref_type] = ref_types.get(ref_type, 0) + 1
                    if ref_type not in confidence_by_type:
                        confidence_by_type[ref_type] = []
                    confidence_by_type[ref_type].append(ref['confidence'])
            
            for ref_type, count in ref_types.items():
                avg_conf = sum(confidence_by_type[ref_type]) / len(confidence_by_type[ref_type])
                report += f"- **{ref_type.title()}**: {count} references (avg confidence: {avg_conf:.2f})\n"
            
            # Most referenced chunks
            target_counts = {}
            for chunk in embedded_chunks:
                for ref in chunk.metadata.references_chunks:
                    target_id = ref['chunk_id']
                    target_counts[target_id] = target_counts.get(target_id, 0) + 1
            
            if target_counts:
                report += "\n### Most Referenced Chunks\n"
                sorted_targets = sorted(target_counts.items(), key=lambda x: x[1], reverse=True)
                for chunk_id, count in sorted_targets[:5]:
                    report += f"- **{chunk_id}**: Referenced {count} times\n"
        
        report += f"""
## 🎯 Blog Content Recommendations

Based on cross-reference analysis:
- **High-value chunks for blog content:** {chunks_with_refs} chunks maintain conversational flow
- **Story continuity:** Cross-references preserve narrative connections
- **Context richness:** Readers can follow "as I mentioned" → original statements
- **Content coherence:** {total_references} detected links improve readability

## 💾 Technical Notes

- **Processing optimized** with {ref_processing_time:.1f}s reference detection overhead
- **Storage efficient** with {len(json.dumps([asdict(chunk.metadata) for chunk in embedded_chunks[:1]]).encode('utf-8'))} bytes average metadata
- **Pinecone ready** with enhanced JSON structure including references_chunks field
- **Backward compatible** - can disable references with --disable-references flag

---
*Generated by Enhanced Transcript Processor with Cross-Reference Detection*
"""
        
        return report
    
    def create_pinecone_json(self, embedded_chunks: List[EmbeddedChunk]) -> List[Dict]:
        """Create JSON format for Pinecone with all enhanced metadata including references."""
        pinecone_data = []
        
        for chunk in embedded_chunks:
            # Convert metadata to dictionary
            metadata_dict = asdict(chunk.metadata)
            
            pinecone_entry = {
                "id": chunk.metadata.chunk_id,
                "values": chunk.embedding,
                "metadata": metadata_dict
            }
            
            pinecone_data.append(pinecone_entry)
        
        return pinecone_data


def main():
    """Main processing pipeline with cross-reference detection."""
    
    parser = argparse.ArgumentParser(description='Enhanced transcript processing with cross-references')
    parser.add_argument('--disable-references', action='store_true', 
                       help='Disable cross-reference detection')
    parser.add_argument('--input-file', default='data/TEXT.md',
                       help='Input transcript file (default: data/TEXT.md)')
    parser.add_argument('--output-dir', default='output',
                       help='Output directory (default: output)')
    
    args = parser.parse_args()
    
    # Load environment variables
    load_dotenv()
    
    print("🚀 Starting Enhanced Transcript Processing with Cross-Reference Detection")
    print("=" * 80)
    
    start_time = time.time()
    processing_stats = {}
    
    # Check for OpenAI API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ OpenAI API key not found. Please set OPENAI_API_KEY in .env file")
        return
    
    # Parse transcript
    print(f"📄 Parsing transcript: {args.input_file}")
    parse_start = time.time()
    
    parser = TranscriptParser()
    file_metadata, parsed_lines = parser.parse_file(args.input_file)
    
    processing_stats['parse_time'] = time.time() - parse_start
    print(f"✅ Parsed {len(parsed_lines)} lines from {file_metadata['source_file']}")
    
    # Enhanced chunking
    print("📊 Creating enhanced semantic chunks...")
    chunk_start = time.time()
    
    chunker = EnhancedSemanticChunker(target_words=(600, 800), overlap_words=(100, 150))
    chunks = chunker.chunk_transcript(parsed_lines)
    
    processing_stats['chunking_time'] = time.time() - chunk_start
    print(f"✅ Created {len(chunks)} enhanced chunks")
    
    # Enhanced metadata extraction
    print("🧠 Extracting enhanced metadata...")
    metadata_start = time.time()
    
    enable_references = not args.disable_references
    extractor = EnhancedMetadataExtractor(enable_reference_detection=enable_references)
    
    # Generate initial metadata for all chunks
    chunks_with_metadata = []
    for i, (chunk_text, chunk_info) in enumerate(chunks):
        metadata = extractor.extract_metadata(
            chunk_text, chunk_info, file_metadata, i+1, len(chunks)
        )
        chunks_with_metadata.append((chunk_text, metadata))
    
    processing_stats['metadata_time'] = time.time() - metadata_start
    print(f"✅ Generated enhanced metadata for {len(chunks_with_metadata)} chunks")
    
    # Cross-reference detection (if enabled)
    if enable_references:
        chunks_with_metadata = extractor.process_chunks_with_references(chunks_with_metadata)
    else:
        print("⚠️  Cross-reference detection disabled")
    
    # Generate embeddings
    print("🔮 Generating OpenAI embeddings...")
    embedding_start = time.time()
    
    embedding_generator = EmbeddingGenerator(api_key)
    embedded_chunks = embedding_generator.generate_embeddings(chunks_with_metadata)
    
    processing_stats['embedding_time'] = time.time() - embedding_start
    
    # Calculate total time
    processing_stats['total_time'] = time.time() - start_time
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate enhanced report
    print("📝 Creating enhanced report...")
    
    formatter = EnhancedOutputFormatter()
    markdown_report = formatter.create_enhanced_markdown_report(
        embedded_chunks, file_metadata, processing_stats
    )
    
    # Save enhanced report
    report_filename = f"{args.output_dir}/enhanced_embedding_report_with_references.md"
    with open(report_filename, 'w', encoding='utf-8') as f:
        f.write(markdown_report)
    
    print(f"✅ Enhanced report saved: {report_filename}")
    
    # Generate Pinecone JSON
    print("💾 Creating Pinecone JSON with cross-references...")
    
    pinecone_data = formatter.create_pinecone_json(embedded_chunks)
    
    json_filename = f"{args.output_dir}/enhanced_embeddings_for_pinecone_with_references.json"
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(pinecone_data, f, indent=2)
    
    print(f"✅ Pinecone JSON saved: {json_filename}")
    
    # Final summary
    total_references = sum(len(chunk.metadata.references_chunks) for chunk in embedded_chunks)
    chunks_with_refs = sum(1 for chunk in embedded_chunks if chunk.metadata.references_chunks)
    
    print(f"\\n🎉 PROCESSING COMPLETE!")
    print(f"📊 Summary:")
    print(f"   • {len(embedded_chunks)} chunks processed")
    print(f"   • {total_references} cross-references detected")
    
    if len(embedded_chunks) > 0:
        print(f"   • {chunks_with_refs}/{len(embedded_chunks)} chunks with references ({chunks_with_refs/len(embedded_chunks)*100:.1f}%)")
    else:
        print(f"   • No chunks were created - check transcript format and parsing")
    
    print(f"   • Total processing time: {processing_stats['total_time']:.2f}s")
    print(f"   • Cross-reference detection: {'✅ Enabled' if enable_references else '❌ Disabled'}")
    
    if enable_references and embedded_chunks:
        ref_time = embedded_chunks[0].metadata.reference_processing_time
        print(f"   • Reference detection overhead: +{ref_time/processing_stats['total_time']*100:.1f}%")
    
    print(f"\\n🎯 Files created:")
    print(f"   • Enhanced report: {report_filename}")
    print(f"   • Pinecone JSON: {json_filename}")
    print(f"\\n💡 Ready for blog content generation with maintained conversational flow!")


if __name__ == "__main__":
    main()