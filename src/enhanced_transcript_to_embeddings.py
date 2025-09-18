#!/usr/bin/env python3
"""
Complete Enhanced Transcript to Embeddings Converter
==================================================

Full pipeline with:
- Enhanced chunking (600-800 words, 15% overlap)
- Named Entity Recognition
- Hierarchical topic taxonomy  
- Blog-specific content classification
- Rich metadata extraction
- OpenAI embeddings generation
- Enhanced markdown report output

Usage:
    python enhanced_transcript_to_embeddings.py
"""

import os
import re
import json
import hashlib
import getpass
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import time

try:
    import openai
    import tiktoken
    from dotenv import load_dotenv
    import spacy
    import nltk
    from nltk.tokenize import sent_tokenize
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install: pip install openai tiktoken python-dotenv spacy nltk")
    print("Then run: python -m spacy download en_core_web_sm")
    exit(1)

# Initialize dependencies
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Please install: python -m spacy download en_core_web_sm")
    exit(1)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    try:
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        nltk.download('punkt_tab')
    except:
        print("Using fallback sentence tokenization...")


@dataclass
class TranscriptLine:
    """Represents a single line from the transcript."""
    line_number: int
    speaker: Optional[str]
    text: str
    timestamp: Optional[str]
    is_metadata: bool = False


@dataclass
class EnhancedChunkMetadata:
    """Enhanced metadata with NER and blog-specific fields."""
    # Core identification
    chunk_id: str
    chunk_sequence: int
    total_chunks: int
    
    # Content metrics
    chunk_word_count: int
    chunk_token_count: int
    sentence_count: int
    
    # Speaker analysis
    speakers_in_chunk: List[str]
    primary_speaker: Optional[str]
    participant_count: int
    
    # Enhanced topic analysis
    topic_hierarchy: Dict[str, List[str]]
    action_tags: List[str]
    generic_topics: List[str]
    
    # Named entities
    organizations: List[str]
    people: List[str]
    locations: List[str]
    projects: List[str]
    dates: List[str]
    
    # Content classification
    content_type: str
    narrative_completeness: float
    quotable_moments: List[str]
    
    # Conversation dynamics
    contains_question: bool
    contains_answer: bool
    emotion_tone: str
    confidence_level: str
    
    # Blog-specific
    blog_relevance_score: float
    story_arc_position: str
    actionable_insights: List[str]
    
    # Technical metadata
    processing_date: str
    embedding_model: str
    file_hash: str
    source_file: str
    start_timestamp: Optional[str]
    end_timestamp: Optional[str]
    start_line_number: int
    end_line_number: int


@dataclass
class EmbeddedChunk:
    """A chunk with its embedding and enhanced metadata."""
    text: str
    metadata: EnhancedChunkMetadata
    embedding: List[float]


# Import the classes from the enhanced processor
from enhanced_transcript_processor import (
    EnhancedSemanticChunker,
    EnhancedMetadataExtractor,
    TranscriptParser
)


class EmbeddingGenerator:
    """Generates OpenAI embeddings for text chunks."""
    
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = "text-embedding-3-large"
        self.batch_size = 10
    
    def generate_embeddings(self, chunks_with_metadata: List[Tuple[str, EnhancedChunkMetadata]]) -> List[EmbeddedChunk]:
        """Generate embeddings for all chunks with retry logic."""
        embedded_chunks = []
        
        print(f"Generating embeddings for {len(chunks_with_metadata)} chunks...")
        
        for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
            try:
                print(f"Processing chunk {i+1}/{len(chunks_with_metadata)}")
                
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
                print(f"Error generating embedding for chunk {i+1}: {str(e)}")
                continue
        
        return embedded_chunks


class EnhancedOutputFormatter:
    """Enhanced formatter with rich metadata display."""
    
    def create_enhanced_markdown_report(self, embedded_chunks: List[EmbeddedChunk], 
                                      file_metadata: Dict) -> str:
        """Create enhanced markdown report with all new metadata."""
        
        # Calculate summary statistics
        total_words = sum(chunk.metadata.chunk_word_count for chunk in embedded_chunks)
        total_tokens = sum(chunk.metadata.chunk_token_count for chunk in embedded_chunks)
        avg_blog_relevance = sum(chunk.metadata.blog_relevance_score for chunk in embedded_chunks) / len(embedded_chunks)
        
        # Collect entities across all chunks
        all_orgs = set()
        all_people = set()
        all_projects = set()
        all_topics = set()
        content_types = {}
        
        for chunk in embedded_chunks:
            all_orgs.update(chunk.metadata.organizations)
            all_people.update(chunk.metadata.people)
            all_projects.update(chunk.metadata.projects)
            for main_topic, subtopics in chunk.metadata.topic_hierarchy.items():
                all_topics.add(f"{main_topic}({', '.join(subtopics)})")
            
            content_type = chunk.metadata.content_type
            content_types[content_type] = content_types.get(content_type, 0) + 1
        
        report = [
            "# 🚀 Enhanced Transcript Embedding Report",
            "",
            f"**Source File:** {file_metadata['source_file']}",
            f"**Processing Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Embedding Model:** text-embedding-3-large (3072 dimensions)",
            f"**Enhancement Level:** Full NER + Blog Optimization",
            "",
            "## 📊 Enhanced Summary Statistics",
            "",
            f"- **Total Chunks:** {len(embedded_chunks)}",
            f"- **Total Words:** {total_words:,} | **Total Tokens:** {total_tokens:,}",
            f"- **Average Chunk Size:** {total_words // len(embedded_chunks)} words",
            f"- **Word Range:** {min(c.metadata.chunk_word_count for c in embedded_chunks)} - {max(c.metadata.chunk_word_count for c in embedded_chunks)} words",
            f"- **Average Blog Relevance:** {avg_blog_relevance:.2f}/1.0",
            "",
            "## 🏢 Entities Discovered",
            "",
            f"**Organizations:** {', '.join(sorted(all_orgs)) if all_orgs else 'None'}",
            f"**People:** {', '.join(sorted(all_people)) if all_people else 'None'}",
            f"**Projects:** {', '.join(sorted(all_projects)) if all_projects else 'None'}",
            "",
            "## 📚 Content Classification",
            "",
        ]
        
        for content_type, count in sorted(content_types.items()):
            report.append(f"- **{content_type.title()}:** {count} chunks")
        
        report.extend([
            "",
            "## 🗂️ Topic Hierarchy",
            "",
            f"**Structured Topics:** {', '.join(sorted(all_topics)) if all_topics else 'None'}",
            "",
            "---",
            ""
        ])
        
        # Individual chunk details
        for i, chunk in enumerate(embedded_chunks):
            m = chunk.metadata  # shorthand
            
            report.extend([
                f"## 📄 Chunk {i+1}: {m.chunk_id}",
                "",
                "### 📋 Core Metadata",
                "",
                "| Field | Value |",
                "|-------|-------|",
                f"| Chunk ID | {m.chunk_id} |",
                f"| Sequence | {m.chunk_sequence}/{m.total_chunks} |",
                f"| Word Count | {m.chunk_word_count} |",
                f"| Token Count | {m.chunk_token_count} |",
                f"| Sentences | {m.sentence_count} |",
                f"| Lines | {m.start_line_number}-{m.end_line_number} |",
                f"| Timestamps | {m.start_timestamp or 'N/A'} - {m.end_timestamp or 'N/A'} |",
                "",
                "### 👥 Speaker Analysis",
                "",
                "| Field | Value |",
                "|-------|-------|",
                f"| Speakers | {', '.join(m.speakers_in_chunk)} |",
                f"| Primary Speaker | {m.primary_speaker or 'None'} |",
                f"| Participant Count | {m.participant_count} |",
                f"| Contains Question | {'✅' if m.contains_question else '❌'} |",
                f"| Contains Answer | {'✅' if m.contains_answer else '❌'} |",
                f"| Emotion Tone | {m.emotion_tone} |",
                f"| Confidence Level | {m.confidence_level} |",
                "",
                "### 🏷️ Enhanced Topic Analysis",
                "",
            ])
            
            if m.topic_hierarchy:
                report.append("**Topic Hierarchy:**")
                for main_topic, subtopics in m.topic_hierarchy.items():
                    report.append(f"- **{main_topic}:** {', '.join(subtopics)}")
                report.append("")
            
            if m.action_tags:
                report.append(f"**Action Tags:** {', '.join(m.action_tags)}")
                report.append("")
            
            if m.generic_topics:
                report.append(f"**Generic Topics:** {', '.join(m.generic_topics)}")
                report.append("")
            
            report.extend([
                "### 🏢 Named Entities",
                "",
                f"**Organizations:** {', '.join(m.organizations) if m.organizations else 'None'}",
                f"**People:** {', '.join(m.people) if m.people else 'None'}",
                f"**Locations:** {', '.join(m.locations) if m.locations else 'None'}",
                f"**Projects:** {', '.join(m.projects) if m.projects else 'None'}",
                f"**Dates:** {', '.join(m.dates) if m.dates else 'None'}",
                "",
                "### 📝 Blog Content Analysis",
                "",
                "| Field | Value |",
                "|-------|-------|",
                f"| Content Type | {m.content_type} |",
                f"| Blog Relevance | {m.blog_relevance_score:.2f}/1.0 |",
                f"| Story Arc Position | {m.story_arc_position} |",
                f"| Narrative Completeness | {m.narrative_completeness:.2f}/1.0 |",
                "",
            ])
            
            if m.quotable_moments:
                report.append("**💬 Quotable Moments:**")
                for quote in m.quotable_moments:
                    report.append(f"> {quote}")
                report.append("")
            
            if m.actionable_insights:
                report.append("**💡 Actionable Insights:**")
                for insight in m.actionable_insights:
                    report.append(f"- {insight}")
                report.append("")
            
            report.extend([
                "### 📖 Content",
                "",
                "```",
                chunk.text,
                "```",
                "",
                f"*📊 Embedding: 3072-dimensional vector generated with {m.embedding_model}*",
                "",
                "---",
                ""
            ])
        
        report.extend([
            "## 🎯 Blog Writing Recommendations",
            "",
            "### 🎣 Best Hooks (High Blog Relevance)",
        ])
        
        hook_chunks = [c for c in embedded_chunks if c.metadata.content_type == 'hook']
        hook_chunks.sort(key=lambda c: c.metadata.blog_relevance_score, reverse=True)
        
        for chunk in hook_chunks[:3]:
            report.append(f"- **{chunk.metadata.chunk_id}** (Score: {chunk.metadata.blog_relevance_score:.2f})")
        
        report.extend([
            "",
            "### 💎 Best Insights for Blog Content",
        ])
        
        insight_chunks = [c for c in embedded_chunks if c.metadata.actionable_insights]
        for chunk in insight_chunks:
            report.append(f"- **{chunk.metadata.chunk_id}:** {len(chunk.metadata.actionable_insights)} actionable insights")
        
        report.extend([
            "",
            "### 📜 Complete Story Narratives",
        ])
        
        story_chunks = [c for c in embedded_chunks if c.metadata.narrative_completeness > 0.5]
        story_chunks.sort(key=lambda c: c.metadata.narrative_completeness, reverse=True)
        
        for chunk in story_chunks:
            report.append(f"- **{chunk.metadata.chunk_id}** (Completeness: {chunk.metadata.narrative_completeness:.2f})")
        
        report.extend([
            "",
            "---",
            "",
            f"🎉 **Enhanced processing complete!** Your transcript is now optimized for blog content creation with rich metadata and entity recognition.",
            ""
        ])
        
        return "\n".join(report)
    
    def save_embeddings_json(self, embedded_chunks: List[EmbeddedChunk], output_path: str):
        """Save enhanced embeddings and metadata in JSON format for Pinecone upload."""
        data = []
        
        for chunk in embedded_chunks:
            # Convert enhanced metadata to dictionary
            metadata_dict = asdict(chunk.metadata)
            
            data.append({
                'id': chunk.metadata.chunk_id,
                'values': chunk.embedding,
                'metadata': metadata_dict
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    """Main execution function with enhanced processing."""
    print("=== Enhanced Transcript to Embeddings Converter ===\n")
    
    # Load environment variables
    load_dotenv()
    
    # Get API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key or api_key == 'your_openai_api_key_here':
        print("OpenAI API key not found in .env file.")
        api_key = getpass.getpass("Enter your OpenAI API key: ")
        if not api_key:
            print("API key is required!")
            return
    
    # Handle command line arguments for input file
    import sys
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    else:
        input_file = "TEXT.md"
    
    # File paths
    output_markdown = "output/enhanced_embedding_report.md"
    output_json = "output/enhanced_embeddings_for_pinecone.json"
    
    try:
        # Initialize enhanced components
        parser = TranscriptParser()
        chunker = EnhancedSemanticChunker(target_words=(600, 800), overlap_ratio=0.15)
        metadata_extractor = EnhancedMetadataExtractor()
        embedding_generator = EmbeddingGenerator(api_key)
        formatter = EnhancedOutputFormatter()
        
        print("1. Parsing transcript file...")
        file_metadata, parsed_lines = parser.parse_file(input_file)
        print(f"   ✓ Parsed {len(parsed_lines)} lines from {file_metadata['source_file']}")
        
        print("\n2. Creating enhanced semantic chunks...")
        chunks = chunker.chunk_transcript(parsed_lines)
        print(f"   ✓ Created {len(chunks)} consistent chunks (600-800 words with 15% overlap)")
        
        print("\n3. Extracting enhanced metadata...")
        chunks_with_metadata = []
        for i, (chunk_text, chunk_info) in enumerate(chunks):
            metadata = metadata_extractor.extract_metadata(
                chunk_text, chunk_info, file_metadata, i+1, len(chunks)
            )
            chunks_with_metadata.append((chunk_text, metadata))
        
        # Calculate and display metadata stats
        total_entities = sum(
            len(metadata.organizations) + len(metadata.people) + 
            len(metadata.projects) + len(metadata.locations)
            for _, metadata in chunks_with_metadata
        )
        total_insights = sum(
            len(metadata.actionable_insights) + len(metadata.quotable_moments)
            for _, metadata in chunks_with_metadata
        )
        
        print(f"   ✓ Generated enhanced metadata:")
        print(f"     • {total_entities} named entities extracted")
        print(f"     • {total_insights} blog insights identified")
        print(f"     • {len([m for _, m in chunks_with_metadata if m.topic_hierarchy])} chunks with hierarchical topics")
        
        print("\n4. Generating OpenAI embeddings...")
        embedded_chunks = embedding_generator.generate_embeddings(chunks_with_metadata)
        print(f"   ✓ Generated {len(embedded_chunks)} embeddings with text-embedding-3-large")
        
        print("\n5. Creating enhanced output files...")
        
        # Create enhanced markdown report
        enhanced_report = formatter.create_enhanced_markdown_report(embedded_chunks, file_metadata)
        with open(output_markdown, 'w', encoding='utf-8') as f:
            f.write(enhanced_report)
        print(f"   ✓ Enhanced markdown report: {output_markdown}")
        
        # Save enhanced JSON for Pinecone
        formatter.save_embeddings_json(embedded_chunks, output_json)
        print(f"   ✓ Enhanced Pinecone JSON: {output_json}")
        
        print(f"\n🎉 Enhanced processing complete!")
        print(f"   📊 Total chunks: {len(embedded_chunks)}")
        print(f"   📝 Total words: {sum(c.metadata.chunk_word_count for c in embedded_chunks):,}")
        print(f"   🔢 Total tokens: {sum(c.metadata.chunk_token_count for c in embedded_chunks):,}")
        print(f"   🏢 Entities extracted: {total_entities}")
        print(f"   💡 Blog insights: {total_insights}")
        print(f"\n📖 Review your enhanced report: {output_markdown}")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()